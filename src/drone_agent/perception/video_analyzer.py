"""Turns video frames into detections, with the same analyze(frame) interface as the text analyzer.

Each frame goes through the detector and tracker. After that, logging and captioning are
separate things:

- An object is logged once it has been seen in a couple of frames, and again every 20 seconds
  or so while it stays, so a parked car doesn't make a log line on every frame.
- A caption is slow, so only keyframes picked by the gate get one. A captioned frame's
  description is the caption plus the detector's counts; any other frame just gets the counts,
  so every frame can still be searched.
- While an object is tracked it keeps one type and one colour, chosen by vote over its frames,
  so a car that flips between "car" and "truck" doesn't turn into two things.
"""

import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from drone_agent.models import Detection, Frame
from drone_agent.perception.colour import vehicle_colour
from drone_agent.perception.detector import TrackedObject
from drone_agent.perception.gate import KeyframeGate
from drone_agent.vocabulary import VEHICLE_TYPES


if TYPE_CHECKING:
    import numpy as np


class Tracker(Protocol):
    def track(self, image) -> list[TrackedObject]: ...

    def reset(self) -> None: ...


class Captioner(Protocol):
    def caption(self, image, hint: str = "") -> str: ...


@dataclass
class VideoStats:
    frames: int = 0
    keyframes: int = 0
    reports: int = 0
    captions: int = 0
    caption_failures: int = 0
    reidentified: int = 0
    detector_seconds: float = 0.0
    caption_seconds: float = 0.0
    reasons: Counter = field(default_factory=Counter)


@dataclass
class _Track:
    first_time: datetime
    first_centre: tuple[float, float]
    size: float
    frames: int = 0
    last_report: datetime | None = None
    identity: str | None = None  # the key under which this object is reported
    types: Counter = field(default_factory=Counter)
    colours: Counter = field(default_factory=Counter)
    moved: float = 0.0  # furthest distance from where it was first seen, in pixels

    def object_type(self) -> str:
        return self.types.most_common(1)[0][0]

    def colour(self) -> str | None:
        return self.colours.most_common(1)[0][0] if self.colours else None


class VideoAnalyzer:
    def __init__(
        self,
        tracker: Tracker,
        gate: KeyframeGate,
        captioner: Captioner | None = None,
        parked_seconds: float = 3.0,
        confirm_frames: int = 2,
        report_seconds: float = 20.0,
        caption_reuse_seconds: float = 20.0,
        embedder=None,
        reid_threshold: float | None = None,
    ) -> None:
        """``embedder`` and ``reid_threshold`` switch on matching a new vehicle track to
        a vehicle seen before by the look of its crop (see ``_identify``)."""
        self._tracker = tracker
        self._gate = gate
        self._captioner = captioner
        self._parked_seconds = parked_seconds
        self._confirm_frames = confirm_frames
        self._report_seconds = report_seconds
        self._caption_reuse_seconds = caption_reuse_seconds
        self._source: str | None = None
        self._tracks: dict[int, _Track] = {}
        self._last_caption: tuple[datetime, str] | None = None
        self._embedder = embedder
        self._reid_threshold = reid_threshold
        self._identities: dict[str, "np.ndarray"] = {}  # identity key -> crop vector
        self.stats = VideoStats()
        self.warning: str | None = None  # set when the caption failed on the last frame

    def analyze(self, frame: Frame) -> list[Detection]:
        import cv2

        self.warning = None
        if frame.source != self._source:  # another clip: tracker and gate start afresh
            self._source = frame.source
            self._tracks = {}  # identities from earlier clips stay: they may be seen again
            self._last_caption = None
            self._tracker.reset()
            self._gate.reset()
        if not frame.image_path:
            raise ValueError("a video frame needs an image")
        image = cv2.imread(frame.image_path)
        if image is None:
            raise FileNotFoundError(f"cannot read frame image: {frame.image_path}")

        started = time.perf_counter()
        objects = self._tracker.track(image)
        self.stats.detector_seconds += time.perf_counter() - started
        self.stats.frames += 1

        for item in objects:
            self._update_track(item, frame.timestamp, image)
        summary = summarise(objects)
        frame.description = summary

        # The gate only sees confirmed objects, so a new object gets its caption on the same
        # frame that first logs it.
        confirmed = [
            item
            for item in objects
            if item.track_id is not None
            and self._tracks[item.track_id].frames >= self._confirm_frames
        ]
        decision = self._gate.decide(frame.timestamp, confirmed)
        if decision.keyframe:
            self.stats.keyframes += 1
            self.stats.reasons[decision.reason] += 1
            self._caption(frame, image, summary)

        # An identity already on a track in view can't go to another one: two objects in
        # the same picture are two objects.
        active = {
            self._tracks[item.track_id].identity
            for item in confirmed
            if self._tracks[item.track_id].identity
        }
        reports = [
            self._detection(frame, item, image, active)
            for item in confirmed
            if self._due(self._tracks[item.track_id], frame)
        ]
        self.stats.reports += len(reports)
        if reports:
            self._borrow_caption(frame, summary)
        return reports

    def _update_track(self, item: TrackedObject, moment: datetime, image) -> None:
        if item.track_id is None:
            return
        track = self._tracks.get(item.track_id)
        if track is None:
            track = self._tracks[item.track_id] = _Track(moment, item.centre, item.size)
        track.frames += 1
        track.types[item.object_type] += 1
        if item.object_type in VEHICLE_TYPES:
            if colour := vehicle_colour(image, item.box):
                track.colours[colour] += 1
        dx = item.centre[0] - track.first_centre[0]
        dy = item.centre[1] - track.first_centre[1]
        track.moved = max(track.moved, (dx * dx + dy * dy) ** 0.5)
        track.size = max(track.size, item.size)

    def _due(self, track: _Track, frame: Frame) -> bool:
        """A confirmed object that has not been reported yet, or not for a while."""
        if track.frames < self._confirm_frames:
            return False
        if track.last_report is None:
            return True
        return (frame.timestamp - track.last_report).total_seconds() >= self._report_seconds

    def _caption(self, frame: Frame, image, summary: str) -> None:
        if self._captioner is None:
            return
        started = time.perf_counter()
        try:
            caption = self._captioner.caption(image, summary)
        except Exception as error:  # the frame is still logged from the detector
            self.stats.caption_failures += 1
            self.warning = f"caption failed: {error}"
            return
        finally:
            self.stats.caption_seconds += time.perf_counter() - started
        self.stats.captions += 1
        self._last_caption = (frame.timestamp, caption)
        frame.description = f"{caption} Detector: {summary}."

    def _borrow_caption(self, frame: Frame, summary: str) -> None:
        """A logged frame with no caption of its own quotes the latest one, dated.

        Without this, a search for the words in the caption would miss the frame the log
        line points to whenever the heartbeat falls between two keyframes.
        """
        if frame.description != summary or self._last_caption is None:
            return
        moment, caption = self._last_caption
        age = (frame.timestamp - moment).total_seconds()
        if 0 <= age <= self._caption_reuse_seconds:
            frame.description = f"{caption} Detector: {summary}. (caption from {age:.0f} s earlier)"

    def _detection(self, frame: Frame, item: TrackedObject, image, active: set[str]) -> Detection:
        track = self._tracks[item.track_id]
        track.last_report = frame.timestamp
        return Detection(
            object_type=track.object_type(),
            colour=track.colour(),
            action=self._action(track, frame.timestamp),
            confidence=item.confidence,
            track_key=self._identify(frame, item, track, image, active),
        )

    def _identify(self, frame: Frame, item: TrackedObject, track: _Track, image,
                  active: set[str]) -> str:
        """The key the memory uses to recognise this object in later reports.

        Normally the tracker's number within the clip. With re-identification on, a new
        vehicle track first looks for an earlier vehicle (this clip's lost tracks, or
        another clip's) whose crop looks the same, and takes over that key.
        """
        if track.identity:
            return track.identity
        key = f"{frame.source}#{item.track_id}"
        if (
            self._embedder is not None
            and self._reid_threshold is not None
            and track.object_type() in VEHICLE_TYPES
        ):
            vector = self._crop_vector(image, item.box)
            best, best_score = None, self._reid_threshold
            for identity, known in self._identities.items():
                score = float(vector @ known)
                if identity not in active and score >= best_score:
                    best, best_score = identity, score
            if best is not None:
                key = best
                self.stats.reidentified += 1
            else:
                self._identities[key] = vector
        track.identity = key
        active.add(key)
        return key

    def _crop_vector(self, image, box) -> "np.ndarray":
        x1, y1, x2, y2 = box
        pad_x, pad_y = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        crop = image[
            max(int(y1 - pad_y), 0) : int(y2 + pad_y), max(int(x1 - pad_x), 0) : int(x2 + pad_x)
        ]
        return self._embedder.embed_array(crop)

    def _action(self, track: _Track, moment: datetime) -> str | None:
        """"parked" for a vehicle that has stayed where it was for a while."""
        stayed = (moment - track.first_time).total_seconds() >= self._parked_seconds
        if stayed and track.object_type() in VEHICLE_TYPES and track.moved < 0.3 * track.size:
            return "parked"
        return None


def summarise(objects: list[TrackedObject]) -> str:
    """The detector's counts in words, for example "2 cars, 1 person"."""
    if not objects:
        return "nothing detected"
    counts = Counter(item.object_type for item in objects)
    parts = []
    for name, count in sorted(counts.items()):
        plural = name if count == 1 else ("people" if name == "person" else f"{name}s")
        parts.append(f"{count} {plural}")
    return ", ".join(parts)
