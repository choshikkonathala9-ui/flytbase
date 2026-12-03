"""One frame in, logs and alerts out.

    telemetry ─┐
               ├─> index frame ─> analyze ─> remember ─> log ─> alert
    frame ─────┘
"""

import logging
from dataclasses import dataclass, field

from drone_agent.alerts.engine import AlertEngine
from drone_agent.alerts.rules import FrameContext
from drone_agent.config import Config
from drone_agent.context.memory import EntityMemory
from drone_agent.index.database import Database
from drone_agent.ingest.telemetry import TelemetryBuffer
from drone_agent.models import Alert, Detection, Event, Frame, Telemetry
from drone_agent.perception import Analyzer, ImageEmbedder
from drone_agent.perception.text_analyzer import TextAnalyzer
from drone_agent.phrasing import log_message

logger = logging.getLogger(__name__)


@dataclass
class FrameResult:
    frame: Frame
    telemetry: Telemetry | None = None
    frame_id: int | None = None
    duplicate: bool = False
    late: bool = False
    analysis_error: str | None = None
    events: list[Event] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)


class Pipeline:
    def __init__(
        self,
        db: Database,
        config: Config,
        analyzer: Analyzer | None = None,
        embedder: "ImageEmbedder | None" = None,
        remember: bool = True,
    ) -> None:
        self._db = db
        self._config = config
        self._analyzer = analyzer or TextAnalyzer(config.site)
        self._embedder = embedder
        self._memory = EntityMemory(db, config, enabled=remember)
        self._alerts = AlertEngine(db, config)
        self._telemetry = TelemetryBuffer()

    def ingest_telemetry(self, sample: Telemetry) -> None:
        self._telemetry.add(sample)

    def process(self, frame: Frame) -> FrameResult:
        """Process one frame atomically: either all of its results are stored or none."""
        telemetry = self._telemetry.nearest(
            frame.timestamp, self._config.rules.telemetry.max_age_seconds
        )
        result = FrameResult(frame=frame, telemetry=telemetry)

        with self._db.transaction():
            latest = self._db.latest_timestamp()
            result.late = latest is not None and frame.timestamp < latest
            result.frame_id = self._db.add_frame(frame, telemetry, result.late)
            if result.frame_id is None:
                result.duplicate = True
                return result

            self._embed(frame, result.frame_id)
            detections = self._analyze(frame, result)
            claimed: set[int] = set()
            sightings = []
            for detection in detections:
                # What the description names is more precise than where the drone is.
                zone = detection.zone or (telemetry.zone if telemetry else None)
                sighting = self._memory.observe(
                    detection, zone, frame.timestamp, result.frame_id, claimed, result.late
                )
                sightings.append(sighting)

                event = Event(
                    frame_id=result.frame_id,
                    entity_id=sighting.entity.id if sighting.entity else None,
                    timestamp=frame.timestamp,
                    zone=zone,
                    object_type=detection.object_type,
                    colour=detection.colour,
                    make_model=detection.make_model,
                    action=detection.action,
                    confidence=detection.confidence,
                    message=log_message(
                        detection, self._config.site.zone_name(zone), frame.timestamp
                    ),
                )
                self._db.add_event(event)
                result.events.append(event)

            context = FrameContext(frame, telemetry, sightings)
            result.alerts = self._alerts.evaluate(context, result.frame_id)
        return result

    def _embed(self, frame: Frame, frame_id: int) -> None:
        """Store the image vector for visual search. Failing here loses only that search."""
        if not (self._embedder and frame.image_path):
            return
        try:
            vector = self._embedder.embed_file(frame.image_path)
            self._db.add_embedding(frame_id, self._embedder.name, vector.tobytes())
        except Exception:  # unreadable image, model problem
            logger.exception("Embedding failed for frame %s", frame.number)

    def _analyze(self, frame: Frame, result: FrameResult) -> list[Detection]:
        """An analyzer failure (such as an offline model) must not stop monitoring."""
        before = frame.description
        try:
            detections = self._analyzer.analyze(frame)
        except Exception as error:  # any model or runtime failure
            logger.exception("Analysis failed for frame %s", frame.number)
            result.analysis_error = f"{type(error).__name__}: {error}"
            self._db.set_analysis_error(result.frame_id, result.analysis_error)
            return []
        if frame.description != before:  # a video analyzer writes the description
            self._db.set_description(result.frame_id, frame.description)
        # A part that failed (for example the caption) is recorded, and the rest is kept.
        if warning := getattr(self._analyzer, "warning", None):
            result.analysis_error = warning
            self._db.set_analysis_error(result.frame_id, warning)
        return detections
