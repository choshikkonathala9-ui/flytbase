"""Video clips as frames plus telemetry.

A manifest lists the clips to play, when each one counts as recorded on the property's clock,
and where the drone is. The footage has no clock or telemetry, so both are made up here, the
same way telemetry is for text frames:

    clips:
      - file: ../footage/pexels_villa/clip.mp4    # relative to the manifest
        start: 2026-12-01T02:10:00                # the property's local time
        zone: driveway
        fps: 2                                    # optional, default comes from config
        source: villa-1                           # optional, defaults to the file name
"""

from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from pydantic import ValidationError

from drone_agent.config import SiteConfig, StrictModel, VideoConfig
from drone_agent.ingest.telemetry import simulate_telemetry
from drone_agent.ingest.text_log import Record
from drone_agent.models import Frame


class VideoError(Exception):
    """A clip or manifest that cannot be used."""


class ClipSpec(StrictModel):
    file: Path
    start: datetime
    zone: str
    source: str | None = None
    fps: float | None = None
    battery_pct: float | None = None
    altitude_m: float | None = None

    @property
    def name(self) -> str:
        return self.source or self.file.stem


def load_manifest(path: Path | str) -> list[ClipSpec]:
    """Clips in the order they were recorded."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        specs = [ClipSpec(**entry) for entry in raw.get("clips", [])]
    except (yaml.YAMLError, ValidationError, TypeError, AttributeError) as error:
        raise VideoError(f"{path.name}: {error}") from error
    if not specs:
        raise VideoError(f"{path.name}: no clips listed")
    for spec in specs:
        if not spec.file.is_absolute():
            spec.file = (path.parent / spec.file).resolve()
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise VideoError(f"{path.name}: clip names must be unique, got {names}")
    return sorted(specs, key=lambda spec: spec.start)


def sample_clip(
    spec: ClipSpec, site: SiteConfig, settings: VideoConfig, frames_root: Path | None = None
) -> Iterator[Record]:
    """Yield one record per sampled frame: the saved JPEG and matching telemetry."""
    import cv2  # imported here so the text pipeline does not need OpenCV

    zone = site.zone_by_alias(spec.zone)
    if zone is None:
        raise VideoError(f"{spec.name}: unknown zone '{spec.zone}'")
    if not spec.file.is_file():
        raise VideoError(f"{spec.name}: file not found: {spec.file}")
    fps = settings.sample_fps if spec.fps is None else spec.fps  # 0 is an error, not a default
    if fps <= 0:
        raise VideoError(f"{spec.name}: fps must be positive")

    folder = (frames_root or settings.frames_path()) / spec.name
    folder.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(spec.file))
    if not capture.isOpened():
        raise VideoError(f"{spec.name}: cannot open {spec.file.name}")
    try:
        native_fps = capture.get(cv2.CAP_PROP_FPS)
        if not native_fps or native_fps <= 0:
            raise VideoError(f"{spec.name}: the file reports no frame rate")
        overrides = {
            key: value
            for key, value in (("battery_pct", spec.battery_pct), ("altitude_m", spec.altitude_m))
            if value is not None
        }
        number = 0
        index = 0
        next_sample = 0.0
        while capture.grab():
            seconds = index / native_fps
            index += 1
            if seconds + 1e-6 < next_sample:
                continue
            ok, image = capture.retrieve()
            if not ok:
                continue
            next_sample += 1 / fps
            number += 1
            # Stored frames are shrunk to the size the detector works at anyway.
            scale = settings.max_side_px / max(image.shape[:2])
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            path = folder / f"f{number:05d}.jpg"
            cv2.imwrite(
                str(path), image, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality]
            )
            moment = spec.start + timedelta(seconds=seconds)
            frame = Frame(
                source=spec.name, number=number, timestamp=moment, image_path=str(path)
            )
            yield Record(frame, simulate_telemetry(site, moment, zone.id, **overrides))
    finally:
        capture.release()
