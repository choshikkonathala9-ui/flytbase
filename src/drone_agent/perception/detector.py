"""Object detection and tracking with YOLO and ByteTrack.

One frame per call: batching several frames used more memory than a 6 GB card has to spare.
The tracker keeps its state between calls, so an object keeps its number from frame to frame.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from drone_agent.config import DetectorConfig

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class TrackedObject:
    object_type: str
    confidence: float
    box: Box
    track_id: int | None = None  # None until the tracker has confirmed the object

    @property
    def centre(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    @property
    def size(self) -> float:
        """The longer side, in pixels. Movement is measured relative to this."""
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])


class YoloTracker:
    def __init__(self, settings: DetectorConfig, weights: Path) -> None:
        # Imported here: torch and ultralytics are only needed for real video.
        # Ultralytics would otherwise pip-install a missing package on its own.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        import torch
        from ultralytics import YOLO, settings as ultralytics_settings

        ultralytics_settings.update({"sync": False})  # no analytics from security footage
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"detector weights not found: {weights}")
        self._settings = settings
        self._device = 0 if torch.cuda.is_available() else "cpu"
        self._precision = 16 if self._device == 0 else None  # half precision on the GPU
        self._model = YOLO(str(weights))

    def reset(self) -> None:
        """Forget tracked objects, for example at the start of another clip."""
        predictor = self._model.predictor
        for tracker in getattr(predictor, "trackers", []) or []:
            tracker.reset()

    def track(self, image) -> list[TrackedObject]:
        """Objects of the configured classes in one BGR image."""
        result = self._model.track(
            image,
            persist=True,
            tracker="bytetrack.yaml",
            device=self._device,
            quantize=self._precision,
            imgsz=self._settings.image_size,
            conf=self._settings.confidence,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        found = []
        for box, confidence, class_index, track_id in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), ids, strict=True
        ):
            object_type = self._settings.classes.get(result.names[class_index])
            if object_type:
                found.append(TrackedObject(object_type, confidence, tuple(box), track_id))
        return found
