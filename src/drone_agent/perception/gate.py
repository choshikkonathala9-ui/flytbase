"""Decides which frames are worth the slow vision model.

The detector sees every sampled frame, but a caption takes seconds, so only keyframes get one:

- something new came into view,
- a person moved a lot compared with their own size since the last keyframe, or
- something has been in view for a while.

Vehicles aren't checked for movement, because from a moving drone everything on the ground
appears to move. A change that happens too soon after the last keyframe is held back and acted
on once the minimum gap has passed, so it's delayed rather than lost. An empty scene is never
a keyframe.

The gate only limits captions. Logging and alerts don't wait for it.
"""

from dataclasses import dataclass
from datetime import datetime

from drone_agent.config import GateConfig
from drone_agent.perception.detector import TrackedObject


@dataclass(frozen=True)
class GateDecision:
    keyframe: bool
    reason: str = ""


def _identity(index: int, item: TrackedObject) -> str:
    # An object the tracker has not confirmed is told apart by type and position in the list.
    return f"#{item.track_id}" if item.track_id is not None else f"{item.object_type}?{index}"


class KeyframeGate:
    def __init__(self, settings: GateConfig) -> None:
        self._settings = settings
        self.reset()

    def reset(self) -> None:
        self._last_time: datetime | None = None
        self._last_seen: dict[str, tuple[float, float]] = {}  # identity -> centre

    def decide(self, now: datetime, objects: list[TrackedObject]) -> GateDecision:
        if not objects:
            # Leaving the view forgets the objects, so a return counts as something new.
            self._last_seen = {}
            return GateDecision(False)

        current = {_identity(i, item): item for i, item in enumerate(objects)}
        reason = self._reason(now, current)
        if not reason:
            return GateDecision(False)
        elapsed = (now - self._last_time).total_seconds() if self._last_time else float("inf")
        if elapsed < self._settings.min_interval_seconds:
            return GateDecision(False)  # still pending: seen again on the next frame

        self._last_time = now
        self._last_seen = {key: item.centre for key, item in current.items()}
        return GateDecision(True, reason)

    def _reason(self, now: datetime, current: dict[str, TrackedObject]) -> str:
        if self._last_time is None or not self._last_seen:
            return "something came into view"
        if current.keys() - self._last_seen.keys():
            return "new object"
        for key, item in current.items():
            if item.object_type != "person":
                continue
            x, y = self._last_seen[key]
            moved = ((item.centre[0] - x) ** 2 + (item.centre[1] - y) ** 2) ** 0.5
            if moved > self._settings.movement_fraction * item.size:
                return "person moved"
        if (now - self._last_time).total_seconds() >= self._settings.max_interval_seconds:
            return "periodic check"
        return ""
