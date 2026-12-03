"""Simulated drone telemetry and its alignment with frames."""

import bisect
from datetime import datetime, timedelta

from drone_agent.config import SiteConfig
from drone_agent.models import Telemetry

DEFAULT_BATTERY_PCT = 90.0


def simulate_telemetry(
    site: SiteConfig,
    timestamp: datetime,
    zone_id: str | None,
    **overrides: object,
) -> Telemetry:
    """A sample for a drone at the zone's waypoint. Keyword arguments override fields."""
    zone = site.zone(zone_id)
    docked = zone is not None and zone.id == "dock"
    values: dict[str, object] = {
        "timestamp": timestamp,
        "zone": zone.id if zone else None,
        "latitude": zone.latitude if zone else None,
        "longitude": zone.longitude if zone else None,
        "altitude_m": zone.altitude_m if zone else None,
        "battery_pct": DEFAULT_BATTERY_PCT,
        "status": "docked" if docked else "patrolling",
    }
    values.update(overrides)
    return Telemetry(**values)


class TelemetryBuffer:
    """Keeps samples in time order, even when they arrive out of order."""

    def __init__(self, max_samples: int = 10_000) -> None:
        self._samples: list[Telemetry] = []
        self._max_samples = max_samples

    def add(self, sample: Telemetry) -> None:
        bisect.insort(self._samples, sample, key=lambda s: s.timestamp)
        if len(self._samples) > self._max_samples:
            del self._samples[0]

    def nearest(self, moment: datetime, max_age_seconds: float) -> Telemetry | None:
        """The sample closest in time to ``moment``, or None if none is close enough.

        Among samples with the same timestamp, the one received last wins.
        """
        index = bisect.bisect_right(self._samples, moment, key=lambda s: s.timestamp)
        neighbours = self._samples[max(index - 1, 0) : index + 1]
        if not neighbours:
            return None
        best = min(neighbours, key=lambda s: abs(s.timestamp - moment))
        if abs(best.timestamp - moment) > timedelta(seconds=max_age_seconds):
            return None
        return best
