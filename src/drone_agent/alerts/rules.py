"""The alert rules.

A rule looks at one frame in context and yields candidates. It doesn't worry about repeats;
the engine suppresses those using each candidate's dedupe_key.

R1  person in a restricted zone during quiet hours
R2  that person is loitering (replaces R1 for the frame)
R3  unknown vehicle on the property during quiet hours
R4  unknown vehicle enters repeatedly in one day
R5  drone safety: battery, altitude, geofence, telemetry
R6  fire or smoke
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

from drone_agent.config import Config, SiteConfig
from drone_agent.models import Frame, Sighting, Telemetry
from drone_agent.phrasing import clock, describe, label, times
from drone_agent.vocabulary import HAZARD_TYPES, VEHICLE_TYPES

METRES_PER_DEGREE = 111_320


@dataclass
class FrameContext:
    frame: Frame
    telemetry: Telemetry | None
    sightings: list[Sighting]


@dataclass(frozen=True)
class Candidate:
    rule_id: str
    message: str
    dedupe_key: str
    zone: str | None = None
    entity_id: int | None = None


def intrusion_rules(context: FrameContext, config: Config) -> Iterator[Candidate]:
    """R1 and R2."""
    moment = context.frame.timestamp
    if not config.rules.quiet_hours.contains(moment):
        return
    for sighting in context.sightings:
        if sighting.detection.object_type != "person":
            continue
        zone = config.site.zone(sighting.zone)
        # An unknown place is treated as restricted: better a false alarm than a miss.
        if zone and not zone.restricted:
            continue

        place = config.site.zone_name(sighting.zone)
        entity_id = sighting.entity.id
        loitering = (
            sighting.detection.action == "loitering"
            or sighting.dwell_seconds >= config.rules.thresholds.loiter_seconds
        )
        who = label(sighting.detection)
        if loitering:
            rule_id = "R2"
            message = f"{who} loitering at {place}, {clock(moment)}."
        else:
            rule_id = "R1"
            message = f"{who} detected at {place} during quiet hours, {clock(moment)}."
        yield Candidate(rule_id, message, f"{rule_id}:{entity_id}", sighting.zone, entity_id)


def vehicle_rules(context: FrameContext, config: Config) -> Iterator[Candidate]:
    """R3 and R4. Known vehicles are ignored."""
    moment = context.frame.timestamp
    for sighting in context.sightings:
        entity = sighting.entity
        if (
            sighting.detection.object_type not in VEHICLE_TYPES
            or entity is None
            or entity.known_as
        ):
            continue
        place = config.site.zone_name(sighting.zone)
        if config.rules.quiet_hours.contains(moment):
            yield Candidate(
                "R3",
                f"Unknown {describe(sighting.detection)} at {place} during quiet hours, "
                f"{clock(moment)}.",
                f"R3:{entity.id}",
                sighting.zone,
                entity.id,
            )
        if sighting.new_visit and sighting.visits_today >= config.rules.thresholds.repeat_visits:
            yield Candidate(
                "R4",
                f"{label(sighting.detection)} entered {times(sighting.visits_today)} today, "
                f"{clock(moment)}.",
                f"R4:{entity.id}:{moment.date()}:{sighting.visits_today}",
                sighting.zone,
                entity.id,
            )


def hazard_rules(context: FrameContext, config: Config) -> Iterator[Candidate]:
    """R6."""
    for sighting in context.sightings:
        kind = sighting.detection.object_type
        if kind not in HAZARD_TYPES:
            continue
        place = config.site.zone_name(sighting.zone)
        yield Candidate(
            "R6",
            f"{kind.capitalize()} reported at {place}, {clock(context.frame.timestamp)}.",
            f"R6:{kind}:{sighting.zone}",
            sighting.zone,
        )


def drone_safety_rules(context: FrameContext, config: Config) -> Iterator[Candidate]:
    """R5."""
    at = clock(context.frame.timestamp)
    telemetry = context.telemetry
    if telemetry is None:
        yield Candidate(
            "R5-telemetry",
            f"No current drone telemetry for frame {context.frame.number}, {at}.",
            f"R5-telemetry:{context.frame.source}",
        )
        return

    limits = config.rules.thresholds
    zone = telemetry.zone

    def candidate(rule_id: str, message: str) -> Candidate:
        return Candidate(rule_id, f"{message}, {at}.", rule_id, zone)

    battery = telemetry.battery_pct
    if battery is not None and telemetry.status != "docked":
        if battery <= limits.critical_battery_pct:
            yield candidate("R5-battery-critical", f"Drone battery critical ({battery:g}%)")
        elif battery <= limits.low_battery_pct:
            yield candidate("R5-battery", f"Drone battery low ({battery:g}%)")

    altitude = telemetry.altitude_m
    if altitude is not None and telemetry.status == "patrolling":
        if not limits.min_altitude_m <= altitude <= limits.max_altitude_m:
            yield candidate("R5-altitude", f"Drone altitude out of range ({altitude:g} m)")

    if telemetry.latitude is not None and telemetry.longitude is not None:
        distance = distance_from_home(telemetry.latitude, telemetry.longitude, config.site)
        if distance > config.site.geofence_radius_m:
            yield candidate("R5-geofence", f"Drone outside geofence ({distance:.0f} m from dock)")


def distance_from_home(latitude: float, longitude: float, site: SiteConfig) -> float:
    """Flat-earth approximation, accurate enough over a few hundred metres."""
    north = (latitude - site.home_latitude) * METRES_PER_DEGREE
    east = (
        (longitude - site.home_longitude)
        * METRES_PER_DEGREE
        * math.cos(math.radians(site.home_latitude))
    )
    return math.hypot(north, east)


ALL_RULES = (intrusion_rules, vehicle_rules, hazard_rules, drone_safety_rules)
