"""Facts read from the index, written as short lines.

The agent tools, the recommendations and the summaries all take their evidence from here, so
counting and grouping happen in code and not in the language model. Frame references are
written [F12] so citations can be checked.
"""

from datetime import date, datetime, time

from drone_agent.config import Config
from drone_agent.index.database import Database
from drone_agent.index.search import EventQuery, search_events, time_conditions
from drone_agent.models import Entity, Severity
from drone_agent.phrasing import describe
from drone_agent.vocabulary import HAZARD_TYPES, VEHICLE_TYPES

# name, first minute, last minute
PERIODS = (
    ("night", time(0, 0), time(5, 59)),
    ("morning", time(6, 0), time(11, 59)),
    ("afternoon", time(12, 0), time(17, 59)),
    ("evening", time(18, 0), time(23, 59)),
)


def fit(lines: list[str], max_chars: int) -> str:
    """Join lines up to the budget, saying how many were left out."""
    kept: list[str] = []
    used = 0
    for index, line in enumerate(lines):
        if used + len(line) + 1 > max_chars and kept:
            omitted = len(lines) - index
            kept.append(f"({omitted} more lines omitted: narrow the search)")
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept)


def refs(frame_ids: list[int], limit: int = 8) -> str:
    unique = list(dict.fromkeys(frame_ids))
    if len(unique) > limit:  # keep the first and the most recent
        unique = unique[: limit // 2] + unique[-limit // 2 :]
    return "".join(f"[F{i}]" for i in unique)


def recorded_days(db: Database) -> list[date]:
    rows = db.query("SELECT DISTINCT substr(ts, 1, 10) FROM frames ORDER BY 1")
    return [date.fromisoformat(row[0]) for row in rows]


def event_lines(db: Database, query: EventQuery) -> list[str]:
    hits = search_events(db, query)
    if not hits:
        return []
    # Counted here: a long list is too much for a small model to count reliably, and the
    # tool result may be cut to fit the context window.
    objects: dict[str, set] = {}
    for position, hit in enumerate(hits):
        # An event with no remembered object counts as one of its own.
        objects.setdefault(hit.object_type, set()).add(hit.entity_id or f"event{position}")
    distinct = ", ".join(f"{len(ids)} {kind}" for kind, ids in sorted(objects.items()))
    lines = [
        f"Counted by code: {len(hits)} events, {sum(map(len, objects.values()))} distinct "
        f"objects ({distinct})."
    ]
    lines += [
        f"[F{hit.frame_id}] {hit.timestamp:%Y-%m-%d %H:%M} {hit.message}"
        + (f" (E{hit.entity_id})" if hit.entity_id else "")
        for hit in hits
    ]
    return lines


def _window(
    day: date | None, start: time | None, end: time | None, zone: str | None = None
) -> tuple[str, list]:
    """One SQL condition on the ``ts`` column and optionally the ``zone`` column."""
    clauses, values = time_conditions("ts", day, start, end)
    if zone:
        clauses.append("zone = ?")
        values.append(zone)
    return " AND ".join(["1 = 1", *clauses]), values


def overview_lines(
    db: Database,
    day: date | None = None,
    start: time | None = None,
    end: time | None = None,
    zone: str | None = None,
) -> list[str]:
    """Every distinct object seen, grouped by kind."""
    condition, values = _window(day, start, end, zone)
    rows = db.query(
        f"SELECT entity_id, object_type, frame_id, ts FROM events WHERE {condition} "
        "ORDER BY ts, id",
        values,
    )
    if not rows:
        return ["No objects were recorded."]

    entities = {entity.id: entity for entity in db.list_entities()}
    seen: dict[int, list] = {}
    hazards: dict[str, list] = {}
    for row in rows:
        if row["entity_id"] is None:
            hazards.setdefault(row["object_type"], []).append(row)
        else:
            seen.setdefault(row["entity_id"], []).append(row)

    def sighted(sightings: list) -> str:
        """When and where to look, for example "seen 2026-12-01 08:15 to ... [F7]"."""
        first, last = (sightings[i]["ts"][:16].replace("T", " ") for i in (0, -1))
        period = first if first == last else f"{first} to {last}"
        return f"seen {period} {refs([s['frame_id'] for s in sightings])}"

    def line(entity: Entity, sightings: list) -> str:
        known = f", known: {entity.known_as}" if entity.known_as else ""
        return f"- E{entity.id} {describe(entity)}{known}, {sighted(sightings)}"

    lines: list[str] = []
    groups = (
        ("Vehicles", lambda kind: kind in VEHICLE_TYPES),
        ("People", lambda kind: kind == "person"),
        ("Animals", lambda kind: kind == "animal"),
    )
    for title, belongs in groups:
        members = [(entities[i], f) for i, f in seen.items() if belongs(entities[i].object_type)]
        if members:
            note = " (one person may be listed twice)" if title == "People" else ""
            lines.append(f"{title}: {len(members)}{note}")
            lines += [line(entity, sightings) for entity, sightings in members]
    for kind in HAZARD_TYPES:
        if kind in hazards:
            lines.append(f"Hazard: {kind}, {sighted(hazards[kind])}")
    return lines


def visit_lines(
    db: Database,
    config: Config,
    day: date | None = None,
    colour: str | None = None,
    make_model: str | None = None,
    object_types: tuple[str, ...] = (),
) -> list[str]:
    """Each vehicle's visits: when it came, and when it left if that was seen."""
    lines: list[str] = []
    for entity in db.list_entities():
        if (
            entity.object_type not in VEHICLE_TYPES
            or (colour and entity.colour != colour)
            or (make_model and entity.make_model != make_model)
            or (object_types and entity.object_type not in object_types)
        ):
            continue
        visits = db.query(
            "SELECT * FROM visits WHERE entity_id = ? ORDER BY started_at", (entity.id,)
        )
        if day:
            visits = [v for v in visits if v["started_at"].startswith(day.isoformat())]
        if not visits:
            continue

        status = f"known: {entity.known_as}" if entity.known_as else "unknown vehicle"
        when = f" on {day}" if day else ""
        lines.append(
            f"E{entity.id} {describe(entity)} ({status}): {len(visits)} visit(s){when}"
        )
        for number, visit in enumerate(visits, start=1):
            first = datetime.fromisoformat(visit["started_at"])
            text = f"  visit {number}: first seen {first:%Y-%m-%d %H:%M} [F{visit['frame_id']}]"
            left = db.query(
                "SELECT frame_id, ts FROM events WHERE entity_id = ? AND action = 'leaving' "
                "AND ts = ?",
                (entity.id, visit["ended_at"]),
            )
            if left:
                gone = datetime.fromisoformat(left[0]["ts"])
                text += f", seen leaving {gone:%H:%M} [F{left[0]['frame_id']}]"
            else:
                text += ", no departure observed (it may have left unseen)"
            lines.append(text)
    return lines or ["No matching vehicle visits."]


def alert_lines(
    db: Database,
    minimum: Severity = Severity.INFO,
    day: date | None = None,
    start: time | None = None,
    end: time | None = None,
    zone: str | None = None,
    by_time: bool = False,
) -> list[str]:
    """Most severe first, or in time order with ``by_time``."""
    condition, values = _window(day, start, end, zone)
    order = "ts, severity DESC" if by_time else "severity DESC, ts"
    rows = db.query(
        f"SELECT * FROM alerts WHERE severity >= ? AND {condition} ORDER BY {order}",
        [int(minimum), *values],
    )
    return [
        f"[F{row['frame_id']}] {row['ts'][:10]} {Severity(row['severity']).name}: "
        f"{row['message']} (rule {row['rule_id']})"
        for row in rows
    ] or ["No alerts were raised."]


def drone_lines(
    db: Database, day: date | None = None, start: time | None = None, end: time | None = None
) -> list[str]:
    """Drone health: safety alerts, extremes and gaps rather than every sample."""
    condition, values = _window(day, start, end)
    rows = db.query(
        f"SELECT id, ts, zone, altitude_m, battery_pct, drone_status FROM frames "
        f"WHERE {condition} ORDER BY ts, id",
        values,
    )
    if not rows:
        return ["No frames in that period."]

    def at(row) -> str:
        return f"{row['ts'][:10]} {row['ts'][11:16]} [F{row['id']}]"

    lines = [f"Frames: {len(rows)}, from {at(rows[0])} to {at(rows[-1])}"]
    batteries = [r for r in rows if r["battery_pct"] is not None]
    if batteries:
        low = min(batteries, key=lambda r: r["battery_pct"])
        lines.append(f"Lowest battery: {low['battery_pct']:g}% at {at(low)}")
        lines.append(f"Latest battery: {batteries[-1]['battery_pct']:g}% at {at(batteries[-1])}")
    altitudes = [r for r in rows if r["altitude_m"] is not None]
    if altitudes:
        high = max(altitudes, key=lambda r: r["altitude_m"])
        lines.append(f"Highest altitude: {high['altitude_m']:g} m at {at(high)}")
    lost = [r for r in rows if r["drone_status"] is None]
    lines.append(f"Frames without telemetry: {len(lost)}")
    lines += [f"- telemetry lost at {at(row)}" for row in lost]

    # The rules have already judged altitude, geofence, battery and link problems.
    warnings = db.query(
        f"SELECT * FROM alerts WHERE rule_id LIKE 'R5-%' AND {condition} ORDER BY ts, id",
        values,
    )
    lines.append(f"Drone safety alerts: {len(warnings) or 'none'}")
    lines += [
        f"- [F{w['frame_id']}] {w['ts'][:10]} {Severity(w['severity']).name}: {w['message']}"
        for w in warnings
    ]
    return lines


def frame_count(db: Database, day: date, start: time, end: time) -> int:
    condition, values = _window(day, start, end)
    return db.query(f"SELECT count(*) FROM frames WHERE {condition}", values)[0][0]
