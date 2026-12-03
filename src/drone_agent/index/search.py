"""Querying the index by object, colour, place, time and text."""

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from drone_agent.config import SiteConfig
from drone_agent.index.database import Database
from drone_agent.vocabulary import (
    COLOURS,
    MAKE_MODELS,
    OBJECT_WORDS,
    VEHICLE_TYPES,
    word_pattern,
)

OBJECT_PATTERN, OBJECT_LOOKUP = word_pattern(OBJECT_WORDS)
CLOCK = r"(\d{1,2}:\d{2})"


@dataclass
class EventQuery:
    object_types: tuple[str, ...] = ()
    colour: str | None = None
    make_model: str | None = None
    zone: str | None = None
    on_date: date | None = None
    start_time: time | None = None
    end_time: time | None = None
    text: str | None = None
    limit: int = 500


@dataclass
class EventHit:
    frame_id: int  # unique across the index; cited as [F<id>]
    entity_id: int | None
    frame_no: int
    source: str
    timestamp: datetime
    zone: str | None
    object_type: str
    message: str
    description: str


def expand_object_type(object_type: str) -> tuple[str, ...]:
    """"vehicle" matches every kind of vehicle."""
    return VEHICLE_TYPES if object_type == "vehicle" else (object_type,)


def time_conditions(
    column: str, day: date | None, start: time | None, end: time | None
) -> tuple[list[str], list[str]]:
    """SQL conditions for a day and an inclusive clock window on a timestamp column.

    A start later than the end is a window across midnight. With a day, it is the
    night beginning that day and ending the next morning.
    """
    from_clock = f"{start:%H:%M}" if start else None
    to_clock = f"{end:%H:%M}" if end else None
    clock = f"substr({column}, 12, 5)"
    overnight = bool(start and end and start > end)

    if day and overnight:
        minute = f"substr({column}, 1, 16)"
        return (
            [f"{minute} >= ?", f"{minute} <= ?"],
            [f"{day}T{from_clock}", f"{day + timedelta(days=1)}T{to_clock}"],
        )

    clauses: list[str] = []
    values: list[str] = []
    if day:
        clauses.append(f"substr({column}, 1, 10) = ?")
        values.append(day.isoformat())
    if overnight:
        clauses.append(f"({clock} >= ? OR {clock} <= ?)")
        values += [from_clock, to_clock]
    else:
        if from_clock:
            clauses.append(f"{clock} >= ?")
            values.append(from_clock)
        if to_clock:
            clauses.append(f"{clock} <= ?")
            values.append(to_clock)
    return clauses, values


SMALL_WORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "with", "by", "and", "is", "was", "out",
    "from", "for", "it", "its", "there",
}


@dataclass(frozen=True)
class CaptionHit:
    frame_id: int
    timestamp: datetime
    zone: str | None
    description: str


def search_frame_text(
    db: Database,
    words: str,
    on_date: date | None = None,
    start: time | None = None,
    end: time | None = None,
    limit: int = 8,
    min_gap_seconds: float = 5.0,
    any_word: bool = False,
) -> list[CaptionHit]:
    """Frames whose description contains every word, best match first.

    With ``any_word`` a frame needs only one of the content words (small words like "of"
    are ignored) and the ranking puts those with most of them first.

    Unlike ``search_events`` this also finds frames with no logged event. Neighbouring
    frames of one scene carry almost the same caption, so hits closer than
    ``min_gap_seconds`` to a better one are skipped.
    """
    terms = re.findall(r"\w+", words)
    if any_word:
        terms = [term for term in terms if term.lower() not in SMALL_WORDS]
    if not terms:
        return []
    clauses, values = time_conditions("f.ts", on_date, start, end)
    where = "".join(f" AND {clause}" for clause in clauses)
    rows = db.query(
        "SELECT f.id, f.ts, f.zone, f.description FROM frames_fts "
        "JOIN frames f ON f.id = frames_fts.rowid "
        f"WHERE frames_fts MATCH ?{where} ORDER BY frames_fts.rank, f.id LIMIT ?",
        # Quoting each term keeps the words from being read as FTS query syntax.
        [(" OR " if any_word else " ").join(f'"{term}"' for term in terms), *values, limit * 20],
    )
    hits: list[CaptionHit] = []
    for row in rows:
        moment = datetime.fromisoformat(row["ts"])
        if any(abs((moment - hit.timestamp).total_seconds()) < min_gap_seconds for hit in hits):
            continue
        hits.append(CaptionHit(row["id"], moment, row["zone"], row["description"]))
        if len(hits) == limit:
            break
    return hits


def search_events(db: Database, query: EventQuery) -> list[EventHit]:
    clauses: list[str] = []
    parameters: list[object] = []

    def where(clause: str, *values: object) -> None:
        clauses.append(clause)
        parameters.extend(values)

    if query.object_types:
        marks = ", ".join("?" * len(query.object_types))
        where(f"e.object_type IN ({marks})", *query.object_types)
    if query.colour:
        where("e.colour = ?", query.colour)
    if query.make_model:
        where("e.make_model = ?", query.make_model)
    if query.zone:
        where("e.zone = ?", query.zone)
    time_clauses, time_values = time_conditions(
        "e.ts", query.on_date, query.start_time, query.end_time
    )
    clauses += time_clauses
    parameters += time_values

    if query.text and (terms := re.findall(r"\w+", query.text)):
        # Quoting each term keeps user text from being read as FTS query syntax.
        where(
            "f.id IN (SELECT rowid FROM frames_fts WHERE frames_fts MATCH ?)",
            " ".join(f'"{term}"' for term in terms),
        )

    condition = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.query(
        "SELECT e.frame_id, e.entity_id, f.frame_no, f.source, e.ts, e.zone, e.object_type, "
        "e.message, f.description "
        f"FROM events e JOIN frames f ON f.id = e.frame_id {condition} "
        "ORDER BY e.ts, e.id LIMIT ?",
        [*parameters, query.limit],
    )
    return [
        EventHit(
            frame_id=row["frame_id"],
            entity_id=row["entity_id"],
            frame_no=row["frame_no"],
            source=row["source"],
            timestamp=datetime.fromisoformat(row["ts"]),
            zone=row["zone"],
            object_type=row["object_type"],
            message=row["message"],
            description=row["description"],
        )
        for row in rows
    ]


def parse_query(text: str, site: SiteConfig, today: date | None = None) -> EventQuery:
    """Read a simple request such as "show all truck events at the garage after 11:00".

    Raises ValueError if nothing in the request is understood, so that an unknown
    word never silently returns every event.
    """
    remaining = text.lower()
    query = EventQuery()

    if match := re.search(rf"between {CLOCK} and {CLOCK}", remaining):
        query.start_time, query.end_time = _clock(match[1]), _clock(match[2])
    else:
        if match := re.search(rf"(?:after|since|from) {CLOCK}", remaining):
            query.start_time = _clock(match[1])
        if match := re.search(rf"(?:before|until) {CLOCK}", remaining):
            query.end_time = _clock(match[1])
        if match := re.search(rf"\bat {CLOCK}", remaining):
            query.start_time = query.end_time = _clock(match[1])

    if match := re.search(r"\d{4}-\d{2}-\d{2}", remaining):
        query.on_date = date.fromisoformat(match[0])
    elif re.search(r"\btoday\b", remaining):
        query.on_date = today

    for pattern, name, _ in MAKE_MODELS:
        if re.search(rf"\b{pattern}\b", remaining):
            query.make_model = name
            remaining = re.sub(rf"\b{pattern}\b", " ", remaining)

    zones = {zone.id: tuple(a.lower() for a in zone.aliases) for zone in site.zones}
    zone_pattern, zone_lookup = word_pattern(zones)
    if match := zone_pattern.search(remaining):
        query.zone = zone_lookup[match[0]]
        remaining = zone_pattern.sub(" ", remaining)

    object_types: list[str] = []
    for word in OBJECT_PATTERN.findall(remaining):
        object_types.extend(expand_object_type(OBJECT_LOOKUP[word]))
    query.object_types = tuple(dict.fromkeys(object_types))

    for word in re.findall(r"[a-z]+", remaining):
        if word in COLOURS:
            query.colour = COLOURS[word]
            break

    understood = any(
        (
            query.object_types, query.colour, query.make_model, query.zone,
            query.on_date, query.start_time, query.end_time,
        )
    )
    if not understood and not re.search(r"\b(?:all events|everything)\b", remaining):
        raise ValueError(f"did not understand the query: {text!r}")
    return query


def _clock(value: str) -> time:
    hours, minutes = value.split(":")
    return time(int(hours), int(minutes))
