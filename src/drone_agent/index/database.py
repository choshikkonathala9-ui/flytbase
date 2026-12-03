"""SQLite storage: every frame, what was seen in it, and the alerts raised.

Timestamps are stored as ``YYYY-MM-DDTHH:MM:SS`` text, which sorts and compares
correctly as text.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

from drone_agent.models import (
    Alert,
    Entity,
    Event,
    Frame,
    Recommendation,
    Severity,
    Telemetry,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    frame_no INTEGER NOT NULL,
    ts TEXT NOT NULL,
    description TEXT NOT NULL,
    image_path TEXT,
    zone TEXT,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    battery_pct REAL,
    drone_status TEXT,
    late INTEGER NOT NULL DEFAULT 0,
    analysis_error TEXT,
    UNIQUE (source, frame_no)
);
CREATE INDEX IF NOT EXISTS frames_ts ON frames (ts);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts
    USING fts5 (description, content='frames', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS frames_after_insert AFTER INSERT ON frames BEGIN
    INSERT INTO frames_fts (rowid, description) VALUES (new.id, new.description);
END;
CREATE TRIGGER IF NOT EXISTS frames_after_update AFTER UPDATE OF description ON frames BEGIN
    INSERT INTO frames_fts (frames_fts, rowid, description)
        VALUES ('delete', old.id, old.description);
    INSERT INTO frames_fts (rowid, description) VALUES (new.id, new.description);
END;

-- One vector per frame and model, as float32 bytes (see index/visual.py).
CREATE TABLE IF NOT EXISTS frame_embeddings (
    frame_id INTEGER PRIMARY KEY REFERENCES frames (id),
    model TEXT NOT NULL,
    vector BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    object_type TEXT NOT NULL,
    colour TEXT,
    make_model TEXT,
    known_as TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    last_zone TEXT,
    on_property INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS entities_type_seen ON entities (object_type, last_seen);

CREATE TABLE IF NOT EXISTS visits (
    id INTEGER PRIMARY KEY,
    entity_id INTEGER NOT NULL REFERENCES entities (id),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    frame_id INTEGER NOT NULL REFERENCES frames (id)
);
CREATE INDEX IF NOT EXISTS visits_entity ON visits (entity_id, started_at);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    frame_id INTEGER NOT NULL REFERENCES frames (id),
    entity_id INTEGER REFERENCES entities (id),
    ts TEXT NOT NULL,
    zone TEXT,
    object_type TEXT NOT NULL,
    colour TEXT,
    make_model TEXT,
    action TEXT,
    confidence REAL NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_type_ts ON events (object_type, ts);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS events_frame ON events (frame_id);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY,
    rule_id TEXT NOT NULL,
    severity INTEGER NOT NULL,
    ts TEXT NOT NULL,
    zone TEXT,
    message TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    frame_id INTEGER NOT NULL REFERENCES frames (id),
    entity_id INTEGER REFERENCES entities (id),
    dedupe_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
);
CREATE INDEX IF NOT EXISTS alerts_dedupe ON alerts (dedupe_key, ts);

CREATE TABLE IF NOT EXISTS recommendations (
    alert_id INTEGER PRIMARY KEY REFERENCES alerts (id),
    assessment TEXT NOT NULL,
    actions TEXT NOT NULL,
    source TEXT NOT NULL,
    adjustments TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS summaries (
    scope TEXT PRIMARY KEY,
    facts_hash TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL
);
"""


def stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path | str = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Agent tools run on worker threads; they take turns through a lock (agent/tools.py).
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(SCHEMA)
        # Image vectors kept in memory by index/visual.py: model name -> (frame ids, matrix).
        self.visual_cache: dict[str, tuple] = {}

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit on success, roll back on any error."""
        with self.connection:
            yield

    def query(self, sql: str, parameters: tuple | list = ()) -> list[sqlite3.Row]:
        return self.connection.execute(sql, parameters).fetchall()

    def _insert(self, table: str, values: dict[str, object]) -> int:
        columns = ", ".join(values)
        marks = ", ".join("?" * len(values))
        cursor = self.connection.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(values.values())
        )
        return cursor.lastrowid

    def clear(self) -> None:
        """Delete all indexed data."""
        self.visual_cache.clear()
        with self.transaction():
            for table in (
                "summaries", "recommendations", "alerts", "events", "visits", "entities",
                "frame_embeddings", "frames",
            ):
                self.connection.execute(f"DELETE FROM {table}")
            self.connection.execute("INSERT INTO frames_fts (frames_fts) VALUES ('rebuild')")

    # Frames

    def latest_timestamp(self) -> datetime | None:
        value = self.query("SELECT max(ts) FROM frames")[0][0]
        return datetime.fromisoformat(value) if value else None

    def add_frame(self, frame: Frame, telemetry: Telemetry | None, late: bool) -> int | None:
        """Returns the new row id, or None if this frame is already indexed."""
        existing = self.query(
            "SELECT 1 FROM frames WHERE source = ? AND frame_no = ?",
            (frame.source, frame.number),
        )
        if existing:
            return None
        values: dict[str, object] = {
            "source": frame.source,
            "frame_no": frame.number,
            "ts": stamp(frame.timestamp),
            "description": frame.description,
            "image_path": frame.image_path,
            "late": int(late),
        }
        if telemetry:
            values |= {
                "zone": telemetry.zone,
                "latitude": telemetry.latitude,
                "longitude": telemetry.longitude,
                "altitude_m": telemetry.altitude_m,
                "battery_pct": telemetry.battery_pct,
                "drone_status": telemetry.status,
            }
        return self._insert("frames", values)

    def set_analysis_error(self, frame_id: int, error: str) -> None:
        self.connection.execute(
            "UPDATE frames SET analysis_error = ? WHERE id = ?", (error, frame_id)
        )

    def set_description(self, frame_id: int, description: str) -> None:
        """Video frames get their description after analysis; search stays in step."""
        self.connection.execute(
            "UPDATE frames SET description = ? WHERE id = ?", (description, frame_id)
        )

    def add_embedding(self, frame_id: int, model: str, vector: bytes) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO frame_embeddings VALUES (?, ?, ?)",
            (frame_id, model, vector),
        )

    # Entities and visits

    def entities_seen_around(
        self, object_type: str, moment: datetime, window: timedelta
    ) -> list[Entity]:
        rows = self.query(
            "SELECT * FROM entities WHERE object_type = ? AND last_seen >= ? "
            "AND first_seen <= ?",
            (object_type, stamp(moment - window), stamp(moment + window)),
        )
        return [Entity(**dict(row)) for row in rows]

    def get_entity(self, entity_id: int) -> Entity | None:
        rows = self.query("SELECT * FROM entities WHERE id = ?", (entity_id,))
        return Entity(**dict(rows[0])) if rows else None

    def list_entities(self) -> list[Entity]:
        return [Entity(**dict(r)) for r in self.query("SELECT * FROM entities ORDER BY id")]

    def save_entity(self, entity: Entity) -> int:
        """Insert a new entity or update an existing one."""
        values = entity.model_dump(exclude={"id"})
        values["first_seen"] = stamp(entity.first_seen)
        values["last_seen"] = stamp(entity.last_seen)
        values["on_property"] = int(entity.on_property)
        if entity.id is None:
            entity.id = self._insert("entities", values)
        else:
            assignments = ", ".join(f"{column} = ?" for column in values)
            self.connection.execute(
                f"UPDATE entities SET {assignments} WHERE id = ?",
                [*values.values(), entity.id],
            )
        return entity.id

    def start_visit(self, entity_id: int, moment: datetime, frame_id: int) -> None:
        self._insert(
            "visits",
            {"entity_id": entity_id, "started_at": stamp(moment), "frame_id": frame_id},
        )

    def end_open_visit(self, entity_id: int, moment: datetime) -> None:
        self.connection.execute(
            "UPDATE visits SET ended_at = ? WHERE entity_id = ? AND ended_at IS NULL",
            (stamp(moment), entity_id),
        )

    def count_visits(self, entity_id: int, day: date) -> int:
        """Visits that started on the given day."""
        return self.query(
            "SELECT count(*) FROM visits WHERE entity_id = ? AND substr(started_at, 1, 10) = ?",
            (entity_id, day.isoformat()),
        )[0][0]

    # Events and alerts

    def add_event(self, event: Event) -> int:
        values = event.model_dump(exclude={"id", "timestamp"})
        values["ts"] = stamp(event.timestamp)
        event.id = self._insert("events", values)
        return event.id

    def has_recent_alert(self, dedupe_key: str, moment: datetime, within: timedelta) -> bool:
        """True if an alert with this key lies less than ``within`` before or after."""
        return bool(
            self.query(
                "SELECT 1 FROM alerts WHERE dedupe_key = ? AND ts > ? AND ts < ?",
                (dedupe_key, stamp(moment - within), stamp(moment + within)),
            )
        )

    def add_alert(self, alert: Alert) -> int:
        values = alert.model_dump(exclude={"id", "timestamp"})
        values["severity"] = int(alert.severity)
        values["ts"] = stamp(alert.timestamp)
        alert.id = self._insert("alerts", values)
        return alert.id

    # Recommendations and summaries

    def save_recommendation(self, recommendation: Recommendation) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO recommendations VALUES (?, ?, ?, ?, ?)",
            (
                recommendation.alert_id,
                recommendation.assessment,
                json.dumps(recommendation.actions),
                recommendation.source,
                json.dumps(recommendation.adjustments),
            ),
        )

    def get_recommendation(self, alert_id: int) -> Recommendation | None:
        rows = self.query("SELECT * FROM recommendations WHERE alert_id = ?", (alert_id,))
        if not rows:
            return None
        values = dict(rows[0])
        values["actions"] = json.loads(values["actions"])
        values["adjustments"] = json.loads(values["adjustments"])
        return Recommendation(**values)

    def get_summary(self, scope: str, facts_hash: str, source: str) -> str | None:
        """A stored summary, only if it was written from these facts in this way."""
        rows = self.query(
            "SELECT text FROM summaries WHERE scope = ? AND facts_hash = ? AND source = ?",
            (scope, facts_hash, source),
        )
        return rows[0]["text"] if rows else None

    def save_summary(self, scope: str, facts_hash: str, text: str, source: str) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO summaries VALUES (?, ?, ?, ?)",
            (scope, facts_hash, text, source),
        )

    def list_alerts(self, minimum: Severity = Severity.INFO) -> list[Alert]:
        rows = self.query(
            "SELECT * FROM alerts WHERE severity >= ? ORDER BY ts, severity DESC, id",
            (int(minimum),),
        )
        alerts = []
        for row in rows:
            values = dict(row)
            values["timestamp"] = values.pop("ts")
            alerts.append(Alert(**values))
        return alerts
