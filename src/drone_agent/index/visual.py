"""Search frames by what they look like, using the stored image vectors.

The query is text. Each frame is ranked by the cosine similarity between the text vector and
its image vector, with one matrix product over all of them. Reading the vectors out of SQLite
was the slow part (about 250 ms at 10,000 frames), so they're kept in memory after the first
search and only newer ones are read afterwards.
"""

from dataclasses import dataclass
from datetime import date, datetime, time

import numpy as np

from drone_agent.index.database import Database
from drone_agent.index.search import time_conditions


@dataclass(frozen=True)
class VisualHit:
    frame_id: int
    timestamp: datetime
    zone: str | None
    description: str
    score: float
    image_path: str | None


def frames_embedded(db: Database, model: str) -> int:
    return db.query("SELECT count(*) FROM frame_embeddings WHERE model = ?", (model,))[0][0]


def _vectors(db: Database, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Frame ids and their vectors, read from the database only where not yet in memory.

    Embeddings arrive with rising frame ids, so the cache needs only the rows after the
    last one it has. ``Database.clear`` empties the cache.
    """
    cached = db.visual_cache.get(model)
    ids, matrix = cached if cached else (np.empty(0, np.int64), np.empty((0, 0), np.float32))
    last = int(ids[-1]) if len(ids) else 0
    rows = db.query(
        "SELECT frame_id, vector FROM frame_embeddings WHERE model = ? AND frame_id > ? "
        "ORDER BY frame_id",
        (model, last),
    )
    if rows:
        new_ids = np.array([row["frame_id"] for row in rows], dtype=np.int64)
        new_matrix = np.vstack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
        ids = np.concatenate([ids, new_ids])
        matrix = new_matrix if matrix.size == 0 else np.vstack([matrix, new_matrix])
        db.visual_cache[model] = (ids, matrix)
    return ids, matrix


def search_visual(
    db: Database,
    query: np.ndarray,
    model: str,
    limit: int = 5,
    on_date: date | None = None,
    start: time | None = None,
    end: time | None = None,
    min_gap_seconds: float = 5.0,
) -> list[VisualHit]:
    """The best matches, at least ``min_gap_seconds`` apart.

    Neighbouring frames of one scene look almost the same; without the gap the top
    results would all be the same moment.
    """
    ids, matrix = _vectors(db, model)
    if not len(ids):
        return []
    scores = matrix @ np.asarray(query, dtype=np.float32)

    clauses, values = time_conditions("ts", on_date, start, end)
    if clauses:
        allowed = np.array(
            [row[0] for row in db.query(f"SELECT id FROM frames WHERE {' AND '.join(clauses)}", values)],
            dtype=np.int64,
        )
        scores = np.where(np.isin(ids, allowed), scores, -np.inf)

    hits: list[VisualHit] = []
    for index in np.argsort(-scores):
        if scores[index] == -np.inf:
            break
        row = db.query(
            "SELECT ts, zone, description, image_path FROM frames WHERE id = ?", (int(ids[index]),)
        )[0]
        moment = datetime.fromisoformat(row["ts"])
        if any(abs((moment - hit.timestamp).total_seconds()) < min_gap_seconds for hit in hits):
            continue
        hits.append(
            VisualHit(
                int(ids[index]), moment, row["zone"], row["description"], float(scores[index]),
                row["image_path"],
            )
        )
        if len(hits) == limit:
            break
    return hits
