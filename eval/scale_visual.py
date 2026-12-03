"""Visual search time with the in-memory vector cache, at 1k, 10k and 100k frames.

``scale_test.py`` measured the search before the cache existed (it read every vector out
of SQLite on each query). This measures the first search (which fills the cache), later
searches, and a search limited to one day. Frames and vectors are synthetic and inserted
directly, so only the search is timed.

Usage: python eval/scale_visual.py --workdir <folder>
"""

import argparse
import json
import statistics
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from common_video import save
from drone_agent.index.database import Database, stamp
from drone_agent.index.visual import search_visual

DIMENSION = 512


def build(size: int, path: Path) -> Database:
    if path.exists():
        path.unlink()
    db = Database(path)
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((size, DIMENSION)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    start = datetime(2026, 11, 1)
    with db.transaction():
        db.connection.executemany(
            "INSERT INTO frames (id, source, frame_no, ts, description) VALUES (?, 's', ?, ?, 'x')",
            [(i + 1, i + 1, stamp(start + timedelta(seconds=5 * i))) for i in range(size)],
        )
        db.connection.executemany(
            "INSERT INTO frame_embeddings VALUES (?, 'random', ?)",
            [(i + 1, vectors[i].tobytes()) for i in range(size)],
        )
    return db


def milliseconds(function, repeats: int) -> dict:
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        samples.append((time.perf_counter() - started) * 1000)
    return {"median_ms": round(statistics.median(samples), 1), "worst_ms": round(max(samples), 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    query = np.random.default_rng(1).standard_normal(DIMENSION).astype(np.float32)
    query /= np.linalg.norm(query)
    runs = []
    for size in args.sizes:
        path = args.workdir / f"visual_{size}.db"
        db = build(size, path)
        first = milliseconds(lambda: search_visual(db, query, "random"), 1)
        warm = milliseconds(lambda: search_visual(db, query, "random"), 7)
        one_day = milliseconds(
            lambda: search_visual(db, query, "random", on_date=date(2026, 11, 1)), 5
        )
        runs.append(
            {
                "frames": size,
                "vector_megabytes_in_memory": round(size * DIMENSION * 4 / 1e6, 1),
                "first_search_fills_the_cache": first,
                "later_searches": warm,
                "later_search_limited_to_one_day": one_day,
            }
        )
        print(json.dumps(runs[-1]), flush=True)
        db.close()
        path.unlink()
    save("scale_visual", {"runs": runs})


if __name__ == "__main__":
    main()
