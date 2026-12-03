"""Scale test: ingest rate, database size and query latency at 1k, 10k and 100k frames.

Frames are synthetic text frames (one object or two, every 5 seconds, over several
days, with telemetry), so the test measures the index and the rules, not the models.
Image vectors are random unit vectors of CLIP's size (512), so the visual search time
is the time of the search, not of CLIP.

Usage: python eval/scale_test.py --sizes 1000 10000 100000 --workdir <folder>
"""

import argparse
import json
import random
import statistics
import time
from datetime import date, datetime, time as clock, timedelta
from pathlib import Path

import numpy as np

from drone_agent.config import load_config
from drone_agent.context import facts
from drone_agent.index.database import Database
from drone_agent.index.search import EventQuery, search_events, search_frame_text
from drone_agent.index.visual import search_visual
from drone_agent.ingest.telemetry import simulate_telemetry
from drone_agent.models import Frame, Severity
from drone_agent.pipeline import Pipeline

SCENES = [
    "Blue truck at gate", "Person near garage", "White van on the driveway",
    "Silver car parked at the driveway", "Person walking in the backyard",
    "Red car entering the driveway", "Black truck at garage", "Two people at the main gate",
    "Green van leaving the driveway", "Person loitering at the perimeter fence",
    "Grey car on the driveway", "Nothing unusual",
]
ZONES = ["dock", "main_gate", "driveway", "garage", "backyard", "perimeter_fence"]
FRAME_SECONDS = 5
DIMENSION = 512


def timed(function, repeats: int = 5) -> dict:
    """Median and worst latency of ``function`` in milliseconds."""
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        samples.append((time.perf_counter() - started) * 1000)
    size = len(result) if hasattr(result, "__len__") else None
    return {
        "median_ms": round(statistics.median(samples), 2),
        "worst_ms": round(max(samples), 2),
        "result_size": size,
    }


def build(size: int, path: Path, seed: int) -> tuple[Database, dict]:
    config = load_config()
    random.seed(seed)
    if path.exists():
        path.unlink()
    db = Database(path)
    pipeline = Pipeline(db, config)
    start = datetime(2026, 11, 1, 0, 0, 0)
    counts = {"events": 0, "alerts": 0}
    started = time.perf_counter()
    for number in range(1, size + 1):
        moment = start + timedelta(seconds=FRAME_SECONDS * number)
        zone = random.choice(ZONES)
        pipeline.ingest_telemetry(simulate_telemetry(config.site, moment, zone))
        result = pipeline.process(
            Frame(source="synthetic", number=number, timestamp=moment,
                  description=random.choice(SCENES))
        )
        counts["events"] += len(result.events)
        counts["alerts"] += len(result.alerts)
    seconds = time.perf_counter() - started
    return db, {
        "frames": size,
        "ingest_seconds": round(seconds, 1),
        "frames_per_second": round(size / seconds, 1),
        "video_hours_covered": round(size * FRAME_SECONDS / 3600, 1),
        **counts,
    }


def add_vectors(db: Database, size: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((size, DIMENSION)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = [row[0] for row in db.query("SELECT id FROM frames ORDER BY id")]
    started = time.perf_counter()
    with db.transaction():
        db.connection.executemany(
            "INSERT OR REPLACE INTO frame_embeddings VALUES (?, ?, ?)",
            [(frame_id, "random", vectors[i].tobytes()) for i, frame_id in enumerate(ids)],
        )
    return time.perf_counter() - started


def measure_queries(db: Database, size: int) -> dict:
    config = load_config()
    day = date(2026, 11, 1)  # the first day, which every size covers
    rng = np.random.default_rng(1)
    query_vector = rng.standard_normal(DIMENSION).astype(np.float32)
    query_vector /= np.linalg.norm(query_vector)
    return {
        "events_by_object_and_zone": timed(
            lambda: search_events(db, EventQuery(object_types=("person",), zone="garage"))
        ),
        "events_by_day_and_hour": timed(
            lambda: search_events(
                db, EventQuery(on_date=day, start_time=clock(0, 0), end_time=clock(1, 0))
            )
        ),
        "events_by_caption_words": timed(
            lambda: search_events(db, EventQuery(text="white van"))
        ),
        "agent_search_events_tool": timed(
            lambda: facts.event_lines(db, EventQuery(object_types=("truck",), on_date=day))
        ),
        "agent_objects_overview_tool": timed(lambda: facts.overview_lines(db, day)),
        "agent_alerts_tool": timed(lambda: facts.alert_lines(db, Severity.INFO, day)),
        "agent_vehicle_visits_tool": timed(
            lambda: facts.visit_lines(db, config, day, None, None, ("truck",)), repeats=3
        ),
        "agent_drone_status_tool": timed(lambda: facts.drone_lines(db, day)),
        "caption_search": timed(lambda: search_frame_text(db, "white van")),
        "visual_search_each_time": timed(
            lambda: search_visual(db, query_vector, "random", limit=5), repeats=3
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("eval/results/scale_test.json"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    runs = []
    for size in args.sizes:
        path = args.workdir / f"scale_{size}.db"
        db, ingest = build(size, path, args.seed)
        vector_seconds = add_vectors(db, size, args.seed)
        queries = measure_queries(db, size)
        runs.append(
            {
                **ingest,
                "database_mb": round(path.stat().st_size / 1e6, 1),
                "bytes_per_frame": round(path.stat().st_size / size),
                "storing_vectors_seconds": round(vector_seconds, 1),
                "queries": queries,
            }
        )
        db.close()
        print(json.dumps(runs[-1], indent=1), flush=True)
        path.unlink()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
