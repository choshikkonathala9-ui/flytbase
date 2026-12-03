"""Compare indexes made from the same clips with different settings.

For each index: events, alerts by rule, and how many distinct objects were logged per
clip. The villa clips show one pickup, so ideally it is one object across all five
clips; in the car-park clips distinct cars must stay distinct, so a large drop in their
object count would mean cars were wrongly merged.

Usage: python eval/compare_indexes.py name=path [name=path ...] --output reid_compare
"""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from common_video import save


def describe(path: Path) -> dict:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    per_clip = {
        source: {"events": events, "objects": objects}
        for source, events, objects in con.execute(
            "SELECT f.source, count(*), count(DISTINCT e.entity_id) FROM events e "
            "JOIN frames f ON f.id = e.frame_id GROUP BY f.source ORDER BY min(f.id)"
        )
    }
    alerts = Counter(rule for (rule,) in con.execute("SELECT rule_id FROM alerts"))
    villa_objects = con.execute(
        "SELECT count(DISTINCT e.entity_id) FROM events e JOIN frames f ON f.id = e.frame_id "
        "WHERE f.source LIKE 'villa-%'"
    ).fetchone()[0]
    carpark_objects = con.execute(
        "SELECT count(DISTINCT e.entity_id) FROM events e JOIN frames f ON f.id = e.frame_id "
        "WHERE f.source LIKE 'meva-%' AND e.object_type != 'person'"
    ).fetchone()[0]
    return {
        "events": sum(c["events"] for c in per_clip.values()),
        "alerts": dict(sorted(alerts.items())),
        "villa_objects_logged": villa_objects,
        "carpark_vehicle_objects_logged": carpark_objects,
        "objects_per_clip": {k: v["objects"] for k, v in per_clip.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("indexes", nargs="+", help="name=path")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {}
    for item in args.indexes:
        name, _, path = item.partition("=")
        result[name] = describe(Path(path))
    save(args.output, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
