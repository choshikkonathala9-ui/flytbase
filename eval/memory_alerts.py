"""Entity memory on and off: what the rules raise on the text scenarios either way.

No model is used. Without memory every sighting is a new object, so the rules that
depend on history (loitering by time spent, repeat visits) cannot fire.

Usage: python eval/memory_alerts.py
"""

import json
from collections import Counter
from pathlib import Path

from common_video import save
from drone_agent.config import load_config
from drone_agent.index.database import Database
from drone_agent.ingest.text_log import load_scenario
from drone_agent.pipeline import Pipeline

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"


def run(name: str, remember: bool) -> dict:
    config = load_config()
    with Database() as db:
        pipeline = Pipeline(db, config, remember=remember)
        for record in load_scenario(SCENARIOS / f"{name}.txt", config.site).records:
            if record.telemetry:
                pipeline.ingest_telemetry(record.telemetry)
            pipeline.process(record.frame)
        alerts = Counter(alert.rule_id for alert in db.list_alerts())
        visits = db.query("SELECT count(*) FROM visits")[0][0]
        return {
            "alerts": dict(sorted(alerts.items())),
            "total_alerts": sum(alerts.values()),
            "entities": len(db.list_entities()),
            "visits": visits,
        }


def main() -> None:
    results = {}
    for name in ("daily_patrol", "emergency"):
        results[name] = {
            "with_memory": run(name, True),
            "without_memory": run(name, False),
        }
    path = save("memory_alerts", results)
    print(json.dumps(results, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
