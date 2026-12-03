"""Collect everything the demo page shows from the real runs, into demo/data.json.

Needs the video index (data/video_demo.db, made by the `video` command), the saved
results in eval/results/, and Ollama running for the recommendations and summaries. The
page replays recorded runs; this script is where the recording comes from.

Usage: python demo/export_data.py
"""

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_agent.agent.advisor import Advisor  # noqa: E402
from drone_agent.agent.llm import build_chat_model  # noqa: E402
from drone_agent.agent.summaries import Summariser  # noqa: E402
from drone_agent.config import load_config  # noqa: E402
from drone_agent.index.database import Database  # noqa: E402
from drone_agent.ingest.text_log import load_scenario  # noqa: E402
from drone_agent.pipeline import Pipeline  # noqa: E402

RESULTS = ROOT / "eval" / "results"
CLIPS = {
    "meva-0805": ("Car park, morning", "MEVA"),
    "meva-0820": ("Car drop-off, morning", "MEVA"),
    "meva-1200": ("Car park, noon", "MEVA"),
    "meva-1730": ("Car park, evening", "MEVA"),
    "meva-1745": ("Distant road, evening", "MEVA"),
    "meva-door": ("Person at a door (images withheld)", "MEVA"),
    "villa-2250": ("Villa driveway, night (simulated)", "Pexels"),
    "villa-2305": ("Villa driveway, night (simulated)", "Pexels"),
    "villa-2320": ("Villa driveway, night (simulated)", "Pexels"),
    "villa-2335": ("Villa driveway, night (simulated)", "Pexels"),
    "villa-2350": ("Villa driveway, night (simulated)", "Pexels"),
}


def rows(db: Database, sql: str, params: tuple = ()) -> list[dict]:
    return [dict(row) for row in db.query(sql, params)]


def advise_all(db: Database, config, model) -> dict[int, dict]:
    advisor = Advisor(db, config, model)
    out = {}
    for alert in db.list_alerts():
        rec = db.get_recommendation(alert.id) or advisor.advise(alert)
        out[alert.id] = {
            "assessment": rec.assessment,
            "actions": [str(a) for a in rec.actions],
            "source": rec.source,
            "adjustments": rec.adjustments,
        }
    return out


def alert_rows(db: Database, advice: dict[int, dict]) -> list[dict]:
    result = []
    for alert in db.list_alerts():
        result.append(
            {
                "id": alert.id,
                "rule": alert.rule_id,
                "severity": alert.severity.name,
                "ts": alert.timestamp.isoformat(timespec="seconds")
                if hasattr(alert.timestamp, "isoformat") else str(alert.timestamp),
                "zone": alert.zone,
                "message": alert.message,
                "playbook": alert.recommendation,
                "frame_id": alert.frame_id,
                "advice": advice.get(alert.id),
            }
        )
    return result


def text_scenario(name: str, config, model) -> dict:
    with Database() as db:
        pipeline = Pipeline(db, config)
        for record in load_scenario(ROOT / "data" / "scenarios" / f"{name}.txt", config.site).records:
            if record.telemetry:
                pipeline.ingest_telemetry(record.telemetry)
            pipeline.process(record.frame)
        advice = advise_all(db, config, model)
        days = sorted({r["d"] for r in rows(db, "SELECT DISTINCT substr(ts,1,10) d FROM frames")})
        summaries = []
        summariser = Summariser(db, config, model)
        for day in days:
            s = summariser.day(date.fromisoformat(day))
            summaries.append(
                {"day": day, "headline": s.headline,
                 "sections": [{"title": x.title, "text": x.text} for x in s.sections]}
            )
        return {
            "name": name,
            "frames": rows(db, "SELECT id, frame_no, ts, description, zone, battery_pct, altitude_m FROM frames ORDER BY id"),
            "events": rows(db, "SELECT id, frame_id, ts, zone, object_type, colour, make_model, action, message, entity_id FROM events ORDER BY id"),
            "alerts": alert_rows(db, advice),
            "entities": rows(db, "SELECT * FROM entities ORDER BY id"),
            "summaries": summaries,
        }


def video(config, model) -> dict:
    with Database(ROOT / "data" / "video_demo.db") as db:
        advice = advise_all(db, config, model)
        frames = rows(
            db,
            "SELECT id, source, frame_no, ts, description, image_path, zone FROM frames ORDER BY id",
        )
        for f in frames:
            path = Path(f["image_path"]) if f["image_path"] else None
            if path and path.is_absolute():
                f["image_path"] = path.relative_to(ROOT).as_posix()
        summariser = Summariser(db, config, model)
        s = summariser.day(date(2026, 12, 1))
        return {
            "clips": [
                {"source": k, "title": v[0], "credit": v[1],
                 **rows(db, "SELECT min(ts) start, max(ts) end, count(*) frames, min(id) first_id, max(id) last_id, min(zone) zone FROM frames WHERE source = ?", (k,))[0]}
                for k, v in CLIPS.items()
            ],
            "frames": frames,
            "events": rows(db, "SELECT id, frame_id, ts, zone, object_type, colour, action, message, entity_id FROM events ORDER BY id"),
            "alerts": alert_rows(db, advice),
            "entities": rows(db, "SELECT id, object_type, colour, first_seen, last_seen, last_zone FROM entities ORDER BY id"),
            "summary": {"headline": s.headline, "sections": [{"title": x.title, "text": x.text} for x in s.sections]},
        }


def recorded_answers() -> list[dict]:
    sets = [
        ("Text scenario: daily patrol (set A)", "agent_questions_p4_daily_a.json"),
        ("Text scenario: daily patrol (set B)", "agent_questions_p4_daily_b.json"),
        ("Text scenario: emergency", "agent_questions_p4_emergency.json"),
        ("Real video", "agent_questions_video_baseline_tuned.json"),
    ]
    out = []
    for title, name in sets:
        data = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        out.append(
            {
                "set": title,
                "passed": data["passed"],
                "total": data["total"],
                "cases": [
                    {
                        "question": c["question"],
                        "answer": c["answer"],
                        "passed": c["passed"],
                        "seconds": c["seconds"],
                        "tools": [t["name"] for t in c["tool_calls"]],
                        "cited": c["cited"],
                    }
                    for c in data["cases"]
                ],
            }
        )
    return out


def experiments() -> dict:
    load = lambda n: json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8"))  # noqa: E731
    return {
        "scale": load("scale_test")["runs"],
        "scale_visual": load("scale_visual")["runs"],
        "gating": {"gated": load("gating_gated"), "every": load("gating_every")},
        "retrieval": load("retrieval_eval")["summary"],
        "memory_alerts": load("memory_alerts"),
        "reid": load("reid_similarity"),
        "reid_compare": load("reid_compare"),
        "perception": load("video_eval")["summary"],
    }


def main() -> None:
    config = load_config()
    model = build_chat_model(config.models.language_model)
    data = {
        "video": video(config, model),
        "scenarios": [text_scenario(n, config, model) for n in ("daily_patrol", "emergency")],
        "answers": recorded_answers(),
        "experiments": experiments(),
    }
    out = ROOT / "demo" / "data.json"
    out.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    print("wrote", out, round(out.stat().st_size / 1e3), "KB")


if __name__ == "__main__":
    main()
