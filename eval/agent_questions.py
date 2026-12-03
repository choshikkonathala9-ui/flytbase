"""Score the agent on fixed questions with known answers, using the local model.

Usage: python eval/agent_questions.py [--tag name]
       [--questions file.json] [--scenario name] [--no-memory]

A question passes when the answer contains every expected pattern, contains no
forbidden pattern, cites nothing the tools did not return, and cites no frame
outside the ones that can support a correct answer. Pattern matching is still a
coarse check, so every answer is saved for reading.
"""

import argparse
import json
import re
from pathlib import Path

from drone_agent.agent.analyst import SecurityAnalyst
from drone_agent.agent.llm import build_chat_model
from drone_agent.config import load_config
from drone_agent.index.database import Database
from drone_agent.ingest.text_log import load_scenario
from drone_agent.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]

# Each conversation is a list of turns:
# [question, required patterns, forbidden patterns, allowed frames (null: any)]
DEFAULT_QUESTIONS = ROOT / "eval" / "questions" / "daily_a.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--scenario", default="daily_patrol")
    parser.add_argument(
        "--no-memory", action="store_true", help="ablation: every sighting is a new object"
    )
    parser.add_argument(
        "--db", type=Path, help="ask about an existing index (for example one made from video)"
    )
    parser.add_argument("--visual", action="store_true", help="give the agent image search")
    args = parser.parse_args()
    conversations = json.loads(args.questions.read_text(encoding="utf-8"))
    config = load_config()
    model = build_chat_model(config.models.language_model)

    outcomes = []
    with Database(args.db or ":memory:") as db:
        if not args.db:
            pipeline = Pipeline(db, config, remember=not args.no_memory)
            scenario = ROOT / "data" / "scenarios" / f"{args.scenario}.txt"
            for record in load_scenario(scenario, config.site).records:
                if record.telemetry:
                    pipeline.ingest_telemetry(record.telemetry)
                pipeline.process(record.frame)

        embedder = None
        if args.visual:
            from drone_agent.perception.factory import build_embedder

            embedder = build_embedder(config)
        analyst = SecurityAnalyst(db, config, model, embedder)
        for conversation in conversations:
            analyst.reset()
            for question, required, forbidden, allowed in conversation:
                answer = analyst.ask(question)
                missing = [p for p in required if not re.search(p, answer.text, re.IGNORECASE)]
                present = [p for p in forbidden if re.search(p, answer.text, re.IGNORECASE)]
                irrelevant = (
                    [] if allowed is None else [f for f in answer.cited if f not in allowed]
                )
                passed = not (
                    answer.error or missing or present or answer.unverified or irrelevant
                )
                outcomes.append(
                    {
                        "question": question,
                        "passed": passed,
                        "seconds": round(answer.seconds, 1),
                        "tool_calls": answer.tool_calls,
                        "cited": answer.cited,
                        "unverified": answer.unverified,
                        "irrelevant_citations": irrelevant,
                        "missing": missing,
                        "forbidden_found": present,
                        "error": answer.error,
                        "answer": answer.text,
                    }
                )
                print(f"{'PASS' if passed else 'FAIL'} {answer.seconds:5.1f}s  {question}")
                print(f"      {answer.text}")
                calls = [(c["name"], c["args"]) for c in answer.tool_calls]
                print(
                    f"      tools={calls} unverified={answer.unverified} "
                    f"irrelevant={irrelevant} error={answer.error}"
                )

    seconds = sorted(o["seconds"] for o in outcomes)
    result = {
        "model": config.models.language_model.name,
        "scenario": args.scenario if not args.db else args.db.name,
        "entity_memory": not args.no_memory,
        "questions": args.questions.name,
        "passed": sum(o["passed"] for o in outcomes),
        "total": len(outcomes),
        "with_citations": sum(bool(o["cited"]) for o in outcomes),
        "with_unverified_citations": sum(bool(o["unverified"]) for o in outcomes),
        "median_seconds": seconds[len(seconds) // 2],
        "cases": outcomes,
    }
    path = ROOT / "eval" / "results" / f"agent_questions{args.tag}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "cases"})
    print(f"saved {path}")


if __name__ == "__main__":
    main()
