"""Check that the local model calls tools correctly through a LangChain agent.

Usage: python check_agent.py --model qwen3.5:4b
"""

import argparse
import json
import time

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from common import save_results

EVENTS = [
    {"frame": 1, "time": "08:15", "zone": "main_gate", "object": "truck", "colour": "blue"},
    {"frame": 7, "time": "12:00", "zone": "garage", "object": "truck", "colour": "blue"},
    {"frame": 9, "time": "13:30", "zone": "driveway", "object": "car", "colour": "red"},
    {"frame": 15, "time": "00:01", "zone": "main_gate", "object": "person", "colour": "dark"},
]

calls: list[dict] = []


@tool
def search_events(object_type: str = "", zone: str = "") -> str:
    """Search logged security events. Filter by object_type (truck, car, person)
    and/or zone (main_gate, garage, driveway). Leave a filter empty to skip it."""
    calls.append({"object_type": object_type, "zone": zone})
    matches = [
        e
        for e in EVENTS
        if (not object_type or e["object"] == object_type.lower())
        and (not zone or e["zone"] == zone.lower())
    ]
    return json.dumps(matches)


# question -> (words the answer must contain, expected filter)
CASES = [
    ("Show all truck events.", ["08:15", "12:00"], ("object_type", "truck")),
    ("What happened at the main gate?", ["08:15", "00:01"], ("zone", "main_gate")),
    ("Was any person seen, and at what time?", ["00:01"], ("object_type", "person")),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()

    llm = ChatOllama(model=args.model, temperature=0, num_ctx=8192, reasoning=False)
    agent = create_agent(
        llm,
        tools=[search_events],
        system_prompt=(
            "You are a security analyst. Always use the tools to find facts. "
            "Answer briefly and cite frame numbers and times."
        ),
    )

    outcomes = []
    for question, required, (key, value) in CASES:
        calls.clear()
        started = time.perf_counter()
        state = agent.invoke({"messages": [{"role": "user", "content": question}]})
        seconds = time.perf_counter() - started
        answer = state["messages"][-1].content
        outcomes.append(
            {
                "question": question,
                "seconds": round(seconds, 2),
                "tool_calls": list(calls),
                "correct_filter": any(c[key].lower() == value for c in calls),
                "answer_has_facts": all(item in answer for item in required),
                "answer": answer,
            }
        )

    result = {"model": args.model, "cases": outcomes}
    path = save_results(f"agent_{args.model.replace(':', '_')}", result)
    print(json.dumps(result, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
