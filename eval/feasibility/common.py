"""Shared helpers for the feasibility checks."""

import json
import subprocess
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


def gpu_memory_used_mib() -> int:
    """Total GPU memory in use, across all processes."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(output.strip().splitlines()[0])


def save_results(name: str, data: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
