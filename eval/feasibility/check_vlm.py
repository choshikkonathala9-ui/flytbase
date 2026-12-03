"""Caption images with a local vision model; measure latency and memory.

Usage: python check_vlm.py --model qwen3.5:4b image1.jpg image2.jpg
"""

import argparse
import json
import time
from pathlib import Path

import ollama
from pydantic import BaseModel, Field, ValidationError

from common import gpu_memory_used_mib, save_results


class ObjectGroup(BaseModel):
    type: str
    colour: str
    count: int
    action: str


class FrameDescription(BaseModel):
    caption: str
    # The cap matters: without it the model lists vehicles until it runs out of tokens.
    objects: list[ObjectGroup] = Field(max_length=8)


PROMPT = (
    "You are analysing one frame from a security drone. "
    "Write a one-sentence caption, then list the vehicles and people you can see. "
    "Group those with the same type, colour and action into one entry with a count. "
    "Use at most 8 entries. Report only what is visible. Reply as JSON."
)


def describe(model: str, image: Path, num_ctx: int) -> dict:
    started = time.perf_counter()
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT, "images": [str(image)]}],
        format=FrameDescription.model_json_schema(),
        think=False,
        options={
            "temperature": 0,
            "num_ctx": num_ctx,
            "num_predict": 600,
            "presence_penalty": 0,  # the model default of 1.5 penalises repeated JSON keys
        },
        keep_alive="10m",
    )
    seconds = time.perf_counter() - started
    raw = response.message.content
    try:
        parsed, error = FrameDescription.model_validate_json(raw).model_dump(), None
    except ValidationError as exc:
        parsed, error = None, str(exc)
    return {
        "image": image.name,
        "seconds": round(seconds, 2),
        "load_seconds": round((response.load_duration or 0) / 1e9, 2),
        "prompt_seconds": round((response.prompt_eval_duration or 0) / 1e9, 2),
        "output_seconds": round((response.eval_duration or 0) / 1e9, 2),
        "prompt_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
        "valid_json": error is None,
        "description": parsed,
        "raw_if_invalid": raw if error else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--tag", default="", help="suffix for the results file")
    args = parser.parse_args()

    before = gpu_memory_used_mib()
    frames = [describe(args.model, image, args.num_ctx) for image in args.images]
    loaded = [
        {
            "model": m.model,
            "size_mib": round(m.size / 2**20),
            "size_vram_mib": round(m.size_vram / 2**20),
        }
        for m in ollama.ps().models
    ]
    result = {
        "model": args.model,
        "num_ctx": args.num_ctx,
        "gpu_used_mib_before": before,
        "gpu_used_mib_after": gpu_memory_used_mib(),
        "loaded_models": loaded,
        "frames": frames,
    }
    path = save_results(f"vlm_{args.model.replace(':', '_')}{args.tag}", result)
    print(json.dumps(result, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
