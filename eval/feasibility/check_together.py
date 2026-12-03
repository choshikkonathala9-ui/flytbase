"""Check that the detector and vision model fit on the GPU together.

Feeds the detector one frame at a time, as the live pipeline will, and alternates
with vision model captions.

Usage: python check_together.py --weights <path>/yolo26s.pt image1.jpg image2.jpg
"""

import argparse
import time
from pathlib import Path

import ollama
import torch
from ultralytics import YOLO, settings

from common import gpu_memory_used_mib, save_results

settings.update({"sync": False})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--weights", default="yolo26s.pt")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    detector = YOLO(args.weights)

    def detect() -> float:
        """Mean milliseconds per image, one image per call."""
        started = time.perf_counter()
        for image in args.images:
            detector.predict(image, imgsz=args.imgsz, device=0, verbose=False)
        return (time.perf_counter() - started) / len(args.images) * 1000

    def caption(image: Path) -> tuple[float, float]:
        response = ollama.chat(
            model=args.model,
            messages=[
                {
                    "role": "user",
                    "content": "Describe this drone frame in two sentences.",
                    "images": [str(image)],
                }
            ],
            think=False,
            keep_alive="10m",
            options={"temperature": 0, "num_ctx": 8192, "num_predict": 120},
        )
        return (
            response.eval_count / (response.eval_duration / 1e9),
            response.total_duration / 1e9,
        )

    caption(args.images[0])  # load both models before measuring
    detect()
    rounds = []
    for index in range(3):
        milliseconds = detect()
        tokens_per_second, seconds = caption(args.images[index % len(args.images)])
        rounds.append(
            {
                "detector_ms_per_image": round(milliseconds, 1),
                "vlm_tokens_per_s": round(tokens_per_second, 1),
                "vlm_seconds": round(seconds, 2),
                "gpu_used_mib": gpu_memory_used_mib(),
            }
        )
        print(rounds[-1])

    loaded = ollama.ps().models[0]
    result = {
        "weights": Path(args.weights).name,
        "model": args.model,
        "imgsz": args.imgsz,
        "rounds": rounds,
        "vlm_size_mib": round(loaded.size / 2**20),
        "vlm_in_vram_mib": round(loaded.size_vram / 2**20),
        "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20),
    }
    print({key: value for key, value in result.items() if key != "rounds"})
    name = f"together_{args.model.replace(':', '_')}_{Path(args.weights).stem}_{args.imgsz}"
    print(f"saved {save_results(name, result)}")


if __name__ == "__main__":
    main()
