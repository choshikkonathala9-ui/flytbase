"""Measure detector speed and what it finds.

Usage: python check_detector.py --weights <path>/yolo26n.pt image1.jpg image2.jpg
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from ultralytics import YOLO, settings

from common import gpu_memory_used_mib, save_results

settings.update({"sync": False})  # no usage analytics from security footage runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    model.predict(args.images[0], device=device, imgsz=args.imgsz, verbose=False)  # warm up

    frames = []
    for image in args.images:
        started = time.perf_counter()
        result = model.predict(image, device=device, imgsz=args.imgsz, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - started) * 1000
        names = [result.names[int(c)] for c in result.boxes.cls]
        frames.append(
            {
                "image": image.name,
                "ms": round(elapsed_ms, 1),
                "counts": dict(Counter(names)),
            }
        )

    output = {
        "weights": Path(args.weights).name,
        "imgsz": args.imgsz,
        "device": torch.cuda.get_device_name(0) if device == 0 else "cpu",
        "torch": torch.__version__,
        "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device == 0 else 0,
        "gpu_used_mib": gpu_memory_used_mib(),
        "frames": frames,
    }
    name = f"detector_{Path(args.weights).stem}_{args.imgsz}{args.tag}"
    path = save_results(name, output)
    print(json.dumps(output, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
