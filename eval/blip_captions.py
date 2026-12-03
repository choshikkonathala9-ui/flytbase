"""Caption the labelled frames with BLIP base, on the CPU, as the comparison captioner.

BLIP gets only the image: it cannot be told what the detector found. Usage:
python eval/blip_captions.py
"""

import statistics
import time

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from common_video import image_path, key, load_labels, save
from drone_agent.config import load_config

MODEL_DIR = "blip-base"


def main() -> None:
    config = load_config()
    directory = config.models.video.model_path(MODEL_DIR)
    started = time.perf_counter()
    processor = BlipProcessor.from_pretrained(directory, local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(directory, local_files_only=True)
    model.eval()
    load_seconds = time.perf_counter() - started

    rows = {}
    seconds = []
    for label in load_labels():
        image = Image.open(image_path(config, label)).convert("RGB")
        started = time.perf_counter()
        with torch.no_grad():
            inputs = processor(images=image, return_tensors="pt")
            output = model.generate(**inputs, max_new_tokens=40)
        text = processor.decode(output[0], skip_special_tokens=True).strip()
        seconds.append(time.perf_counter() - started)
        rows[key(label)] = text
        print(key(label), "->", text, flush=True)

    path = save(
        "blip_captions",
        {
            "model": "Salesforce/blip-image-captioning-base (CPU)",
            "load_seconds": round(load_seconds, 1),
            "median_seconds_per_image": round(statistics.median(seconds), 2),
            "captions": rows,
        },
    )
    print("saved", path)


if __name__ == "__main__":
    main()
