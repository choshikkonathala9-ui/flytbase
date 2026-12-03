"""Perception on the labelled frames: detector, vision model alone, both, and colour.

For each of the 59 labelled frames (eval/labels/frames.json) this runs

* the detector (YOLO26s at 1280) for counts of people and vehicles,
* the vision model alone, asked for a structured list of what it sees,
* the vision model captioning with the detector's counts given as fact, and without,
* three ways to name a vehicle's colour: pixels, CLIP zero-shot on the crop, and the caption.

Counts are scored only where the label says the count is exact. Captions are scored by
simple word matching (see ``common_video``), which is crude: it checks whether a person
or a labelled colour is mentioned, not whether the rest of the sentence is true.

Usage: python eval/video_eval.py [--limit N]
"""

import argparse
import json
import statistics
import time
from collections import defaultdict

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from common_video import (
    accepted_colours, image_path, key, load_labels, mentions_colour, mentions_person, save,
)
from drone_agent.config import load_config
from drone_agent.perception.captioner import OllamaCaptioner
from drone_agent.perception.colour import NAMES, vehicle_colour
from drone_agent.perception.detector import YoloTracker
from drone_agent.perception.factory import build_embedder
from drone_agent.perception.video_analyzer import summarise
from drone_agent.index.search import OBJECT_LOOKUP
from drone_agent.vocabulary import VEHICLE_TYPES

MOTOR_VEHICLES = set(VEHICLE_TYPES) - {"bicycle"}


class ObjectGroup(BaseModel):
    type: str
    colour: str
    count: int
    action: str


class FrameDescription(BaseModel):
    caption: str
    objects: list[ObjectGroup] = Field(max_length=8)


STRUCTURED_PROMPT = (
    "You are analysing one frame from a security drone. "
    "Write a one-sentence caption, then list the vehicles and people you can see. "
    "Group those with the same type, colour and action into one entry with a count. "
    "Use at most 8 entries. Report only what is visible. Reply as JSON."
)


def vlm_only_counts(captioner: OllamaCaptioner, image) -> dict:
    """The vision model's own counts from a structured answer."""
    started = time.perf_counter()
    response = captioner._client.chat(
        model=captioner._model,
        messages=[
            {"role": "user", "content": STRUCTURED_PROMPT, "images": [captioner._encode(image)]}
        ],
        format=FrameDescription.model_json_schema(),
        think=False,
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 600, "presence_penalty": 0},
        keep_alive="10m",
    )
    seconds = time.perf_counter() - started
    try:
        parsed = FrameDescription.model_validate_json(response.message.content)
    except ValidationError:
        return {"valid": False, "seconds": seconds, "persons": None, "vehicles": None}
    persons = vehicles = 0
    for group in parsed.objects:
        kind = OBJECT_LOOKUP.get(group.type.lower().strip())
        if kind == "person":
            persons += max(group.count, 0)
        elif kind in MOTOR_VEHICLES:
            vehicles += max(group.count, 0)
    return {"valid": True, "seconds": seconds, "persons": persons, "vehicles": vehicles}


def score_counts(rows: list[dict], field: str, label_field: str, exact_only: bool) -> dict:
    """Exact match and mean absolute error on frames where the label is exact.

    A person count is exact whenever it is known; a vehicle count only on sparse frames.
    """
    pairs = [
        (row[field], row[label_field])
        for row in rows
        if row[field] is not None and row[label_field] is not None
        and (row["exact"] or not exact_only)
    ]
    if not pairs:
        return {"frames": 0}
    errors = [abs(p - t) for p, t in pairs]
    present = [(p > 0, t > 0) for p, t in pairs if t is not None]
    return {
        "frames": len(pairs),
        "exact_match": round(sum(e == 0 for e in errors) / len(errors), 3),
        "mean_abs_error": round(statistics.mean(errors), 2),
        "presence_recall": round(
            sum(p for p, t in present if t) / max(sum(t for _, t in present), 1), 3
        ) if any(t for _, t in present) else None,
        "false_presence": round(
            sum(p for p, t in present if not t) / max(sum(not t for _, t in present), 1), 3
        ) if any(not t for _, t in present) else None,
    }


def caption_scores(rows: list[dict], field: str) -> dict:
    with_person = [r for r in rows if r["persons"] and r[field]]
    no_person = [r for r in rows if r["persons"] == 0 and r[field]]
    colour_items = [
        (mentions_colour(r[field], colour))
        for r in rows
        if r[field] and r["count_quality"] == "sparse"
        for colour in r["vehicle_colours"]
    ]
    return {
        "person_mentioned_when_present": round(
            sum(mentions_person(r[field]) for r in with_person) / len(with_person), 3
        ) if with_person else None,
        "person_mentioned_when_absent": round(
            sum(mentions_person(r[field]) for r in no_person) / len(no_person), 3
        ) if no_person else None,
        "labelled_colour_mentioned": round(sum(colour_items) / len(colour_items), 3)
        if colour_items else None,
        "colour_items": len(colour_items),
    }


def rescore() -> None:
    """Recompute the caption scores from the saved captions, without running any model."""
    from common_video import RESULTS

    saved = json.loads((RESULTS / "video_eval.json").read_text(encoding="utf-8"))
    summary = saved["summary"]
    summary["captions"] = {
        "with_detector_counts": caption_scores(saved["rows"], "caption_with_detector_counts"),
        "vlm_alone": caption_scores(saved["rows"], "caption_vlm_alone"),
    }
    summary["colour"]["caption_with_detector_counts"] = {
        "labelled_vehicle_found": summary["captions"]["with_detector_counts"][
            "labelled_colour_mentioned"
        ]
    }
    save("video_eval", saved)
    print(json.dumps(summary["captions"], indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rescore", action="store_true", help="re-score saved captions only")
    args = parser.parse_args()
    if args.rescore:
        rescore()
        return

    config = load_config()
    video = config.models.video
    labels = load_labels()[: args.limit or None]
    tracker = YoloTracker(video.detector, video.model_path(video.detector.weights))
    captioner = OllamaCaptioner(config.models.language_model, video.captioner)
    embedder = build_embedder(config)
    colour_prompts = embedder._model.encode([f"a photo of a {name} car" for name in NAMES])
    colour_prompts = colour_prompts / np.linalg.norm(colour_prompts, axis=1, keepdims=True)

    rows = []
    detector_ms = []
    for number, label in enumerate(labels, start=1):
        image = cv2.imread(str(image_path(config, label)))
        tracker.reset()
        started = time.perf_counter()
        objects = tracker.track(image)
        detector_ms.append((time.perf_counter() - started) * 1000)
        persons = sum(o.object_type == "person" for o in objects)
        vehicles = sum(o.object_type in MOTOR_VEHICLES for o in objects)

        hint = summarise(objects)
        started = time.perf_counter()
        caption_hint = captioner.caption(image, hint)
        seconds_hint = time.perf_counter() - started
        caption_alone = captioner.caption(image, "")
        alone = vlm_only_counts(captioner, image)

        pixel, clip_colours = [], []
        for item in objects:
            if item.object_type not in MOTOR_VEHICLES:
                continue
            pixel.append(vehicle_colour(image, item.box))
            x1, y1, x2, y2 = (int(v) for v in item.box)
            crop = image[max(y1, 0) : y2, max(x1, 0) : x2]
            if crop.size == 0:
                clip_colours.append(None)
                continue
            scores = colour_prompts @ embedder.embed_array(crop)
            clip_colours.append(NAMES[int(np.argmax(scores))])

        rows.append(
            {
                "key": key(label),
                "count_quality": label["count_quality"],
                "exact": label["count_quality"] == "sparse",
                "persons": label["persons"],
                "vehicles": label["vehicles"],
                "vehicle_colours": label["vehicle_colours"],
                "detector_persons": persons,
                "detector_vehicles": vehicles,
                "vlm_persons": alone["persons"],
                "vlm_vehicles": alone["vehicles"],
                "vlm_valid_json": alone["valid"],
                "vlm_seconds": round(alone["seconds"], 2),
                "caption_with_detector_counts": caption_hint,
                "caption_seconds": round(seconds_hint, 2),
                "caption_vlm_alone": caption_alone,
                "colours_pixels": pixel,
                "colours_clip": clip_colours,
            }
        )
        print(f"{number}/{len(labels)} {key(label)} detector {persons}p/{vehicles}v "
              f"vlm {alone['persons']}p/{alone['vehicles']}v", flush=True)

    # Counts, on frames where the label is exact (and, for people, known).
    summary = {
        "frames": len(rows),
        "exact_count_frames": sum(r["exact"] for r in rows),
        "detector_ms_per_frame": round(statistics.median(detector_ms), 1),
        "vlm_structured_seconds_median": round(statistics.median(r["vlm_seconds"] for r in rows), 2),
        "caption_seconds_median": round(statistics.median(r["caption_seconds"] for r in rows), 2),
        "vlm_valid_json": sum(r["vlm_valid_json"] for r in rows),
        "counts": {
            "detector_persons": score_counts(rows, "detector_persons", "persons", False),
            "vlm_alone_persons": score_counts(rows, "vlm_persons", "persons", False),
            "detector_vehicles": score_counts(rows, "detector_vehicles", "vehicles", True),
            "vlm_alone_vehicles": score_counts(rows, "vlm_vehicles", "vehicles", True),
        },
        "dense_scenes_vehicles_found": {
            "labelled_rough_median": statistics.median(
                r["vehicles"] for r in rows if not r["exact"]
            ),
            "detector_median": statistics.median(
                r["detector_vehicles"] for r in rows if not r["exact"]
            ),
            "vlm_alone_median": statistics.median(
                r["vlm_vehicles"] for r in rows if not r["exact"] and r["vlm_vehicles"] is not None
            ),
        },
        "captions": {
            "with_detector_counts": caption_scores(rows, "caption_with_detector_counts"),
            "vlm_alone": caption_scores(rows, "caption_vlm_alone"),
        },
    }

    # Colour: every vehicle box is scored against the colours labelled for its frame.
    method_scores = defaultdict(lambda: {"boxes": 0, "right": 0, "labelled": 0, "found": 0})
    for row in rows:
        if row["count_quality"] != "sparse" or not row["vehicle_colours"]:
            continue
        for method, predicted in (("pixels", row["colours_pixels"]), ("clip", row["colours_clip"])):
            score = method_scores[method]
            allowed = set().union(*(accepted_colours(c) for c in row["vehicle_colours"]))
            for name in predicted:
                score["boxes"] += 1
                score["right"] += name in allowed
            for entry in row["vehicle_colours"]:
                score["labelled"] += 1
                score["found"] += bool(set(predicted) & accepted_colours(entry))
    summary["colour"] = {
        method: {
            "boxes": s["boxes"],
            "box_correct": round(s["right"] / s["boxes"], 3) if s["boxes"] else None,
            "labelled_vehicle_found": round(s["found"] / s["labelled"], 3),
        }
        for method, s in method_scores.items()
    }
    summary["colour"]["caption_with_detector_counts"] = {
        "labelled_vehicle_found": summary["captions"]["with_detector_counts"][
            "labelled_colour_mentioned"
        ]
    }

    path = save("video_eval", {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
