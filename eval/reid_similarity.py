"""Can CLIP image vectors of vehicle crops tell "the same vehicle" from "another one"?

Ground truth that does not need a person's judgement beyond the labels:

* same vehicle: crops of the grey pickup in the 25 sparse villa frames (all one pickup);
  pairs from different clips are the case that matters, because the tracker cannot help
* different vehicles: two boxes in one frame (they cannot be the same object), and a villa
  pickup against a car-park vehicle (different place)

Reports how far apart the two groups are and what each similarity threshold would do.
Usage: python eval/reid_similarity.py
"""

import itertools
import json

import cv2
import numpy as np

from common_video import image_path, key, load_labels, save
from drone_agent.config import load_config
from drone_agent.perception.detector import YoloTracker
from drone_agent.perception.factory import build_embedder
from drone_agent.vocabulary import VEHICLE_TYPES

MOTOR = set(VEHICLE_TYPES) - {"bicycle"}
PAD = 0.10


def crop(image, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(int(x1 - PAD * w), 0), min(int(x2 + PAD * w), image.shape[1])
    y1, y2 = max(int(y1 - PAD * h), 0), min(int(y2 + PAD * h), image.shape[0])
    return image[y1:y2, x1:x2]


def auc(positive: list[float], negative: list[float]) -> float:
    """Chance that a random same-vehicle pair is more similar than a random different pair."""
    p, n = np.array(positive), np.array(negative)
    return float(((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()))


def summary(values: list[float]) -> dict:
    a = np.array(values)
    return {
        "pairs": len(a),
        "min": round(float(a.min()), 3),
        "p10": round(float(np.percentile(a, 10)), 3),
        "median": round(float(np.median(a)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "max": round(float(a.max()), 3),
    }


def main() -> None:
    config = load_config()
    video = config.models.video
    tracker = YoloTracker(video.detector, video.model_path(video.detector.weights))
    embedder = build_embedder(config)

    pickups = []  # (frame key, clip, vector)
    others = []  # (frame key, vector) for car-park vehicles
    same_frame_pairs = []
    for label in load_labels():
        image = cv2.imread(str(image_path(config, label)))
        tracker.reset()
        boxes = [o for o in tracker.track(image) if o.object_type in MOTOR]
        if not boxes or label["count_quality"] == "uncertain":
            continue
        if label["source"].startswith("villa"):
            largest = max(boxes, key=lambda o: (o.box[2] - o.box[0]) * (o.box[3] - o.box[1]))
            pickups.append(
                (key(label), label["source"], embedder.embed_array(crop(image, largest.box)))
            )
            continue
        vectors = [embedder.embed_array(crop(image, o.box)) for o in boxes]
        others += [(key(label), v) for v in vectors]
        # Distinct objects in one frame. Dense lots dominate, so cap the pairs per frame.
        pairs = list(itertools.combinations(range(len(vectors)), 2))[:60]
        same_frame_pairs += [float(vectors[i] @ vectors[j]) for i, j in pairs]

    same_clip, other_clip = [], []
    for (_, clip_a, a), (_, clip_b, b) in itertools.combinations(pickups, 2):
        (same_clip if clip_a == clip_b else other_clip).append(float(a @ b))
    cross_place = [float(a @ v) for _, _, a in pickups for _, v in others]

    different = same_frame_pairs + cross_place
    report = {
        "pickup_crops": len(pickups),
        "carpark_vehicle_crops": len(others),
        "same_vehicle_same_clip": summary(same_clip),
        "same_vehicle_other_clip": summary(other_clip),
        "different_vehicles_same_frame": summary(same_frame_pairs),
        "different_vehicles_villa_vs_carpark": summary(cross_place),
        "auc_other_clip_vs_all_different": round(auc(other_clip, different), 3),
        "thresholds": [],
    }
    for threshold in (0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96):
        report["thresholds"].append(
            {
                "threshold": threshold,
                "same_vehicle_other_clip_joined": round(
                    float(np.mean(np.array(other_clip) >= threshold)), 3
                ),
                "same_vehicle_same_clip_joined": round(
                    float(np.mean(np.array(same_clip) >= threshold)), 3
                ),
                "different_vehicles_wrongly_joined": round(
                    float(np.mean(np.array(different) >= threshold)), 4
                ),
            }
        )
    path = save("reid_similarity", report)
    print(json.dumps(report, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
