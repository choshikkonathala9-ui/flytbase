"""Finding frames from a text query: CLIP, captions from the vision model, captions from BLIP.

The pool is the 59 labelled frames, because only those have known right answers. Each
query is scored against the frames whose tags make them relevant (``QUERIES``). Methods:

* clip          cosine similarity between the query and each frame's CLIP image vector
* vlm_captions  words of the query matched against the vision model's captions of every
                labelled frame (BM25)
* gated_text    the same words against what the index holds after a normal gated run:
                a caption on keyframes (borrowed within 20 s), detector counts elsewhere
* blip_captions the same against BLIP's captions
* clip+vlm      the two rankings fused by reciprocal rank

The pool is small, so these scores say which method is better here, not how any of them
would score on a day of footage. Run video_eval.py and blip_captions.py first.
"""

import json
import re
import sqlite3
import statistics

import numpy as np

from common_video import RESULTS, ROOT, image_path, key, load_labels, save
from drone_agent.config import load_config
from drone_agent.perception.factory import build_embedder

STOP = {"a", "an", "the", "of", "in", "on", "at", "with", "by", "to", "and", "is", "full", "its"}

# query, tags that make a labelled frame a right answer
QUERIES = [
    ("a person walking", {"person"}),
    ("a person in a red jacket", {"red_jacket_person"}),
    ("a person stepping out of a car", {"person_by_car"}),
    ("a person at a door", {"person_at_door"}),
    ("a man wearing a black hoodie", {"person_at_door"}),
    ("a red pickup truck", {"red_pickup"}),
    ("a grey sedan", {"grey_sedan"}),
    ("a grey off-road truck with an orange roof rack", {"grey_truck_orange_rack"}),
    ("a house with blue doors", {"villa_house"}),
    ("a parking lot full of cars", {"lot_day", "lot_evening"}),
    ("an empty road with grass", {"far_road"}),
    ("a red car stopping in a parking lot", {"red_car_stopping"}),
    ("a car with its door open", {"car_door_open"}),
    ("a view of a roof from above", {"aerial_roof"}),
]


def bm25_ranking(captions: dict[str, str], query: str) -> list[str]:
    """Keys ordered by SQLite FTS5 BM25 for the query's words joined with OR."""
    words = [w for w in re.findall(r"[a-z]+", query.lower()) if w not in STOP]
    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE t USING fts5(key UNINDEXED, text)")
    con.executemany("INSERT INTO t VALUES (?, ?)", captions.items())
    rows = con.execute(
        "SELECT key FROM t WHERE t MATCH ? ORDER BY rank", (" OR ".join(f'"{w}"' for w in words),)
    ).fetchall()
    ranked = [row[0] for row in rows]
    return ranked + [k for k in captions if k not in ranked]  # no-match frames last


def fuse(*rankings: list[str]) -> list[str]:
    score: dict[str, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0) + 1 / (60 + position)
    return sorted(score, key=score.get, reverse=True)


def average_precision(ranking: list[str], relevant: set[str]) -> float:
    hits, total = 0, 0.0
    for position, item in enumerate(ranking, start=1):
        if item in relevant:
            hits += 1
            total += hits / position
    return total / len(relevant)


def scores(ranking: list[str], relevant: set[str]) -> dict:
    top = ranking[:5]
    return {
        "hit_at_1": float(ranking[0] in relevant),
        # Divided by the most right answers that fit in five, so 1.0 is attainable.
        "precision_at_5": sum(k in relevant for k in top) / min(5, len(relevant)),
        "average_precision": average_precision(ranking, relevant),
    }


def main() -> None:
    config = load_config()
    labels = {key(label): label for label in load_labels()}
    video = json.loads((RESULTS / "video_eval.json").read_text(encoding="utf-8"))["rows"]
    vlm = {row["key"]: row["caption_with_detector_counts"] for row in video}
    blip = json.loads((RESULTS / "blip_captions.json").read_text(encoding="utf-8"))["captions"]

    gated = {}
    with sqlite3.connect(ROOT / "data" / "video_demo.db") as con:
        for label in labels.values():
            row = con.execute(
                "SELECT description FROM frames WHERE source = ? AND frame_no = ?",
                (label["source"], label["frame_no"]),
            ).fetchone()
            gated[key(label)] = row[0]

    # The roof views are tagged here so the tags in the label file stay as first written.
    for name in ("villa-2335:30", "villa-2335:39", "villa-2335:49"):
        labels[name]["tags"].append("aerial_roof")

    embedder = build_embedder(config)
    vectors = {
        name: embedder.embed_file(str(image_path(config, label))) for name, label in labels.items()
    }
    names = list(labels)
    matrix = np.vstack([vectors[n] for n in names])

    results = {m: [] for m in ("clip", "vlm_captions", "gated_text", "blip_captions", "clip+vlm")}
    per_query = []
    for query, tags in QUERIES:
        relevant = {n for n, label in labels.items() if tags & set(label["tags"])}
        if query == "a person walking":
            relevant = {n for n, label in labels.items() if label["persons"]}
        clip_scores = matrix @ embedder.embed_text(query)
        rankings = {
            "clip": [names[i] for i in np.argsort(-clip_scores)],
            "vlm_captions": bm25_ranking(vlm, query),
            "gated_text": bm25_ranking(gated, query),
            "blip_captions": bm25_ranking(blip, query),
        }
        rankings["clip+vlm"] = fuse(rankings["clip"], rankings["vlm_captions"])
        row = {"query": query, "relevant_frames": len(relevant)}
        for method, ranking in rankings.items():
            s = scores(ranking, relevant)
            results[method].append(s)
            row[method] = {k: round(v, 3) for k, v in s.items()}
        per_query.append(row)

    summary = {
        method: {
            metric: round(statistics.mean(s[metric] for s in rows), 3)
            for metric in ("hit_at_1", "precision_at_5", "average_precision")
        }
        for method, rows in results.items()
    }
    share_captioned = sum("Detector:" in text for text in gated.values()) / len(gated)
    summary["share_of_labelled_frames_with_a_caption_when_gated"] = round(share_captioned, 3)
    path = save("retrieval_eval", {"pool_frames": len(names), "summary": summary,
                                   "queries": per_query})
    print(json.dumps(summary, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
