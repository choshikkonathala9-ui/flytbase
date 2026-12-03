"""Run the demo clips with the keyframe gate, or with a caption on every frame.

The only difference between the two runs is which frames the vision model sees, so the
difference in time, calls and caption coverage is the gate's. Alerts and logged events
do not depend on the gate (they come from the detector), which the run also checks.

Usage: python eval/gating_run.py --mode gated|every --db <file>
"""

import argparse
import json
import time
from pathlib import Path

from common_video import save
from drone_agent.config import load_config
from drone_agent.index.database import Database
from drone_agent.ingest.video import load_manifest, sample_clip
from drone_agent.perception.captioner import OllamaCaptioner
from drone_agent.perception.detector import YoloTracker
from drone_agent.perception.gate import GateDecision, KeyframeGate
from drone_agent.perception.video_analyzer import VideoAnalyzer
from drone_agent.pipeline import Pipeline

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "scenarios" / "video_demo.yaml"


class EveryFrameGate:
    """Caption every frame that has something in view."""

    def reset(self) -> None:
        pass

    def decide(self, now, objects) -> GateDecision:
        return GateDecision(bool(objects), "every frame")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("gated", "every"), required=True)
    parser.add_argument("--db", type=Path, required=True)
    args = parser.parse_args()

    config = load_config()
    video = config.models.video
    gate = KeyframeGate(video.gate) if args.mode == "gated" else EveryFrameGate()
    analyzer = VideoAnalyzer(
        YoloTracker(video.detector, video.model_path(video.detector.weights)),
        gate,
        OllamaCaptioner(config.models.language_model, video.captioner),
        parked_seconds=video.parked_seconds,
        confirm_frames=video.confirm_frames,
        report_seconds=video.report_seconds,
    )
    if args.db.exists():
        args.db.unlink()
    totals = {"frames": 0, "events": 0, "alerts": 0}
    video_seconds = 0.0
    with Database(args.db) as db:
        pipeline = Pipeline(db, config, analyzer)
        started = time.perf_counter()
        for clip in load_manifest(MANIFEST):
            first = last = None
            for record in sample_clip(clip, config.site, video):
                pipeline.ingest_telemetry(record.telemetry)
                result = pipeline.process(record.frame)
                first = first or record.frame.timestamp
                last = record.frame.timestamp
                totals["frames"] += 1
                totals["events"] += len(result.events)
                totals["alerts"] += len(result.alerts)
            video_seconds += (last - first).total_seconds()
            print(clip.name, flush=True)
        wall = time.perf_counter() - started

    stats = analyzer.stats
    result = {
        "mode": args.mode,
        **totals,
        "video_seconds": round(video_seconds),
        "wall_seconds": round(wall, 1),
        "seconds_of_video_per_second_of_work": round(video_seconds / wall, 2),
        "captions": stats.captions,
        "caption_failures": stats.caption_failures,
        "caption_seconds": round(stats.caption_seconds, 1),
        "detector_seconds": round(stats.detector_seconds, 1),
        "share_of_frames_captioned": round(stats.captions / stats.frames, 3),
    }
    save(f"gating_{args.mode}", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
