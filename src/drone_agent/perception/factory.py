"""Builds the video models from config/models.yaml.

Kept apart from the analyzer so tests can use fakes and the text pipeline never imports torch.
"""

from drone_agent.config import Config
from drone_agent.perception.captioner import OllamaCaptioner
from drone_agent.perception.clip import ClipEmbedder
from drone_agent.perception.detector import YoloTracker
from drone_agent.perception.gate import KeyframeGate
from drone_agent.perception.video_analyzer import VideoAnalyzer


def build_embedder(config: Config) -> ClipEmbedder:
    video = config.models.video
    return ClipEmbedder(video.model_path(video.embedder_dir), name=video.embedder_dir)


def build_video_analyzer(
    config: Config,
    captions: bool = True,
    embedder: ClipEmbedder | None = None,
    reid_threshold: float | None = None,
) -> VideoAnalyzer:
    """``reid_threshold`` (or the one in the configuration) turns on matching a new
    vehicle track to an earlier vehicle by the look of its crop; it needs ``embedder``."""
    video = config.models.video
    threshold = reid_threshold if reid_threshold is not None else video.reid_threshold
    if threshold is not None and embedder is None:
        embedder = build_embedder(config)
    tracker = YoloTracker(video.detector, video.model_path(video.detector.weights))
    captioner = (
        OllamaCaptioner(config.models.language_model, video.captioner) if captions else None
    )
    return VideoAnalyzer(
        tracker,
        KeyframeGate(video.gate),
        captioner,
        parked_seconds=video.parked_seconds,
        confirm_frames=video.confirm_frames,
        report_seconds=video.report_seconds,
        embedder=embedder,
        reid_threshold=threshold,
    )
