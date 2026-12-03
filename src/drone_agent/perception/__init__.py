"""Turning frames into detections.

Every analyzer implements analyze(frame) -> list[Detection], so text and video frames share
the rest of the pipeline. An analyzer can also set frame.description, and expose a warning
string if part of its work failed.
"""

from typing import TYPE_CHECKING, Protocol

from drone_agent.models import Detection, Frame

if TYPE_CHECKING:  # numpy is needed only by the video modules
    import numpy as np


class Analyzer(Protocol):
    def analyze(self, frame: Frame) -> list[Detection]: ...


class ImageEmbedder(Protocol):
    """Maps images and text into one space, so text can search images."""

    name: str

    def embed_file(self, path: str) -> "np.ndarray": ...

    def embed_text(self, text: str) -> "np.ndarray": ...
