"""CLIP image and text embeddings, run on the CPU.

The GPU is busy with the detector and the vision model. On the CPU, CLIP ViT-B/32 takes about
90 ms per image, which keeps up with the sampling rate. Scores are cosine similarities of
unit vectors.
"""

import os
from pathlib import Path

import numpy as np


class ClipEmbedder:
    def __init__(self, model_dir: Path, name: str = "clip-ViT-B-32") -> None:
        # The weights are local files; never go to the network for them.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()  # "Loading weights" bars clutter the CLI
        if not Path(model_dir).is_dir():
            raise FileNotFoundError(f"CLIP model folder not found: {model_dir}")
        self.name = name
        self._model = SentenceTransformer(str(model_dir), device="cpu")

    def embed_file(self, path: str) -> np.ndarray:
        from PIL import Image

        with Image.open(path) as image:
            return self._unit(self._model.encode(image.convert("RGB")))

    def embed_array(self, image_bgr: np.ndarray) -> np.ndarray:
        """Embed an OpenCV (BGR) image or crop held in memory."""
        from PIL import Image

        return self._unit(self._model.encode(Image.fromarray(image_bgr[:, :, ::-1].copy())))

    def embed_text(self, text: str) -> np.ndarray:
        return self._unit(self._model.encode(text))

    @staticmethod
    def _unit(vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector
