"""Short captions from the local vision model.

The detector's counts are passed in as a hint, and the model is told to describe what things
look like and are doing, not to count them (it miscounted in my first tests). With no hint it
works alone, which is the baseline in the experiments.
"""

import logging

from drone_agent.config import CaptionerConfig, LanguageModelConfig

logger = logging.getLogger(__name__)

PROMPT_WITH_HINT = (
    "This is one frame from a security drone watching a private property. "
    "An object detector found: {hint}. Treat that as correct and do not recount. "
    "In one or two plain sentences say what those people or vehicles look like "
    "(colour, kind) and what they are doing, and where they are in the scene. "
    "Mention only what is visible."
)
PROMPT_ALONE = (
    "This is one frame from a security drone watching a private property. "
    "In one or two plain sentences describe the people and vehicles you can see "
    "(colour, kind), what they are doing, and where they are. "
    "Mention only what is visible."
)


class CaptionError(RuntimeError):
    """The vision model could not describe the frame."""


class OllamaCaptioner:
    def __init__(self, model: LanguageModelConfig, settings: CaptionerConfig) -> None:
        import ollama

        self._client = ollama.Client(host=model.base_url, timeout=model.timeout_seconds)
        self._model = model.name
        self._settings = settings

    def caption(self, image, hint: str = "") -> str:
        """Describe one BGR image. ``hint`` is what the detector found, in words."""
        prompt = PROMPT_WITH_HINT.format(hint=hint) if hint else PROMPT_ALONE
        try:
            response = self._client.chat(
                model=self._model,
                messages=[{"role": "user", "content": prompt, "images": [self._encode(image)]}],
                think=False,
                options={
                    "temperature": 0,
                    "num_ctx": self._settings.context_tokens,
                    "num_predict": self._settings.max_output_tokens,
                    "presence_penalty": 0,
                },
                keep_alive="10m",
            )
        except Exception as error:  # server offline, timeout, model missing
            raise CaptionError(f"{type(error).__name__}: {error}") from error
        text = " ".join((response.message.content or "").split())
        if not text:
            raise CaptionError("the model returned an empty caption")
        return text

    def _encode(self, image) -> bytes:
        import cv2

        height, width = image.shape[:2]
        scale = self._settings.longest_side_px / max(height, width)
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise CaptionError("could not encode the frame")
        return buffer.tobytes()
