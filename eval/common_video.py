"""Shared helpers for the video experiments."""

import json
import re
from pathlib import Path

from drone_agent.config import Config

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "eval" / "labels" / "frames.json"
RESULTS = ROOT / "eval" / "results"

PERSON_WORDS = re.compile(
    r"\b(person|people|man|men|woman|women|pedestrian|driver|boy|girl|child|individual)\b", re.I
)
NEGATION = re.compile(r"\b(no|not|nobody|none|without|neither|nor|empty|unoccupied)\b|n.t\b", re.I)


def mentions_person(text: str) -> bool:
    """A person word in a sentence that does not deny it ("no people are visible")."""
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        if PERSON_WORDS.search(sentence) and not NEGATION.search(sentence):
            return True
    return False


# Words that count as naming a colour. A shadowed dark vehicle may be called either.
COLOUR_WORDS = {
    "grey": {"grey", "gray", "silver"},
    "black": {"black", "dark"},
    "red": {"red", "maroon", "crimson"},
    "white": {"white"},
    "blue": {"blue"},
    "green": {"green"},
    "yellow": {"yellow"},
    "orange": {"orange"},
    "brown": {"brown", "tan"},
    "silver": {"silver", "grey", "gray"},
}


def load_labels() -> list[dict]:
    return json.loads(LABELS.read_text(encoding="utf-8"))["frames"]


def key(label: dict) -> str:
    return f'{label["source"]}:{label["frame_no"]}'


def image_path(config: Config, label: dict) -> Path:
    return config.models.video.frames_path() / label["source"] / f'f{label["frame_no"]:05d}.jpg'


def accepted_colours(entry: str) -> set[str]:
    """"grey/black" is a dark vehicle in shadow: either name is right."""
    return {name for option in entry.split("/") for name in COLOUR_WORDS.get(option, {option})}


def mentions_colour(text: str, entry: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words & accepted_colours(entry))


def save(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
