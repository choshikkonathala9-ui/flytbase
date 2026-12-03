"""Pulls objects out of a text frame description with plain rules.

Deliberately deterministic: the same text always gives the same detections, so the alert tests
don't depend on a model. It knows the vocabulary in drone_agent.vocabulary, not free-form English.
"""

import re
from dataclasses import dataclass

from drone_agent.config import SiteConfig
from drone_agent.models import Detection, Frame
from drone_agent.vocabulary import (
    ACTIONS,
    COLOURS,
    MAKE_MODELS,
    NUMBER_WORDS,
    OBJECT_WORDS,
    word_pattern,
)

CLAUSE_BREAK = re.compile(r"[.;,]|\b(?:and|while|but)\b")
NEGATION = re.compile(r"\b(?:no|not|without)\b")
MAX_COUNT = 20

OBJECT_PATTERN, OBJECT_LOOKUP = word_pattern(OBJECT_WORDS)
ACTION_PATTERN, ACTION_LOOKUP = word_pattern(ACTIONS)
COLOUR_ALTERNATIVES = "|".join(COLOURS)
WORN_COLOUR = re.compile(rf"\b(?:in|wearing)\s+(?:a\s+|an\s+)?({COLOUR_ALTERNATIVES})\b")


@dataclass
class Mention:
    start: int
    end: int
    object_type: str
    make_model: str | None = None


class TextAnalyzer:
    def __init__(self, site: SiteConfig) -> None:
        self._zone_pattern, self._zone_lookup = word_pattern(
            {zone.id: tuple(alias.lower() for alias in zone.aliases) for zone in site.zones}
        )

    def analyze(self, frame: Frame) -> list[Detection]:
        text = frame.description.lower()
        all_zones = {self._zone_lookup[m] for m in self._zone_pattern.findall(text)}
        only_zone = next(iter(all_zones)) if len(all_zones) == 1 else None

        detections: list[Detection] = []
        latest: list[Detection] = []  # detections from the last clause that had objects
        for clause in CLAUSE_BREAK.split(text):
            mentions = find_mentions(clause)
            if not mentions:
                # "Blue truck at gate, parked": the action belongs to the previous object.
                if (found := ACTION_PATTERN.search(clause)) and latest:
                    for detection in latest:
                        detection.action = detection.action or ACTION_LOOKUP[found[0]]
                continue

            zone_match = self._zone_pattern.search(clause)
            zone = self._zone_lookup[zone_match[0]] if zone_match else only_zone
            latest = []
            previous_end = 0
            for index, mention in enumerate(mentions):
                before = clause[previous_end : mention.start]
                next_start = mentions[index + 1].start if index + 1 < len(mentions) else None
                after = clause[mention.end : next_start]
                previous_end = mention.end
                if NEGATION.search(clause[: mention.start]):
                    continue
                for _ in range(count_in(before)):
                    detection = Detection(
                        object_type=mention.object_type,
                        colour=colour_for(mention, before, after),
                        make_model=mention.make_model,
                        action=nearest_action(clause, mention),
                        zone=zone,
                    )
                    latest.append(detection)
            detections.extend(latest)
        return detections


def find_mentions(clause: str) -> list[Mention]:
    mentions = []
    for pattern, name, object_type in MAKE_MODELS:
        for match in re.finditer(rf"\b{pattern}\b", clause):
            mentions.append(Mention(match.start(), match.end(), object_type, name))

    for match in OBJECT_PATTERN.finditer(clause):
        object_type = OBJECT_LOOKUP[match[0]]
        # "Ford F150 pickup" is one object, not two.
        owner = next(
            (
                m
                for m in mentions
                if m.make_model
                and m.end <= match.start()
                and not clause[m.end : match.start()].strip()
            ),
            None,
        )
        if owner:
            owner.end = match.end()
        else:
            mentions.append(Mention(match.start(), match.end(), object_type))
    return sorted(mentions, key=lambda m: m.start)


def count_in(modifiers: str) -> int:
    for token in reversed(modifiers.split()):
        if token in NUMBER_WORDS:
            return NUMBER_WORDS[token]
        if token.isdigit():
            return max(1, min(int(token), MAX_COUNT))
    return 1


def colour_for(mention: Mention, before: str, after: str) -> str | None:
    for token in reversed(re.findall(r"[a-z]+", before)):
        if token in COLOURS:
            return COLOURS[token]
    if mention.object_type == "person" and (worn := WORN_COLOUR.search(after)):
        return COLOURS[worn[1]]
    return None


def nearest_action(clause: str, mention: Mention) -> str | None:
    def distance(match: re.Match[str]) -> int:
        if match.start() >= mention.end:
            return match.start() - mention.end
        return mention.start - match.end()

    matches = list(ACTION_PATTERN.finditer(clause))
    if not matches:
        return None
    return ACTION_LOOKUP[min(matches, key=distance)[0]]
