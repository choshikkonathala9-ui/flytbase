"""Data passed between pipeline stages.

All timestamps are naive local time at the property.
"""

from datetime import datetime
from enum import IntEnum, StrEnum
from typing import Literal

from pydantic import BaseModel


class Severity(IntEnum):
    INFO = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class Action(StrEnum):
    """Everything a recommendation may propose. The drone cannot do anything else."""

    HOVER_AND_OBSERVE = "hover_and_observe"
    CAPTURE_CLOSER_VIEW = "capture_closer_view"
    SWITCH_ON_SPOTLIGHT = "switch_on_spotlight"
    PLAY_AUDIO_WARNING = "play_audio_warning"
    NOTIFY_OWNER = "notify_owner"
    CONTACT_EMERGENCY_SERVICES = "contact_emergency_services"
    CORRECT_FLIGHT_PATH = "correct_flight_path"
    RETURN_TO_DOCK = "return_to_dock"
    LOG_ONLY = "log_only"


class Recommendation(BaseModel):
    """What to do about one alert."""

    alert_id: int
    assessment: str
    actions: list[Action]
    source: Literal["agent", "playbook"]
    adjustments: list[str] = []  # changes the safety guard made to the agent's proposal


class Telemetry(BaseModel):
    timestamp: datetime
    zone: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    altitude_m: float | None = None
    battery_pct: float | None = None
    status: Literal["patrolling", "returning", "docked"] = "patrolling"


class Frame(BaseModel):
    source: str
    number: int
    timestamp: datetime
    description: str = ""
    image_path: str | None = None


class Detection(BaseModel):
    """One object seen in one frame, as reported by an analyzer."""

    object_type: str
    colour: str | None = None
    make_model: str | None = None
    action: str | None = None
    zone: str | None = None
    confidence: float = 1.0
    # Set by video analyzers: the same key in later frames means the same tracked object.
    track_key: str | None = None


class Entity(BaseModel):
    """An object remembered across frames."""

    id: int | None = None
    object_type: str
    colour: str | None = None
    make_model: str | None = None
    known_as: str | None = None
    first_seen: datetime
    last_seen: datetime
    last_zone: str | None = None
    on_property: bool = True


class Sighting(BaseModel):
    """A detection placed in context: where it was and what we remember about it."""

    detection: Detection
    zone: str | None
    entity: Entity | None = None
    dwell_seconds: float = 0
    new_visit: bool = False
    visits_today: int = 0
    match_score: int | None = None


class Event(BaseModel):
    id: int | None = None
    frame_id: int
    entity_id: int | None
    timestamp: datetime
    zone: str | None
    object_type: str
    colour: str | None
    make_model: str | None
    action: str | None
    confidence: float
    message: str


class Alert(BaseModel):
    id: int | None = None
    rule_id: str
    severity: Severity
    timestamp: datetime
    zone: str | None
    message: str
    recommendation: str
    frame_id: int
    entity_id: int | None = None
    dedupe_key: str
    status: str = "open"
