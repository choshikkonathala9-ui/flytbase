"""Typed configuration loaded from the YAML files in config/.

Unknown keys are rejected, so a typo can't quietly switch a rule off.
"""

from datetime import datetime, time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from drone_agent.models import Action, Severity

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

REQUIRED_RULES = frozenset(
    {
        "R1",
        "R2",
        "R3",
        "R4",
        "R5-battery",
        "R5-battery-critical",
        "R5-altitude",
        "R5-geofence",
        "R5-telemetry",
        "R6",
    }
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Zone(StrictModel):
    id: str
    name: str
    aliases: list[str]
    restricted: bool = False
    latitude: float
    longitude: float
    altitude_m: float


class KnownVehicle(StrictModel):
    name: str
    object_type: str
    colour: str | None = None
    make_model: str | None = None


class SiteConfig(StrictModel):
    name: str
    home_latitude: float
    home_longitude: float
    geofence_radius_m: float
    zones: list[Zone]
    known_vehicles: list[KnownVehicle] = []

    def zone(self, zone_id: str | None) -> Zone | None:
        return next((z for z in self.zones if z.id == zone_id), None)

    def zone_name(self, zone_id: str | None) -> str:
        zone = self.zone(zone_id)
        return zone.name if zone else "unknown location"

    def zone_by_alias(self, text: str) -> Zone | None:
        wanted = " ".join(text.lower().replace("_", " ").split())
        for zone in self.zones:
            if wanted == zone.name.lower() or wanted in (a.lower() for a in zone.aliases):
                return zone
        return None


class QuietHours(StrictModel):
    start: time
    end: time

    def contains(self, moment: datetime) -> bool:
        """True from start (inclusive) to end (exclusive), including across midnight."""
        clock = moment.time()
        if self.start <= self.end:
            return self.start <= clock < self.end
        return clock >= self.start or clock < self.end


class Thresholds(StrictModel):
    loiter_seconds: float
    repeat_visits: int
    low_battery_pct: float
    critical_battery_pct: float
    min_altitude_m: float
    max_altitude_m: float


class MemoryConfig(StrictModel):
    track_minutes: float
    vehicle_match_hours: float
    visit_gap_hours: float
    visit_debounce_minutes: float


class TelemetryConfig(StrictModel):
    max_age_seconds: float


class Rule(StrictModel):
    severity: Severity
    cooldown_minutes: float
    recommendation: str
    required: list[Action] = Field(min_length=1)
    optional: list[Action] = []

    @field_validator("severity", mode="before")
    @classmethod
    def severity_from_name(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return Severity[value.upper()]
            except KeyError:
                raise ValueError(f"unknown severity: {value}") from None
        return value


class RulesConfig(StrictModel):
    quiet_hours: QuietHours
    thresholds: Thresholds
    memory: MemoryConfig
    telemetry: TelemetryConfig
    rules: dict[str, Rule]

    @field_validator("rules")
    @classmethod
    def all_rules_present(cls, rules: dict[str, Rule]) -> dict[str, Rule]:
        missing = REQUIRED_RULES - rules.keys()
        unknown = rules.keys() - REQUIRED_RULES
        if missing or unknown:
            raise ValueError(f"missing rules {sorted(missing)}, unknown rules {sorted(unknown)}")
        return rules


class LanguageModelConfig(StrictModel):
    name: str
    base_url: str
    context_tokens: int
    max_output_tokens: int
    temperature: float
    timeout_seconds: float


class AgentConfig(StrictModel):
    max_tool_steps: int
    history_turns: int
    history_chars: int
    tool_result_chars: int
    briefing_chars: int


class DetectorConfig(StrictModel):
    weights: str
    image_size: int
    confidence: float
    # Detector class name -> the object type used everywhere else. Others are ignored.
    classes: dict[str, str]


class GateConfig(StrictModel):
    """When a frame is worth the slow vision model."""

    min_interval_seconds: float
    max_interval_seconds: float
    movement_fraction: float


class CaptionerConfig(StrictModel):
    max_output_tokens: int
    context_tokens: int
    longest_side_px: int


class VideoConfig(StrictModel):
    models_dir: str
    sample_fps: float
    frames_dir: str
    jpeg_quality: int
    max_side_px: int
    parked_seconds: float
    confirm_frames: int
    report_seconds: float
    reid_threshold: float | None = None  # None: tracker numbers only, no re-identification
    embedder_dir: str
    detector: DetectorConfig
    gate: GateConfig
    captioner: CaptionerConfig

    def model_path(self, name: str) -> Path:
        return Path(self.models_dir).expanduser() / name

    def frames_path(self) -> Path:
        path = Path(self.frames_dir)
        return path if path.is_absolute() else DEFAULT_CONFIG_DIR.parent / path


class ModelsConfig(StrictModel):
    language_model: LanguageModelConfig
    agent: AgentConfig
    video: VideoConfig


class Config(StrictModel):
    site: SiteConfig
    rules: RulesConfig
    models: ModelsConfig


def load_config(directory: Path | str = DEFAULT_CONFIG_DIR) -> Config:
    directory = Path(directory)

    def read(name: str) -> dict:
        return yaml.safe_load((directory / name).read_text(encoding="utf-8"))

    return Config(
        site=read("zones.yaml"), rules=read("rules.yaml"), models=read("models.yaml")
    )
