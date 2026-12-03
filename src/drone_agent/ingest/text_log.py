"""Parser for text-simulated frames and telemetry.

Format:

    Date: 2026-12-01
    Frame 1: Blue truck at gate
    Time: 00:01, Location: Gate

The Time line can also carry Battery: 18%, Altitude: 30, Position: 37.0 -122.0,
Status: returning and Telemetry: lost. A new Date line is needed when the day changes.
Bad entries are skipped with a warning, so one broken line doesn't stop a run.
"""

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path

from drone_agent.config import SiteConfig
from drone_agent.ingest.telemetry import simulate_telemetry
from drone_agent.models import Frame, Telemetry

FRAME_LINE = re.compile(r"^frame\s+(\d+)\s*:\s*(.*)$", re.IGNORECASE)


@dataclass
class Record:
    frame: Frame
    telemetry: Telemetry | None


@dataclass
class Scenario:
    records: list[Record] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_scenario(path: Path | str, site: SiteConfig) -> Scenario:
    path = Path(path)
    return parse_scenario(path.read_text(encoding="utf-8-sig"), path.stem, site)


def parse_scenario(text: str, source: str, site: SiteConfig) -> Scenario:
    scenario = Scenario()
    day: date | None = None
    pending: tuple[int, int, str] | None = None  # line number, frame number, description

    def drop_pending() -> None:
        if pending:
            scenario.warnings.append(
                f"line {pending[0]}: frame {pending[1]} has no Time line, skipped"
            )

    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        if match := FRAME_LINE.match(line):
            drop_pending()
            pending = (line_number, int(match[1]), match[2].strip())
        elif line.lower().startswith("date:"):
            try:
                day = date.fromisoformat(line.split(":", 1)[1].strip())
            except ValueError:
                # Keeping the previous date would silently misdate the following frames.
                day = None
                scenario.warnings.append(f"line {line_number}: invalid date")
        elif line.lower().startswith("time:"):
            if not pending:
                scenario.warnings.append(f"line {line_number}: Time line without a frame")
                continue
            _, number, description = pending
            pending = None
            if day is None:
                scenario.warnings.append(
                    f"line {line_number}: frame {number} has no valid Date, skipped"
                )
                continue
            try:
                record = _build_record(line, day, source, number, description, site, scenario)
            except ValueError as error:
                scenario.warnings.append(
                    f"line {line_number}: frame {number} skipped ({error})"
                )
                continue
            scenario.records.append(record)
        else:
            scenario.warnings.append(f"line {line_number}: unrecognised line")

    drop_pending()
    return scenario


def _build_record(
    line: str,
    day: date,
    source: str,
    number: int,
    description: str,
    site: SiteConfig,
    scenario: Scenario,
) -> Record:
    fields: dict[str, str] = {}
    for part in line.split(","):
        key, separator, value = part.partition(":")
        if not separator:
            raise ValueError(f"expected 'Key: value', got '{part.strip()}'")
        fields[key.strip().lower()] = value.strip()

    unknown = fields.keys() - {
        "time", "location", "battery", "altitude", "position", "status", "telemetry",
    }
    if unknown:
        raise ValueError(f"unknown field {sorted(unknown)}")

    timestamp = datetime.combine(day, time.fromisoformat(fields["time"]))
    frame = Frame(source=source, number=number, timestamp=timestamp, description=description)
    if fields.get("telemetry", "").lower() == "lost":
        return Record(frame, None)

    zone = None
    if location := fields.get("location"):
        zone = site.zone_by_alias(location)
        if zone is None:
            scenario.warnings.append(f"frame {number}: unknown location '{location}'")

    overrides: dict[str, object] = {}
    if "battery" in fields:
        overrides["battery_pct"] = float(fields["battery"].rstrip("%"))
    if "altitude" in fields:
        overrides["altitude_m"] = float(fields["altitude"].rstrip("m "))
    if "position" in fields:
        latitude, longitude = fields["position"].split()
        overrides["latitude"], overrides["longitude"] = float(latitude), float(longitude)
    if "status" in fields:
        overrides["status"] = fields["status"].lower()

    telemetry = simulate_telemetry(site, timestamp, zone.id if zone else None, **overrides)
    return Record(frame, telemetry)
