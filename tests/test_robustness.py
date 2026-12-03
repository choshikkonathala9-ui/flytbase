"""Failures of inputs, models and configuration."""

import shutil
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from conftest import rule_ids
from drone_agent.config import DEFAULT_CONFIG_DIR, load_config
from drone_agent.ingest.telemetry import TelemetryBuffer, simulate_telemetry
from drone_agent.ingest.text_log import parse_scenario
from drone_agent.models import Frame
from drone_agent.pipeline import Pipeline
from drone_agent.ui.cli import main

NOON = datetime(2026, 12, 1, 12)


class OfflineModel:
    def analyze(self, frame):
        raise ConnectionError("model server not reachable")


def test_monitoring_continues_when_the_model_is_offline(db, config):
    pipeline = Pipeline(db, config, analyzer=OfflineModel())
    pipeline.ingest_telemetry(simulate_telemetry(config.site, NOON, "driveway", battery_pct=5))
    frame = Frame(source="s", number=1, timestamp=NOON, description="anything")
    result = pipeline.process(frame)
    assert "model server not reachable" in result.analysis_error
    assert rule_ids(result) == ["R5-battery-critical"]
    assert db.query("SELECT analysis_error FROM frames")[0][0]


def test_a_failure_while_storing_leaves_nothing_half_written(feed, db, monkeypatch):
    def fail(*_):
        raise RuntimeError("disk full")

    monkeypatch.setattr(db, "add_event", fail)
    with pytest.raises(RuntimeError):
        feed("2026-12-01T12:00", "Blue truck at gate", number=1)
    assert db.query("SELECT count(*) FROM frames")[0][0] == 0
    assert db.list_entities() == []

    monkeypatch.undo()
    assert not feed("2026-12-01T12:00", "Blue truck at gate", number=1).duplicate


def test_telemetry_arriving_out_of_order_is_matched_by_time(config):
    buffer = TelemetryBuffer()
    for offset in (20, 0, 10):
        moment = NOON + timedelta(seconds=offset)
        buffer.add(simulate_telemetry(config.site, moment, "driveway", battery_pct=offset))
    assert buffer.nearest(NOON + timedelta(seconds=9), 10).battery_pct == 10
    assert buffer.nearest(NOON + timedelta(seconds=40), 10) is None


def test_a_corrected_telemetry_sample_replaces_the_earlier_one(config):
    buffer = TelemetryBuffer()
    for battery in (80, 8):
        buffer.add(simulate_telemetry(config.site, NOON, "driveway", battery_pct=battery))
    assert buffer.nearest(NOON, 10).battery_pct == 8


def test_search_accepts_synonyms_and_rejects_unknown_words(tmp_path, capsys):
    database = str(tmp_path / "cli.db")
    scenario = str(DEFAULT_CONFIG_DIR.parent / "data" / "scenarios" / "daily_patrol.txt")
    main(["--db", database, "run", scenario])
    capsys.readouterr()
    assert main(["--db", database, "search", "--object", "trucks", "--colour", "Blue"]) == 0
    assert "4 event(s)" in capsys.readouterr().out
    assert main(["--db", database, "search", "--object", "unicorn"]) == 2
    assert main(["--db", database, "search", "--colour", "plaid"]) == 2


def test_telemetry_buffer_is_bounded(config):
    buffer = TelemetryBuffer(max_samples=2)
    for offset in range(3):
        moment = NOON + timedelta(minutes=offset)
        buffer.add(simulate_telemetry(config.site, moment, "driveway"))
    assert buffer.nearest(NOON, 1) is None


@pytest.mark.parametrize(
    ("text", "warning"),
    [
        ("Frame 1: x\nTime: 10:00", "no valid Date"),
        ("Date: 2026-13-01", "invalid date"),
        ("Date: 2026-12-01\nTime: 10:00", "without a frame"),
        ("Date: 2026-12-01\nFrame 1: x", "no Time line"),
        ("Date: 2026-12-01\nFrame 1: x\nTime: later", "skipped"),
        ("Date: 2026-12-01\nFrame 1: x\nTime: 10:00, Battery: full", "skipped"),
        ("Date: 2026-12-01\nFrame 1: x\nTime: 10:00, Speed: 3", "unknown field"),
        ("Date: 2026-12-01\nFrame 1: x\nTime: 10:00, Status: flying", "skipped"),
        ("hello", "unrecognised line"),
    ],
)
def test_bad_scenario_lines_produce_warnings(config, text, warning):
    scenario = parse_scenario(text, "s", config.site)
    assert any(warning in w for w in scenario.warnings)


def test_a_bad_date_does_not_reuse_the_previous_one(config):
    text = "Date: 2026-12-01\nDate: oops\nFrame 1: x\nTime: 10:00"
    assert parse_scenario(text, "s", config.site).records == []


def test_configuration_typo_is_rejected(tmp_path):
    shutil.copytree(DEFAULT_CONFIG_DIR, tmp_path / "config")
    rules = tmp_path / "config" / "rules.yaml"
    rules.write_text(
        rules.read_text(encoding="utf-8").replace("loiter_seconds", "loiter_secs"),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_config(tmp_path / "config")


def test_command_line_end_to_end(tmp_path, capsys):
    database = str(tmp_path / "cli.db")
    scenario = str(DEFAULT_CONFIG_DIR.parent / "data" / "scenarios" / "daily_patrol.txt")
    assert main(["--db", database, "run", scenario]) == 0
    assert "ALERT  [HIGH] Person loitering at main gate, 00:01." in capsys.readouterr().out

    assert main(["--db", database, "query", "show all truck events"]) == 0
    assert "4 event(s)" in capsys.readouterr().out
    assert main(["--db", database, "search", "--object", "vehicle", "--zone", "gate"]) == 0
    assert "3 event(s)" in capsys.readouterr().out
    assert main(["--db", database, "alerts", "--min-severity", "high"]) == 0
    assert "1 alert(s)" in capsys.readouterr().out
    assert main(["--db", database, "entities"]) == 0
    assert "Resident car" in capsys.readouterr().out


def test_command_line_reports_mistakes(tmp_path, capsys):
    database = str(tmp_path / "cli.db")
    assert main(["--db", database, "run", "missing.txt"]) == 2
    assert main(["--db", database, "query", "show unicorns"]) == 2
    assert main(["--db", database, "search", "--zone", "moon"]) == 2
    assert "unknown zone" in capsys.readouterr().err
