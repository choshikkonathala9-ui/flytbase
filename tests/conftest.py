"""Shared fixtures. Tests use the real configuration files and an in-memory index."""

from datetime import datetime
from pathlib import Path

import pytest

from drone_agent.config import load_config
from drone_agent.index.database import Database
from drone_agent.ingest.telemetry import simulate_telemetry
from drone_agent.ingest.text_log import load_scenario
from drone_agent.models import Frame
from drone_agent.pipeline import Pipeline

SCENARIOS = Path(__file__).parents[1] / "data" / "scenarios"


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture
def db():
    with Database() as database:
        yield database


@pytest.fixture
def pipeline(db, config):
    return Pipeline(db, config)


@pytest.fixture
def feed(pipeline, config):
    """Send one frame, with matching telemetry unless ``telemetry=False``."""
    numbers = iter(range(1, 10_000))

    def send(at, text, zone="driveway", telemetry=True, number=None, **overrides):
        moment = datetime.fromisoformat(at)
        if telemetry:
            pipeline.ingest_telemetry(
                simulate_telemetry(config.site, moment, zone, **overrides)
            )
        frame = Frame(
            source="test",
            number=number if number is not None else next(numbers),
            timestamp=moment,
            description=text,
        )
        return pipeline.process(frame)

    return send


@pytest.fixture
def run_scenario(pipeline, config):
    """Run a file from data/scenarios; returns (scenario, results)."""

    def run(name):
        scenario = load_scenario(SCENARIOS / f"{name}.txt", config.site)
        results = []
        for record in scenario.records:
            if record.telemetry:
                pipeline.ingest_telemetry(record.telemetry)
            results.append(pipeline.process(record.frame))
        return scenario, results

    return run


def rule_ids(result):
    return [alert.rule_id for alert in result.alerts]
