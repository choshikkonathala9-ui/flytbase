"""The keyframe gate decides from tracked objects only, so it needs no model or video."""

from datetime import datetime, timedelta

import pytest

from drone_agent.config import GateConfig
from drone_agent.perception.detector import TrackedObject
from drone_agent.perception.gate import KeyframeGate

START = datetime(2026, 12, 1, 12, 0, 0)


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


def thing(track_id, kind="car", x=100.0, y=100.0, size=100.0):
    return TrackedObject(kind, 0.9, (x, y, x + size, y + size), track_id)


@pytest.fixture
def gate():
    return KeyframeGate(
        GateConfig(min_interval_seconds=5, max_interval_seconds=15, movement_fraction=0.5)
    )


def test_an_empty_scene_is_never_a_keyframe(gate):
    assert not gate.decide(at(0), []).keyframe
    assert not gate.decide(at(60), []).keyframe


def test_the_first_object_is_a_keyframe(gate):
    decision = gate.decide(at(0), [thing(1)])
    assert decision.keyframe and decision.reason == "something came into view"


def test_a_steady_scene_is_checked_only_now_and_then(gate):
    gate.decide(at(0), [thing(1)])
    assert not gate.decide(at(6), [thing(1)]).keyframe
    assert not gate.decide(at(14), [thing(1)]).keyframe
    decision = gate.decide(at(15), [thing(1)])
    assert decision.keyframe and decision.reason == "periodic check"


def test_a_new_object_is_a_keyframe_once_the_interval_has_passed(gate):
    gate.decide(at(0), [thing(1)])
    decision = gate.decide(at(6), [thing(1), thing(2, x=400)])
    assert decision.keyframe and decision.reason == "new object"


def test_a_change_inside_the_minimum_interval_is_delayed_not_lost(gate):
    gate.decide(at(0), [thing(1)])
    both = [thing(1), thing(2, x=400)]
    assert not gate.decide(at(2), both).keyframe  # too soon
    assert not gate.decide(at(4.5), both).keyframe
    assert gate.decide(at(5), both).keyframe  # the same change, now allowed


def test_a_person_who_moves_a_lot_is_a_keyframe(gate):
    gate.decide(at(0), [thing(1, "person", x=100)])
    assert not gate.decide(at(6), [thing(1, "person", x=120)]).keyframe  # a small step
    decision = gate.decide(at(7), [thing(1, "person", x=300)])
    assert decision.keyframe and decision.reason == "person moved"


def test_a_moving_vehicle_is_not_a_keyframe_by_itself(gate):
    """From a moving drone everything on the ground appears to move."""
    gate.decide(at(0), [thing(1, "car", x=100)])
    assert not gate.decide(at(6), [thing(1, "car", x=900)]).keyframe


def test_leaving_the_view_and_coming_back_is_something_new(gate):
    gate.decide(at(0), [thing(1)])
    assert not gate.decide(at(3), []).keyframe
    decision = gate.decide(at(10), [thing(1)])
    assert decision.keyframe and decision.reason == "something came into view"


def test_a_reset_starts_afresh(gate):
    gate.decide(at(0), [thing(1)])
    gate.reset()
    assert gate.decide(at(1), [thing(1)]).keyframe
