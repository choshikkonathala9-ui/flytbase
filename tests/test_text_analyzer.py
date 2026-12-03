"""Object extraction from text descriptions."""

from datetime import datetime

import pytest

from drone_agent.models import Frame
from drone_agent.perception.text_analyzer import TextAnalyzer


@pytest.fixture(scope="module")
def analyze(config):
    analyzer = TextAnalyzer(config.site)

    def run(text):
        frame = Frame(source="t", number=1, timestamp=datetime(2026, 12, 1), description=text)
        return [
            (d.object_type, d.colour, d.make_model, d.action, d.zone)
            for d in analyzer.analyze(frame)
        ]

    return run


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Blue truck at gate", [("truck", "blue", None, None, "main_gate")]),
        ("Blue Ford F150 at garage", [("truck", "blue", "Ford F150", None, "garage")]),
        ("blue ford f-150 pickup truck", [("truck", "blue", "Ford F150", None, None)]),
        ("Truck followed by a Ford F150", [
            ("truck", None, None, None, None), ("truck", None, "Ford F150", None, None)]),
        ("Person loitering at main gate", [("person", None, None, "loitering", "main_gate")]),
        ("Trespasser climbing the fence", [
            ("person", None, None, "climbing", "perimeter_fence")]),
        ("Man in a red jacket walking", [("person", "red", None, "walking", None)]),
        ("Blue truck at the garage, parked", [("truck", "blue", None, "parked", "garage")]),
        ("Gray sedan leaving", [("car", "grey", None, "leaving", None)]),
        ("Person standing next to a parked van", [
            ("person", None, None, "standing", None), ("van", None, None, "parked", None)]),
        ("Red car and a courier walking on the driveway", [
            ("car", "red", None, None, "driveway"),
            ("person", None, None, "walking", "driveway")]),
        ("Car at garage and dog in backyard", [
            ("car", None, None, None, "garage"), ("animal", None, None, None, "backyard")]),
    ],
)
def test_extraction(analyze, text, expected):
    assert analyze(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Main gate closed, no activity",
        "No people or vehicles visible",
        "Driveway without a car",
        "Cartons stacked near the fireplace",
    ],
)
def test_nothing_is_invented(analyze, text):
    assert analyze(text) == []


@pytest.mark.parametrize(("text", "count"), [("Two white cars", 2), ("3 people", 3),
                                             ("500 cars", 20)])
def test_counts(analyze, text, count):
    assert len(analyze(text)) == count
