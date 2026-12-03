"""Each rule on both sides of its threshold."""

import pytest

from conftest import rule_ids


@pytest.mark.parametrize(
    ("clock", "expected"),
    [("21:59", []), ("22:00", ["R1"]), ("00:00", ["R1"]), ("05:59", ["R1"]), ("06:00", [])],
)
def test_quiet_hours_boundaries(feed, clock, expected):
    result = feed(f"2026-12-01T{clock}", "Person at main gate", zone="main_gate")
    assert rule_ids(result) == expected


def test_person_in_unrestricted_zone_is_not_an_intrusion(feed):
    assert rule_ids(feed("2026-12-01T23:00", "Person on the driveway")) == []


def test_unknown_location_at_night_is_treated_as_restricted(feed):
    result = feed("2026-12-01T23:00", "Person walking", zone=None)
    assert rule_ids(result) == ["R1"]


def test_zone_named_in_the_text_beats_the_drone_position(feed):
    result = feed("2026-12-01T23:00", "Person at the garage", zone="driveway")
    assert result.events[0].zone == "garage"
    assert rule_ids(result) == ["R1"]


@pytest.mark.parametrize(("seconds", "expected"), [(59, []), (60, ["R2"])])
def test_loitering_dwell_threshold(feed, seconds, expected):
    feed("2026-12-01T23:00:00", "Person at main gate", zone="main_gate")
    minute, second = divmod(seconds, 60)
    result = feed(
        f"2026-12-01T23:{minute:02}:{second:02}", "Person at main gate", zone="main_gate"
    )
    assert rule_ids(result) == expected


def test_reported_loitering_alerts_at_once_without_a_second_medium_alert(feed):
    result = feed("2026-12-01T00:01", "Person loitering at main gate", zone="main_gate")
    assert rule_ids(result) == ["R2"]


def test_repeat_alerts_are_suppressed_until_the_cooldown_ends(feed):
    def look(clock):
        return rule_ids(feed(f"2026-12-01T{clock}", "White van on the driveway"))

    assert look("23:00") == ["R3"]
    assert look("23:30") == []
    assert look("23:59") == []
    assert look("23:59:59") == []
    assert rule_ids(feed("2026-12-02T00:00", "White van on the driveway")) == ["R3"]


def test_known_vehicle_raises_nothing_at_night(feed):
    result = feed("2026-12-01T23:00", "Silver Toyota Camry in the garage", zone="garage")
    assert rule_ids(result) == []


def test_a_vehicle_that_only_resembles_the_known_one_is_unknown(feed):
    result = feed("2026-12-01T23:00", "Black Toyota Camry in the garage", zone="garage")
    assert rule_ids(result) == ["R3"]


def test_a_lookalike_does_not_inherit_the_known_vehicles_trust(feed, db):
    feed("2026-12-01T18:00", "Silver Toyota Camry in the garage", zone="garage")
    result = feed("2026-12-01T23:00", "Silver car in the garage", zone="garage")
    assert rule_ids(result) == ["R3"]
    assert len(db.list_entities()) == 2


def test_make_and_model_keep_their_capitals_in_alerts(feed):
    result = feed("2026-12-01T23:00", "Ford F150 on the driveway")
    assert result.alerts[0].message == (
        "Unknown Ford F150 at driveway during quiet hours, 23:00."
    )


@pytest.mark.parametrize(
    ("battery", "expected"),
    [(26, []), (25, ["R5-battery"]), (11, ["R5-battery"]), (10, ["R5-battery-critical"])],
)
def test_battery_thresholds(feed, battery, expected):
    result = feed("2026-12-01T12:00", "Empty driveway", battery_pct=battery)
    assert rule_ids(result) == expected


def test_low_battery_does_not_alert_while_docked(feed):
    result = feed("2026-12-01T12:00", "Dock", zone="dock", battery_pct=5)
    assert rule_ids(result) == []


def test_critical_battery_is_not_hidden_by_an_earlier_low_battery_alert(feed):
    feed("2026-12-01T12:00", "Empty driveway", battery_pct=20)
    result = feed("2026-12-01T12:01", "Empty driveway", battery_pct=8)
    assert rule_ids(result) == ["R5-battery-critical"]


@pytest.mark.parametrize(
    ("altitude", "expected"),
    [(9, ["R5-altitude"]), (10, []), (120, []), (121, ["R5-altitude"])],
)
def test_altitude_limits(feed, altitude, expected):
    result = feed("2026-12-01T12:00", "Empty driveway", altitude_m=altitude)
    assert rule_ids(result) == expected


@pytest.mark.parametrize(("north", "expected"), [(0.0013, []), (0.0014, ["R5-geofence"])])
def test_geofence_radius(feed, north, expected):
    result = feed("2026-12-01T12:00", "Empty driveway", latitude=37.0 + north)
    assert rule_ids(result) == expected


def test_missing_telemetry_raises_a_safety_alert(feed):
    result = feed("2026-12-01T12:00", "Empty driveway", telemetry=False)
    assert rule_ids(result) == ["R5-telemetry"]


def test_stale_telemetry_is_not_used(feed):
    feed("2026-12-01T12:00:00", "Empty driveway")
    result = feed("2026-12-01T12:00:11", "Empty driveway", telemetry=False)
    assert result.telemetry is None
    assert rule_ids(result) == ["R5-telemetry"]


def test_two_intruders_get_one_alert_each(feed):
    result = feed("2026-12-01T23:00", "Two people at main gate", zone="main_gate")
    assert rule_ids(result) == ["R1", "R1"]
    assert len({a.entity_id for a in result.alerts}) == 2
