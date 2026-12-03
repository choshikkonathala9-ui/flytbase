"""End-to-end behaviour on the scripted scenarios, including the expected sample output."""

from drone_agent.index.search import parse_query, search_events
from drone_agent.models import Severity


def messages(results):
    return [event.message for result in results for event in result.events]


def alert_messages(results):
    return [alert.message for result in results for alert in result.alerts]


def test_truck_is_logged_correctly(run_scenario):
    _, results = run_scenario("daily_patrol")
    assert "Blue Ford F150 spotted at garage, 12:00." in messages(results)


def test_loitering_alert_is_raised_just_after_midnight(run_scenario):
    _, results = run_scenario("daily_patrol")
    alert = next(a for r in results for a in r.alerts if a.rule_id == "R2")
    assert alert.message == "Person loitering at main gate, 00:01."
    assert alert.severity == Severity.HIGH
    assert alert.recommendation


def test_daily_patrol_raises_exactly_the_expected_alerts(run_scenario):
    scenario, results = run_scenario("daily_patrol")
    assert scenario.warnings == []
    assert alert_messages(results) == [
        "Person detected at main gate during quiet hours, 23:59.",
        "Person loitering at main gate, 00:01.",
        "Unknown white van at driveway during quiet hours, 02:10.",
        "Blue Ford F150 entered twice today, 17:40.",
        "Person detected at perimeter fence during quiet hours, 22:30.",
    ]


def test_show_all_truck_events(run_scenario, db, config):
    run_scenario("daily_patrol")
    hits = search_events(db, parse_query("show all truck events", config.site))
    assert [hit.frame_no for hit in hits] == [7, 9, 11, 12]
    assert {hit.object_type for hit in hits} == {"truck"}


def test_the_truck_is_one_entity_with_two_visits(run_scenario, db):
    run_scenario("daily_patrol")
    trucks = [e for e in db.list_entities() if e.object_type == "truck"]
    assert len(trucks) == 1
    assert db.query("SELECT count(*) FROM visits WHERE entity_id = ?", (trucks[0].id,))[0][0] == 2


def test_emergency_alerts_are_ordered_by_severity(run_scenario):
    _, results = run_scenario("emergency")
    for result in results:
        severities = [alert.severity for alert in result.alerts]
        assert severities == sorted(severities, reverse=True)


def test_emergency_scenario_covers_every_safety_rule(run_scenario):
    _, results = run_scenario("emergency")
    by_frame = {r.frame.number: [a.rule_id for a in r.alerts] for r in results}
    assert by_frame == {
        1: ["R5-battery", "R1"],
        2: ["R5-battery-critical", "R2"],
        3: ["R6"],  # smoke; the battery alert is within its cooldown
        4: ["R6"],  # fire; the earlier smoke alert covers the smoke
        5: ["R5-altitude", "R5-geofence"],
        6: ["R5-telemetry", "R1"],
    }


def test_messy_input_is_reported_and_does_not_stop_the_run(run_scenario, db):
    scenario, results = run_scenario("dynamic_inputs")
    assert len(scenario.warnings) == 3
    assert [r.frame.number for r in results] == [1, 1, 2, 3, 5, 7]
    assert [r.duplicate for r in results] == [False, True, False, False, False, False]
    assert [r.late for r in results] == [False, False, False, True, False, False]
    assert db.query("SELECT count(*) FROM frames")[0][0] == 5


def test_replaying_a_scenario_changes_nothing(run_scenario, db):
    run_scenario("daily_patrol")
    before = [db.query(f"SELECT count(*) FROM {t}")[0][0]
              for t in ("frames", "events", "entities", "visits", "alerts")]
    _, results = run_scenario("daily_patrol")
    after = [db.query(f"SELECT count(*) FROM {t}")[0][0]
             for t in ("frames", "events", "entities", "visits", "alerts")]
    assert all(result.duplicate for result in results)
    assert before == after
