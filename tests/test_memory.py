"""Entity matching and visit counting."""

from conftest import rule_ids

DAY = "2026-12-01T"


def visits(db):
    return db.query("SELECT count(*) FROM visits")[0][0]


def test_leaving_and_returning_counts_a_second_visit(feed, db):
    feed(DAY + "08:00", "Blue truck entering at main gate")
    feed(DAY + "09:00", "Blue truck leaving at main gate")
    result = feed(DAY + "10:00", "Blue truck at main gate")
    assert visits(db) == 2
    assert rule_ids(result) == ["R4"]


def test_staying_on_the_property_is_one_visit(feed, db):
    feed(DAY + "08:00", "Blue truck entering at main gate")
    feed(DAY + "08:30", "Blue truck at garage")
    feed(DAY + "11:00", "Blue truck parked at garage")
    assert visits(db) == 1


def test_consecutive_entering_frames_are_one_entry(feed, db):
    feed(DAY + "08:00", "Blue truck entering at main gate")
    feed(DAY + "08:01", "Blue truck entering at main gate")
    assert visits(db) == 1


def test_second_leaving_frame_does_not_create_a_visit(feed, db):
    feed(DAY + "08:00", "Blue truck at garage")
    feed(DAY + "09:00", "Blue truck leaving at main gate")
    feed(DAY + "09:30", "Blue truck leaving at main gate")
    assert visits(db) == 1


def test_long_absence_starts_a_new_visit(feed, db):
    feed(DAY + "01:00", "Blue truck on the driveway")
    feed(DAY + "12:00", "Blue truck on the driveway")
    assert visits(db) == 2


def test_visits_are_counted_per_day(feed):
    feed("2026-12-01T08:00", "Blue truck entering at main gate")
    result = feed("2026-12-02T07:00", "Blue truck entering at main gate")
    assert result.events[0].entity_id == 1
    assert rule_ids(result) == []


def test_different_colours_are_different_vehicles(feed, db):
    feed(DAY + "08:00", "Blue truck on the driveway")
    feed(DAY + "08:01", "Red truck on the driveway")
    assert len(db.list_entities()) == 2


def test_make_and_model_enrich_an_earlier_sighting(feed, db):
    feed(DAY + "08:00", "Blue truck on the driveway")
    feed(DAY + "09:00", "Blue Ford F150 at garage")
    (truck,) = db.list_entities()
    assert truck.make_model == "Ford F150"


def test_best_matching_vehicle_wins(feed, db):
    feed(DAY + "08:00", "Blue Ford Ranger on the driveway")
    feed(DAY + "08:30", "Blue Ford F150 on the driveway")
    result = feed(DAY + "09:00", "Ford Ranger at garage")
    assert result.events[0].entity_id == 1


def test_person_is_not_recognised_hours_later(feed, db):
    feed(DAY + "08:00", "Person at garage")
    feed(DAY + "12:00", "Person at garage")
    assert len(db.list_entities()) == 2


def test_two_identical_objects_in_one_frame_stay_separate(feed, db):
    feed(DAY + "08:00", "Two white cars on the driveway")
    assert len(db.list_entities()) == 2


def test_late_frame_is_indexed_but_does_not_change_visits(feed, db):
    feed(DAY + "10:00", "Blue truck leaving at main gate")
    result = feed(DAY + "09:00", "Blue truck entering at main gate")
    assert result.late
    assert visits(db) == 1
    (truck,) = db.list_entities()
    assert not truck.on_property
    assert truck.first_seen.hour == 9


def test_memory_survives_a_restart(tmp_path, config):
    from datetime import datetime

    from drone_agent.index.database import Database
    from drone_agent.models import Frame
    from drone_agent.pipeline import Pipeline

    path = tmp_path / "index.db"
    for number, hour in ((1, 8), (2, 9)):
        with Database(path) as database:
            moment = datetime(2026, 12, 1, hour)
            frame = Frame(source="s", number=number, timestamp=moment,
                          description="Blue truck entering at main gate")
            Pipeline(database, config).process(frame)
    with Database(path) as database:
        assert len(database.list_entities()) == 1
        assert visits(database) == 2
