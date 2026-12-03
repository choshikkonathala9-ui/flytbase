"""Storing frames and querying them by object, place, time and text."""

from datetime import date, time

import pytest

from drone_agent.index.search import EventQuery, parse_query, search_events


@pytest.fixture
def indexed(feed):
    feed("2026-12-01T08:00", "Blue truck at main gate")
    feed("2026-12-01T12:00", "Red car at garage")
    feed("2026-12-01T23:30", "Person on the driveway")
    feed("2026-12-02T01:00", "White van on the driveway")


def frames(db, query):
    return [hit.frame_no for hit in search_events(db, query)]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (EventQuery(), [1, 2, 3, 4]),
        (EventQuery(object_types=("truck",)), [1]),
        (EventQuery(colour="red"), [2]),
        (EventQuery(zone="driveway"), [3, 4]),
        (EventQuery(on_date=date(2026, 12, 2)), [4]),
        (EventQuery(start_time=time(8), end_time=time(12)), [1, 2]),
        (EventQuery(start_time=time(22), end_time=time(6)), [3, 4]),
        (EventQuery(text="truck gate"), [1]),
        (EventQuery(object_types=("truck",), zone="garage"), []),
        (EventQuery(limit=2), [1, 2]),
    ],
)
def test_filters(indexed, db, query, expected):
    assert frames(db, query) == expected


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        ("show all truck events", [1]),
        ("show all vehicle events", [1, 2, 4]),
        ("people on the driveway", [3]),
        ("anything between 22:00 and 06:00 on the driveway", [3, 4]),
        ("vehicles after 11:00 on 2026-12-01", [2]),
        ("events at 12:00", [2]),
        ("white van today", [4]),
        ("show everything", [1, 2, 3, 4]),
    ],
)
def test_plain_language_queries(indexed, db, config, request_text, expected):
    query = parse_query(request_text, config.site, today=date(2026, 12, 2))
    assert frames(db, query) == expected


@pytest.mark.parametrize(
    ("day", "expected"), [(date(2026, 12, 1), [3, 4]), (date(2026, 12, 2), [])]
)
def test_overnight_window_with_a_date_runs_into_the_next_morning(indexed, db, day, expected):
    query = EventQuery(on_date=day, start_time=time(22), end_time=time(6))
    assert frames(db, query) == expected


def test_unknown_request_is_rejected_instead_of_returning_everything(config):
    with pytest.raises(ValueError):
        parse_query("show unicorns", config.site)


@pytest.mark.parametrize("text", ['"', "truck AND OR", "a-b (c) *", "'; DROP TABLE frames;--"])
def test_text_search_treats_input_as_plain_words(indexed, db, text):
    search_events(db, EventQuery(text=text))
    assert db.query("SELECT count(*) FROM frames")[0][0] == 4


def test_frames_without_objects_are_still_indexed(feed, db):
    feed("2026-12-01T08:00", "Heavy rain over the property")
    rows = db.query(
        "SELECT rowid FROM frames_fts WHERE frames_fts MATCH ?", ('"rain"',)
    )
    assert len(rows) == 1


def test_frame_stores_its_telemetry(feed, db):
    feed("2026-12-01T08:00", "Blue truck at gate", zone="main_gate", battery_pct=77)
    row = db.query("SELECT zone, battery_pct, altitude_m FROM frames")[0]
    assert (row["zone"], row["battery_pct"], row["altitude_m"]) == ("main_gate", 77, 30)


def test_clear_empties_the_index_including_text_search(indexed, db):
    db.clear()
    assert frames(db, EventQuery()) == []
    assert db.query("SELECT rowid FROM frames_fts WHERE frames_fts MATCH ?", ('"truck"',)) == []
