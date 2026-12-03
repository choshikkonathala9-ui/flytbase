"""Video: sampling, colour naming, the analyzer and the pipeline, with fake models.

No GPU, detector weights or language model is needed. Only OpenCV and numpy.
"""

from datetime import datetime, time, timedelta
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from drone_agent.config import GateConfig, load_config
from drone_agent.index.search import EventQuery, search_events
from drone_agent.index.visual import frames_embedded, search_visual
from drone_agent.ingest.video import ClipSpec, VideoError, load_manifest, sample_clip
from drone_agent.models import Frame
from drone_agent.perception.colour import NAMES, vehicle_colour
from drone_agent.perception.detector import TrackedObject
from drone_agent.perception.gate import KeyframeGate
from drone_agent.perception.video_analyzer import VideoAnalyzer, summarise
from drone_agent.pipeline import Pipeline
from drone_agent.vocabulary import COLOURS

from conftest import rule_ids

START = datetime(2026, 12, 1, 23, 0, 0)  # inside quiet hours


# Fakes -----------------------------------------------------------------------------


class FakeTracker:
    """Returns one scripted list of objects per call."""

    def __init__(self, script):
        self._script = list(script)
        self.resets = 0

    def track(self, image):
        return self._script.pop(0) if self._script else []

    def reset(self):
        self.resets += 1


class FakeCaptioner:
    def __init__(self, fail=False):
        self.calls = []
        self._fail = fail

    def caption(self, image, hint=""):
        self.calls.append(hint)
        if self._fail:
            raise RuntimeError("model offline")
        return "A caption."


class FakeEmbedder:
    """Three-dimensional vectors: truck, person, other. Read from the file name or text."""

    name = "fake"

    def _vector(self, text):
        text = text.lower()
        vector = np.array(
            [1.0 if "truck" in text else 0.0, 1.0 if "person" in text else 0.0, 0.1],
            dtype=np.float32,
        )
        return vector / np.linalg.norm(vector)

    def embed_file(self, path):
        return self._vector(Path(path).name)

    def embed_text(self, text):
        return self._vector(text)


def box(track_id, kind="car", x=100.0, y=100.0, size=100.0):
    return TrackedObject(kind, 0.9, (x, y, x + size, y + size), track_id)


@pytest.fixture
def images(tmp_path):
    """Make small image files and the frames that point at them."""

    def make(count, source="clip", step=0.5, start=START, name="frame"):
        frames = []
        for number in range(1, count + 1):
            path = tmp_path / f"{source}-{name}{number}.jpg"
            cv2.imwrite(str(path), np.zeros((64, 64, 3), np.uint8))
            frames.append(
                Frame(
                    source=source,
                    number=number,
                    timestamp=start + timedelta(seconds=step * (number - 1)),
                    image_path=str(path),
                )
            )
        return frames

    return make


def make_analyzer(script, captioner=None, **settings):
    gate = KeyframeGate(
        GateConfig(min_interval_seconds=5, max_interval_seconds=15, movement_fraction=0.5)
    )
    return VideoAnalyzer(FakeTracker(script), gate, captioner, **settings)


# Colour ----------------------------------------------------------------------------


def swatch(bgr):
    return np.full((100, 100, 3), bgr, np.uint8)


@pytest.mark.parametrize(
    "bgr, expected",
    [
        ((0, 0, 220), "red"),
        ((220, 40, 20), "blue"),
        ((30, 160, 40), "green"),
        ((20, 220, 230), "yellow"),
        ((245, 245, 245), "white"),
        ((10, 10, 10), "black"),
        ((170, 170, 170), "silver"),
        ((90, 90, 90), "grey"),
    ],
)
def test_vehicle_colour_names_the_dominant_colour(bgr, expected):
    assert vehicle_colour(swatch(bgr), (0, 0, 100, 100)) == expected


def test_colour_looks_at_the_middle_of_the_box_not_its_edges():
    image = swatch((0, 0, 220))  # red car
    image[:, :20] = (245, 245, 245)  # white road at the left edge
    image[:, 80:] = (245, 245, 245)  # and at the right edge
    assert vehicle_colour(image, (0, 0, 100, 100)) == "red"


def test_every_colour_name_is_in_the_shared_vocabulary():
    assert set(NAMES) <= set(COLOURS)


def test_a_tiny_or_offscreen_box_has_no_colour():
    assert vehicle_colour(swatch((0, 0, 220)), (10, 10, 14, 14)) is None
    assert vehicle_colour(swatch((0, 0, 220)), (500, 500, 600, 600)) is None


# Sampling and the manifest ------------------------------------------------------------


@pytest.fixture
def clip_file(tmp_path):
    """A 3 second, 10 fps clip."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for index in range(30):
        writer.write(np.full((48, 64, 3), index * 8, np.uint8))
    writer.release()
    return path


def test_sampling_takes_frames_at_the_requested_rate(config, clip_file, tmp_path):
    spec = ClipSpec(file=clip_file, start=START, zone="driveway", fps=2)
    records = list(sample_clip(spec, config.site, config.models.video, tmp_path / "frames"))
    assert len(records) == 6
    assert [r.frame.number for r in records] == [1, 2, 3, 4, 5, 6]
    offsets = [(r.frame.timestamp - START).total_seconds() for r in records]
    assert offsets == pytest.approx([0, 0.5, 1.0, 1.5, 2.0, 2.5], abs=0.11)
    for record in records:
        assert cv2.imread(record.frame.image_path) is not None
        assert record.telemetry.zone == "driveway"
        assert record.telemetry.timestamp == record.frame.timestamp


def test_large_frames_are_saved_at_the_detector_size(config, tmp_path):
    path = tmp_path / "big.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (2560, 1440))
    for _ in range(5):
        writer.write(np.zeros((1440, 2560, 3), np.uint8))
    writer.release()
    spec = ClipSpec(file=path, start=START, zone="driveway", fps=1)
    record = next(sample_clip(spec, config.site, config.models.video, tmp_path / "frames"))
    height, width = cv2.imread(record.frame.image_path).shape[:2]
    assert max(height, width) == config.models.video.max_side_px
    assert width / height == pytest.approx(2560 / 1440, abs=0.01)  # same shape


def test_the_clip_name_is_the_source_and_frames_are_per_clip(config, clip_file, tmp_path):
    spec = ClipSpec(file=clip_file, start=START, zone="driveway", source="gate-cam", fps=1)
    records = list(sample_clip(spec, config.site, config.models.video, tmp_path / "frames"))
    assert {r.frame.source for r in records} == {"gate-cam"}
    assert (tmp_path / "frames" / "gate-cam" / "f00001.jpg").is_file()


def test_manifest_overrides_reach_the_telemetry(config, clip_file, tmp_path):
    spec = ClipSpec(file=clip_file, start=START, zone="driveway", fps=1, battery_pct=40)
    record = next(sample_clip(spec, config.site, config.models.video, tmp_path / "frames"))
    assert record.telemetry.battery_pct == 40


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"zone": "moon base"}, "unknown zone"),
        ({"file": "missing.avi"}, "file not found"),
        ({"fps": 0}, "fps must be positive"),
    ],
)
def test_bad_clips_are_reported_not_crashed(config, clip_file, tmp_path, overrides, message):
    values = {"file": clip_file, "start": START, "zone": "driveway"} | overrides
    with pytest.raises(VideoError, match=message):
        list(sample_clip(ClipSpec(**values), config.site, config.models.video, tmp_path))


def test_a_file_that_is_not_video_is_reported(config, tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    spec = ClipSpec(file=junk, start=START, zone="driveway")
    with pytest.raises(VideoError):
        list(sample_clip(spec, config.site, config.models.video, tmp_path / "frames"))


def write_manifest(tmp_path, text):
    path = tmp_path / "clips.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_manifest_lists_clips_in_time_order_with_paths_relative_to_it(tmp_path):
    path = write_manifest(
        tmp_path,
        "clips:\n"
        "  - {file: b.mp4, start: '2026-12-01T09:00:00', zone: driveway}\n"
        "  - {file: sub/a.mp4, start: '2026-12-01T08:00:00', zone: driveway, source: first}\n",
    )
    clips = load_manifest(path)
    assert [c.name for c in clips] == ["first", "b"]
    assert clips[0].file == (tmp_path / "sub" / "a.mp4").resolve()


@pytest.mark.parametrize(
    "text, message",
    [
        ("clips: []\n", "no clips"),
        ("clips:\n  - {file: a.mp4, zone: driveway}\n", "start"),
        (
            "clips:\n"
            "  - {file: a.mp4, start: '2026-12-01T08:00:00', zone: driveway}\n"
            "  - {file: a.mp4, start: '2026-12-01T09:00:00', zone: driveway}\n",
            "unique",
        ),
        ("clips: [oops\n", "clips.yaml"),
        (
            "clips:\n  - {file: a.mp4, start: '2026-12-01T08:00:00', zone: x, speed: 2}\n",
            "speed",
        ),
    ],
)
def test_a_bad_manifest_is_a_clear_error(tmp_path, text, message):
    with pytest.raises(VideoError, match=message):
        load_manifest(write_manifest(tmp_path, text))


# The analyzer --------------------------------------------------------------------------


def test_detector_counts_in_words():
    objects = [box(1), box(2), box(3, "person"), box(4, "truck")]
    assert summarise(objects) == "2 cars, 1 person, 1 truck"
    assert summarise([box(1, "person"), box(2, "person")]) == "2 people"
    assert summarise([]) == "nothing detected"


def test_an_object_is_reported_once_it_is_confirmed_then_only_now_and_then(images):
    frames = images(60, step=0.5)  # 30 seconds
    analyzer = make_analyzer([[box(7)]] * 60, confirm_frames=2, report_seconds=20)
    reported = [len(analyzer.analyze(frame)) for frame in frames]
    assert reported[0] == 0  # seen once: not yet confirmed
    assert reported[1] == 1  # confirmed on the second frame
    assert sum(reported[2:]) == 1  # the next report is 20 seconds later
    assert reported.index(1, 2) == 1 + 40  # 20 s at 2 frames per second


def test_a_flickering_detection_is_not_reported(images):
    frames = images(4)
    analyzer = make_analyzer([[box(9)], [], [], []], confirm_frames=2)
    assert sum(len(analyzer.analyze(frame)) for frame in frames) == 0


def test_the_type_and_colour_of_a_track_are_voted_over_its_frames(images):
    frames = images(5)
    script = [
        [box(1, "truck")], [box(1, "car")], [box(1, "truck")], [box(1, "truck")], [box(1, "car")]
    ]
    analyzer = make_analyzer(script)
    detections = [d for frame in frames for d in analyzer.analyze(frame)]
    assert {d.object_type for d in detections} == {"truck"}


def test_a_vehicle_that_stays_put_is_parked_and_a_person_never_is(images):
    frames = images(10, step=1)
    script = [[box(1, "car"), box(2, "person", x=400)]] * 10
    analyzer = make_analyzer(script, parked_seconds=3, report_seconds=1)
    actions = {}
    for frame in frames:
        for detection in analyzer.analyze(frame):
            actions[detection.object_type] = detection.action
    assert actions == {"car": "parked", "person": None}


def test_a_moving_vehicle_is_not_parked(images):
    frames = images(10, step=1)
    script = [[box(1, "car", x=100 + 60 * i)] for i in range(10)]
    analyzer = make_analyzer(script, parked_seconds=3, report_seconds=1)
    actions = {d.action for frame in frames for d in analyzer.analyze(frame)}
    assert actions == {None}


def test_every_frame_is_described_and_keyframes_get_the_caption(images):
    frames = images(6, step=3)
    captioner = FakeCaptioner()
    analyzer = make_analyzer([[box(1)]] * 6, captioner, confirm_frames=1)
    for frame in frames:
        analyzer.analyze(frame)
    descriptions = [frame.description for frame in frames]
    assert descriptions[0] == "A caption. Detector: 1 car."  # first sight is a keyframe
    assert descriptions[1] == "1 car"  # not a keyframe: the counts alone
    assert captioner.calls[0] == "1 car"  # the model is given the detector's counts
    assert analyzer.stats.captions == len(captioner.calls) < analyzer.stats.frames


def test_a_new_object_is_captioned_on_the_frame_that_first_reports_it(images):
    frames = images(3, step=1)
    analyzer = make_analyzer([[box(1)]] * 3, FakeCaptioner(), confirm_frames=2)
    reported = [analyzer.analyze(frame) for frame in frames]
    assert [len(r) for r in reported] == [0, 1, 0]
    assert frames[0].description == "1 car"  # not confirmed yet: no caption, no report
    assert frames[1].description.startswith("A caption.")  # the report and the caption agree


def test_a_report_between_keyframes_quotes_the_latest_caption_with_its_age(images):
    frames = images(5, step=1)
    analyzer = make_analyzer(
        [[box(1)]] * 5, FakeCaptioner(), confirm_frames=1, report_seconds=3
    )
    for frame in frames:
        analyzer.analyze(frame)
    assert frames[3].description == "A caption. Detector: 1 car. (caption from 3 s earlier)"
    assert frames[2].description == "1 car"  # no report on this frame, so nothing borrowed


def test_an_old_caption_is_not_borrowed(images):
    frames = images(3, step=30)
    analyzer = make_analyzer(
        [[box(1)]] * 3, FakeCaptioner(fail=False), confirm_frames=1, report_seconds=1,
        caption_reuse_seconds=10,
    )
    analyzer.analyze(frames[0])
    # Stop the gate captioning again so that only the borrowing rule is tested.
    analyzer._gate.decide = lambda *_: type("D", (), {"keyframe": False, "reason": ""})()
    analyzer.analyze(frames[1])
    assert frames[1].description == "1 car"


def test_a_failed_caption_keeps_the_detections_and_sets_a_warning(images):
    frame = images(1)[0]
    analyzer = make_analyzer([[box(1)]], FakeCaptioner(fail=True), confirm_frames=1)
    detections = analyzer.analyze(frame)
    assert len(detections) == 1
    assert "caption failed: model offline" in analyzer.warning
    assert frame.description == "1 car"
    assert analyzer.stats.caption_failures == 1


def test_the_warning_clears_on_the_next_frame(images):
    first, second = images(2, step=10)
    analyzer = make_analyzer([[box(1)], []], FakeCaptioner(fail=True), confirm_frames=1)
    analyzer.analyze(first)
    assert analyzer.warning
    analyzer.analyze(second)
    assert analyzer.warning is None


def test_a_new_clip_resets_the_tracker_and_forgets_tracks(images):
    tracker = FakeTracker([[box(1)]] * 4)
    analyzer = VideoAnalyzer(
        tracker,
        KeyframeGate(GateConfig(min_interval_seconds=5, max_interval_seconds=15,
                                movement_fraction=0.5)),
        confirm_frames=2,
    )
    for frame in images(2, source="a"):
        analyzer.analyze(frame)
    reported = [analyzer.analyze(frame) for frame in images(2, source="b", name="b")]
    assert tracker.resets == 2  # once for each clip
    assert [len(r) for r in reported] == [0, 1]  # track 1 of clip b starts from scratch
    assert reported[1][0].track_key == "b#1"


def test_a_frame_without_an_image_is_an_error_not_a_guess():
    analyzer = make_analyzer([[]])
    with pytest.raises(ValueError):
        analyzer.analyze(Frame(source="x", number=1, timestamp=START))
    with pytest.raises(FileNotFoundError):
        analyzer.analyze(Frame(source="x", number=2, timestamp=START, image_path="gone.jpg"))


# The pipeline with video ----------------------------------------------------------------


@pytest.fixture
def video_pipeline(db, config):
    def build(script, captioner=None, embedder=None, **settings):
        analyzer = make_analyzer(script, captioner, **settings)
        return Pipeline(db, config, analyzer, embedder), analyzer

    return build


def run(pipeline, config, frames, zone="driveway"):
    from drone_agent.ingest.telemetry import simulate_telemetry

    results = []
    for frame in frames:
        pipeline.ingest_telemetry(simulate_telemetry(config.site, frame.timestamp, zone))
        results.append(pipeline.process(frame))
    return results


def test_a_tracked_vehicle_at_night_raises_one_alert_however_long_it_stays(
    video_pipeline, config, images
):
    pipeline, _ = video_pipeline([[box(1, "truck")]] * 80, report_seconds=5)
    results = run(pipeline, config, images(80))  # 40 seconds in view, reported several times
    events = [e for r in results for e in r.events]
    assert len(events) >= 5
    assert [a.rule_id for r in results for a in r.alerts] == ["R3"]


def test_two_similar_cars_in_one_picture_stay_two_objects(video_pipeline, config, images, db):
    """Matching by colour would merge them and invent a repeat visit."""
    pipeline, _ = video_pipeline([[box(1), box(2, x=500)]] * 4)
    results = run(pipeline, config, images(4, start=datetime(2026, 12, 1, 12, 0, 0)))
    assert len(db.list_entities()) == 2
    assert "R4" not in [a.rule_id for r in results for a in r.alerts]


def test_the_same_track_in_later_frames_is_the_same_entity(video_pipeline, config, images, db):
    pipeline, _ = video_pipeline([[box(1)]] * 10, report_seconds=1)
    run(pipeline, config, images(10, start=datetime(2026, 12, 1, 12, 0, 0)))
    assert len(db.list_entities()) == 1
    assert db.query("SELECT count(*) FROM visits")[0][0] == 1


def test_a_new_track_is_a_new_object_even_in_the_same_place(video_pipeline, config, images, db):
    pipeline, _ = video_pipeline([[box(1)], [box(1)], [box(2)], [box(2)]])
    run(pipeline, config, images(4, start=datetime(2026, 12, 1, 12, 0, 0)))
    assert len(db.list_entities()) == 2


def test_a_video_vehicle_is_never_taken_for_the_residents_car(video_pipeline, config, images, db):
    """Trust is never inherited: a colour is not enough to be the registered Camry."""
    pipeline, _ = video_pipeline([[box(1)]] * 3)
    results = run(pipeline, config, images(3))
    assert all(e.known_as is None for e in db.list_entities())
    assert "R3" in [a.rule_id for r in results for a in r.alerts]


def test_a_person_at_the_gate_at_night_raises_the_intrusion_rule(video_pipeline, config, images):
    pipeline, _ = video_pipeline([[box(1, "person")]] * 3)
    results = run(pipeline, config, images(3), zone="main_gate")
    assert [a.rule_id for r in results for a in r.alerts] == ["R1"]


def test_the_caption_is_stored_and_searchable(video_pipeline, config, images, db):
    class Captioner:
        def caption(self, image, hint=""):
            return "A grey truck with an orange roof rack."

    pipeline, _ = video_pipeline([[box(1, "truck")]] * 3, Captioner())
    run(pipeline, config, images(3, start=datetime(2026, 12, 1, 12, 0, 0)))
    hits = search_events(db, EventQuery(text="orange"))
    assert hits and "orange roof rack" in hits[0].description


def test_a_caption_failure_is_recorded_and_the_frame_is_still_logged(
    video_pipeline, config, images, db
):
    pipeline, _ = video_pipeline([[box(1)]] * 3, FakeCaptioner(fail=True))
    results = run(pipeline, config, images(3, start=datetime(2026, 12, 1, 12, 0, 0)))
    assert any("caption failed" in (r.analysis_error or "") for r in results)
    assert sum(len(r.events) for r in results) == 1
    errors = db.query("SELECT analysis_error FROM frames WHERE analysis_error IS NOT NULL")
    assert errors


def test_a_detector_crash_is_recorded_and_safety_rules_still_run(db, config, images):
    class Broken:
        def track(self, image):
            raise RuntimeError("CUDA out of memory")

        def reset(self):
            pass

    from drone_agent.ingest.telemetry import simulate_telemetry

    gate = KeyframeGate(
        GateConfig(min_interval_seconds=5, max_interval_seconds=15, movement_fraction=0.5)
    )
    pipeline = Pipeline(db, config, VideoAnalyzer(Broken(), gate))
    frame = images(1)[0]
    pipeline.ingest_telemetry(
        simulate_telemetry(config.site, frame.timestamp, "driveway", battery_pct=8)
    )
    result = pipeline.process(frame)
    assert "CUDA out of memory" in result.analysis_error
    assert "R5-battery-critical" in rule_ids(result)


# Image vectors and visual search ----------------------------------------------------------


def test_every_frame_gets_a_vector_and_search_finds_the_right_one(
    video_pipeline, config, images, db
):
    truck_frames = images(2, source="a", name="truck", start=datetime(2026, 12, 1, 8, 0, 0))
    person_frames = images(2, source="b", name="person", start=datetime(2026, 12, 1, 9, 0, 0))
    pipeline, _ = video_pipeline([[]] * 4, embedder=FakeEmbedder())
    run(pipeline, config, [*truck_frames, *person_frames])
    assert frames_embedded(db, "fake") == 4

    embedder = FakeEmbedder()
    hits = search_visual(db, embedder.embed_text("a person"), "fake", limit=2)
    assert [h.frame_id for h in hits][0] in (3, 4)
    assert hits[0].score > hits[-1].score


def test_neighbouring_frames_do_not_fill_the_results(db, config):
    """Without a time gap the best three results would all be the same moment."""
    embedder = FakeEmbedder()
    base = datetime(2026, 12, 1, 8, 0, 0)
    moments = [base, base + timedelta(seconds=1), base + timedelta(seconds=2),
               base + timedelta(minutes=5)]
    for number, moment in enumerate(moments, start=1):
        db.add_frame(Frame(source="s", number=number, timestamp=moment, description="truck"),
                     None, False)
        db.add_embedding(number, "fake", embedder.embed_text("truck").tobytes())
    hits = search_visual(db, embedder.embed_text("truck"), "fake", limit=3, min_gap_seconds=5)
    # Three near-identical frames count as one moment; the later scene is the second hit.
    assert len(hits) == 2
    assert hits[1].timestamp == base + timedelta(minutes=5) or hits[0].timestamp == moments[3]


def test_visual_search_respects_the_time_window(db):
    embedder = FakeEmbedder()
    for number, hour in enumerate((8, 14, 22), start=1):
        db.add_frame(Frame(source="s", number=number,
                           timestamp=datetime(2026, 12, 1, hour, 0, 0), description="x"),
                     None, False)
        db.add_embedding(number, "fake", embedder.embed_text("truck").tobytes())
    hits = search_visual(db, embedder.embed_text("truck"), "fake", start=time(13), end=time(15))
    assert [h.frame_id for h in hits] == [2]


def test_search_with_nothing_indexed_is_empty_not_an_error(db):
    assert search_visual(db, FakeEmbedder().embed_text("x"), "fake") == []
    assert frames_embedded(db, "fake") == 0


def test_a_failing_embedder_loses_only_the_visual_search(video_pipeline, config, images, db):
    class Broken(FakeEmbedder):
        def embed_file(self, path):
            raise OSError("cannot read image")

    pipeline, _ = video_pipeline([[box(1)]] * 3, embedder=Broken())
    results = run(pipeline, config, images(3, start=datetime(2026, 12, 1, 12, 0, 0)))
    assert all(not r.duplicate for r in results)
    assert frames_embedded(db, "fake") == 0
    assert sum(len(r.events) for r in results) == 1


# Caption search -----------------------------------------------------------------------------


def add_captioned(db, number, seconds, text, zone=None):
    from drone_agent.ingest.telemetry import simulate_telemetry
    from drone_agent.config import load_config

    moment = datetime(2026, 12, 1, 17, 30, 0) + timedelta(seconds=seconds)
    telemetry = simulate_telemetry(load_config().site, moment, zone) if zone else None
    return db.add_frame(
        Frame(source="s", number=number, timestamp=moment, description=text,
              image_path=f"s/{number}.jpg"),
        telemetry,
        False,
    )


def test_caption_search_needs_every_word_and_finds_frames_without_events(db):
    from drone_agent.index.search import search_frame_text

    a = add_captioned(db, 1, 0, "A person in a red jacket walks near parked cars.")
    add_captioned(db, 2, 60, "A person in a blue jacket stands by a car.")
    add_captioned(db, 3, 120, "Nothing detected")
    assert [h.frame_id for h in search_frame_text(db, "red jacket")] == [a]
    assert {h.frame_id for h in search_frame_text(db, "jacket")} == {1, 2}
    assert search_frame_text(db, "green jacket") == []


def test_caption_search_text_cannot_inject_query_syntax(db):
    from drone_agent.index.search import search_frame_text

    add_captioned(db, 1, 0, "A red car.")
    for hostile in ('red" OR "', "red*", "NEAR(red car)", "'; DROP TABLE frames; --", "", "  "):
        search_frame_text(db, hostile)  # must not raise
    assert db.query("SELECT count(*) FROM frames")[0][0] == 1


def test_caption_search_skips_near_duplicate_neighbours(db):
    from drone_agent.index.search import search_frame_text

    for number in range(4):
        add_captioned(db, number + 1, number, "A grey truck with an orange roof rack.")
    add_captioned(db, 5, 300, "A grey truck with an orange roof rack.")
    hits = search_frame_text(db, "orange rack", limit=5)
    assert len(hits) == 2  # the first four are one moment, the fifth is another


def test_caption_search_respects_the_time_window(db):
    from drone_agent.index.search import search_frame_text

    add_captioned(db, 1, 0, "A red car.")
    add_captioned(db, 2, 4000, "A red car.")  # about 18:36
    hits = search_frame_text(db, "red", start=time(18), end=time(19))
    assert [h.frame_id for h in hits] == [2]


def test_the_caption_tool_exists_only_when_there_are_video_frames(db, config):
    pytest.importorskip("langchain_core")
    from drone_agent.agent.tools import build_tools

    assert "search_captions" not in {t.name for t in build_tools(db, config)}
    add_captioned(db, 1, 0, "A person in a red jacket walks near parked cars.", zone="driveway")
    tools = {t.name: t for t in build_tools(db, config)}
    text = tools["search_captions"].invoke({"words": "red jacket"})
    assert "[F1]" in text and "red jacket" in text
    assert "no frame to cite" in tools["search_captions"].invoke({"words": "purple"}).lower()
    assert "Invalid argument" in tools["search_captions"].invoke({"words": "x", "limit": 0})


# Configuration and the agent tool ---------------------------------------------------------


def test_the_video_settings_load_and_paths_resolve():
    video = load_config().models.video
    assert video.detector.classes["person"] == "person"
    assert video.model_path("x.pt").name == "x.pt"
    assert "~" not in str(video.model_path("x.pt"))
    assert video.frames_path().is_absolute()


def test_the_appearance_tool_is_offered_only_with_an_embedder(db, config):
    pytest.importorskip("langchain_core")
    from drone_agent.agent.tools import build_tools

    assert "search_by_appearance" not in {t.name for t in build_tools(db, config)}
    assert "search_by_appearance" in {t.name for t in build_tools(db, config, FakeEmbedder())}


def test_the_appearance_tool_cites_frames_and_says_scores_are_relative(db, config):
    pytest.importorskip("langchain_core")
    from drone_agent.agent.tools import build_tools

    embedder = FakeEmbedder()
    db.add_frame(Frame(source="s", number=1, timestamp=datetime(2026, 12, 1, 8, 0, 0),
                       description="A grey truck."), None, False)
    db.add_embedding(1, "fake", embedder.embed_text("truck").tobytes())
    tool = {t.name: t for t in build_tools(db, config, embedder)}["search_by_appearance"]
    text = tool.invoke({"description": "a truck"})
    assert "[F1]" in text and "only the order" in text and "A grey truck." in text
    assert "Invalid argument" in tool.invoke({"description": "  "})
    assert "Invalid argument" in tool.invoke({"description": "truck", "limit": 99})
    assert "no frame to cite" in tool.invoke({"description": "x", "date": "2020-01-01"}).lower()


def test_event_results_start_with_a_count_made_by_code(feed, db, config):
    pytest.importorskip("langchain_core")
    from drone_agent.agent.tools import build_tools

    feed("2026-12-01T12:00:00", "Two cars at driveway and a truck")
    tool = {t.name: t for t in build_tools(db, config)}["search_events"]
    first_line = tool.invoke({"object_type": "vehicle"}).splitlines()[0]
    assert first_line.startswith("Counted by code: 3 events, 3 distinct objects")
    assert "2 car" in first_line and "1 truck" in first_line


# Re-identification by the look of a vehicle's crop -------------------------------------------


class ColourEmbedder:
    """The colour of the crop's centre, as a unit vector: the same colour is the same look."""

    name = "colour"

    def embed_array(self, crop):
        vector = crop[crop.shape[0] // 2, crop.shape[1] // 2].astype(np.float32) + 1.0
        return vector / np.linalg.norm(vector)


RED, BLUE = (0, 0, 220), (220, 0, 0)


def painted(tmp_path, source, scenes, start=START):
    """One frame per scene; a scene is a list of (x, colour): a 100 px patch at that x."""
    frames = []
    for number, scene in enumerate(scenes, start=1):
        picture = np.zeros((400, 600, 3), np.uint8)
        for x, colour in scene:
            picture[100:200, x : x + 100] = colour
        path = tmp_path / f"{source}-{number}.jpg"
        cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, 100])
        frames.append(
            Frame(source=source, number=number, timestamp=start + timedelta(seconds=number),
                  image_path=str(path))
        )
    return frames


def reid_analyzer(script, threshold=0.95, embedder=None):
    return make_analyzer(
        script, confirm_frames=1, report_seconds=1000,
        embedder=embedder or ColourEmbedder(), reid_threshold=threshold,
    )


def keys(analyzer, frames):
    return [[d.track_key for d in analyzer.analyze(frame)] for frame in frames]


def test_a_vehicle_that_lost_its_track_is_recognised_by_its_look(tmp_path):
    frames = painted(tmp_path, "clip", [[(100, RED)], [(100, RED)], [], [(100, RED)]])
    analyzer = reid_analyzer([[box(1)], [box(1)], [], [box(2)]])
    reported = keys(analyzer, frames)
    assert reported[0] == ["clip#1"]
    assert reported[3] == ["clip#1"]  # track 2 is the same vehicle as track 1
    assert analyzer.stats.reidentified == 1


def test_a_vehicle_of_another_look_stays_a_new_object(tmp_path):
    frames = painted(tmp_path, "clip", [[(100, RED)], [], [(100, BLUE)]])
    analyzer = reid_analyzer([[box(1)], [], [box(2)]])
    assert keys(analyzer, frames) == [["clip#1"], [], ["clip#2"]]


def test_two_similar_vehicles_in_one_picture_are_not_merged(tmp_path):
    frames = painted(tmp_path, "clip", [[(100, RED), (250, RED)]])
    analyzer = reid_analyzer([[box(1), box(2, x=250)]])
    assert sorted(keys(analyzer, frames)[0]) == ["clip#1", "clip#2"]
    assert analyzer.stats.reidentified == 0


def test_a_vehicle_still_in_view_is_not_taken_over_by_a_newcomer(tmp_path):
    """Track 1 stays; a similar track 2 appears later beside it: two vehicles."""
    scenes = [[(100, RED)], [(100, RED)], [(100, RED), (250, RED)]]
    analyzer = reid_analyzer([[box(1)], [box(1)], [box(1), box(2, x=250)]])
    reported = keys(analyzer, painted(tmp_path, "clip", scenes))
    assert reported[2] == ["clip#2"]  # track 1 is not due for another report; 2 is new


def test_the_same_vehicle_is_recognised_in_a_later_clip(tmp_path):
    first = painted(tmp_path, "a", [[(100, RED)], [(100, RED)]])
    second = painted(tmp_path, "b", [[(100, RED)], [(100, RED)]], start=START + timedelta(hours=1))
    analyzer = reid_analyzer([[box(7)], [box(7)], [box(3)], [box(3)]])
    assert keys(analyzer, [*first, *second]) == [["a#7"], [], ["a#7"], []]


def test_without_a_threshold_nothing_is_matched(tmp_path):
    frames = painted(tmp_path, "clip", [[(100, RED)], [], [(100, RED)]])
    analyzer = make_analyzer([[box(1)], [], [box(2)]], confirm_frames=1)
    assert keys(analyzer, frames) == [["clip#1"], [], ["clip#2"]]


def test_people_are_never_matched_by_look(tmp_path):
    frames = painted(tmp_path, "clip", [[(100, RED)], [], [(100, RED)]])
    analyzer = reid_analyzer([[box(1, "person")], [], [box(2, "person")]])
    assert keys(analyzer, frames) == [["clip#1"], [], ["clip#2"]]
    assert analyzer.stats.reidentified == 0


def test_a_rematched_vehicle_is_one_entity_and_one_alert(db, config, tmp_path):
    """The point of it: one parked vehicle, one object, one alert."""
    from drone_agent.ingest.telemetry import simulate_telemetry

    scenes = [[(100, RED)], [(100, RED)], [], [(100, RED)], [(100, RED)], [], [(100, RED)]]
    frames = painted(tmp_path, "clip", scenes)
    script = [[box(1)], [box(1)], [], [box(2)], [box(2)], [], [box(3)]]
    pipeline = Pipeline(db, config, reid_analyzer(script))
    alerts = []
    for frame in frames:
        pipeline.ingest_telemetry(simulate_telemetry(config.site, frame.timestamp, "driveway"))
        alerts += pipeline.process(frame).alerts
    assert len(db.list_entities()) == 1
    assert [a.rule_id for a in alerts] == ["R3"]


# The in-memory vector cache ------------------------------------------------------------------


def add_vector(db, number, text, seconds=0):
    embedder = FakeEmbedder()
    frame_id = db.add_frame(
        Frame(source="s", number=number, timestamp=datetime(2026, 12, 1, 8, 0, 0)
              + timedelta(seconds=seconds), description=text),
        None, False,
    )
    db.add_embedding(frame_id, "fake", embedder.embed_text(text).tobytes())
    return frame_id


def test_vectors_added_after_a_search_are_found_by_the_next(db):
    embedder = FakeEmbedder()
    add_vector(db, 1, "a truck", seconds=0)
    first = search_visual(db, embedder.embed_text("a person"), "fake")
    assert [h.frame_id for h in first] == [1]
    later = add_vector(db, 2, "a person", seconds=60)
    second = search_visual(db, embedder.embed_text("a person"), "fake")
    assert second[0].frame_id == later


def test_the_cache_is_read_once_not_on_every_search(db):
    embedder = FakeEmbedder()
    for number in range(5):
        add_vector(db, number + 1, "a truck", seconds=number * 60)
    search_visual(db, embedder.embed_text("truck"), "fake")
    statements = []
    db.connection.set_trace_callback(statements.append)
    search_visual(db, embedder.embed_text("truck"), "fake")
    db.connection.set_trace_callback(None)
    # The second search asks only for vectors newer than the cache holds, and gets none.
    reads = [s for s in statements if "FROM frame_embeddings" in s]
    assert len(reads) == 1 and "frame_id >" in reads[0]


def test_clearing_the_index_clears_the_cache(db):
    embedder = FakeEmbedder()
    add_vector(db, 1, "a truck")
    search_visual(db, embedder.embed_text("truck"), "fake")
    db.clear()
    assert search_visual(db, embedder.embed_text("truck"), "fake") == []
    add_vector(db, 1, "a person")  # the same frame id as before, a different vector
    hit = search_visual(db, embedder.embed_text("person"), "fake")[0]
    assert hit.score > 0.99


def test_a_hit_reads_the_description_as_it_is_now(db):
    """The description is written after the vector, so it must not be cached with it."""
    embedder = FakeEmbedder()
    frame_id = add_vector(db, 1, "a truck")
    search_visual(db, embedder.embed_text("truck"), "fake")
    db.set_description(frame_id, "A caption written later.")
    assert search_visual(db, embedder.embed_text("truck"), "fake")[0].description == (
        "A caption written later."
    )


# Caption search falls back to any word; empty colour searches point to the captions -----------


def test_any_word_search_finds_a_caption_that_words_things_differently(db):
    from drone_agent.index.search import search_frame_text

    add_captioned(db, 1, 0, "A person is stepping out of the driver's side door of a sedan.")
    assert search_frame_text(db, "person stepping out of a car") == []  # no caption has "car"
    hits = search_frame_text(db, "person stepping out of a car", any_word=True)
    assert [h.frame_id for h in hits] == [1]


def test_any_word_search_ranks_frames_with_more_of_the_words_first(db):
    from drone_agent.index.search import search_frame_text

    add_captioned(db, 1, 0, "A red car.")
    best = add_captioned(db, 2, 60, "A person stepping out of a sedan.")
    add_captioned(db, 3, 120, "A person walking.")
    hits = search_frame_text(db, "person stepping sedan", any_word=True)
    assert hits[0].frame_id == best


def test_any_word_search_ignores_small_words(db):
    from drone_agent.index.search import search_frame_text

    add_captioned(db, 1, 0, "The car is in a lot.")
    assert search_frame_text(db, "of the in a", any_word=True) == []


def test_the_caption_tool_says_when_it_had_to_use_some_of_the_words(db, config):
    pytest.importorskip("langchain_core")
    from drone_agent.agent.tools import build_tools

    add_captioned(db, 1, 0, "A person is stepping out of the driver's side door.", zone="driveway")
    tools = {t.name: t for t in build_tools(db, config)}
    text = tools["search_captions"].invoke({"words": "person stepping out of a car"})
    assert "No caption has all the words" in text and "[F1]" in text


def test_an_empty_colour_search_on_video_points_to_the_captions(db, config):
    pytest.importorskip("langchain_core")
    from drone_agent.agent.tools import build_tools

    add_captioned(db, 1, 0, "A white pickup truck.", zone="driveway")
    tools = {t.name: t for t in build_tools(db, config)}
    text = tools["search_events"].invoke({"object_type": "truck", "colour": "white"})
    assert "search_captions" in text and "no frame to cite" in text.lower()
    assert "search_captions" not in tools["search_events"].invoke({"object_type": "truck"})
