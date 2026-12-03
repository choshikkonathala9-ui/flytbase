"""Command line interface. Run ``python -m drone_agent --help``."""

import argparse
import sys
import time as clock_time
from datetime import date, time
from typing import TYPE_CHECKING

from drone_agent.config import DEFAULT_CONFIG_DIR, Config, load_config
from drone_agent.context.facts import recorded_days
from drone_agent.index.database import Database
from drone_agent.index.search import (
    OBJECT_LOOKUP,
    EventHit,
    EventQuery,
    expand_object_type,
    parse_query,
    search_events,
)
from drone_agent.ingest.text_log import load_scenario
from drone_agent.ingest.video import VideoError
from drone_agent.models import Alert, Recommendation, Severity
from drone_agent.phrasing import describe
from drone_agent.pipeline import FrameResult, Pipeline
from drone_agent.vocabulary import COLOURS

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from drone_agent.agent.analyst import Answer

DEFAULT_DB = DEFAULT_CONFIG_DIR.parent / "data" / "drone.db"
VIDEO_MODULES = {"cv2", "numpy", "torch", "ultralytics", "sentence_transformers", "PIL"}


def format_alert(alert: Alert) -> str:
    return (
        f"ALERT  [{alert.severity.name}] {alert.message}  ({alert.rule_id})\n"
        f"       -> {alert.recommendation}"
    )


def format_recommendation(recommendation: Recommendation) -> str:
    actions = ", ".join(action.replace("_", " ") for action in recommendation.actions)
    lines = [
        f"ADVICE ({recommendation.source}) {recommendation.assessment}",
        f"       actions: {actions}",
    ]
    lines += [f"       guard: {change}" for change in recommendation.adjustments]
    return "\n".join(lines)


def print_answer(answer: "Answer") -> None:
    print(answer.text)
    if answer.error:
        print(f"  error: {answer.error}", file=sys.stderr)
        return
    lookups = "; ".join(
        f"{call['name']}({', '.join(f'{k}={v}' for k, v in call['args'].items() if v)})"
        for call in answer.tool_calls
    )
    print(f"  [{lookups or 'no new lookup'}; {answer.seconds:.1f}s]")
    if answer.unverified:
        frames = ", ".join(f"F{number}" for number in answer.unverified)
        print(f"  WARNING: cites frames it did not retrieve: {frames}")


def language_model(config: Config) -> "BaseChatModel":
    # Imported here so that the text pipeline runs without the agent libraries.
    from drone_agent.agent.llm import build_chat_model

    return build_chat_model(config.models.language_model)


def print_outcome(result: FrameResult) -> None:
    if result.late:
        print("NOTE   frame arrived out of order")
    if result.analysis_error:
        print(f"ERROR  analysis failed: {result.analysis_error}")
    for event in result.events:
        print(f"LOG    {event.message}")
    for alert in result.alerts:
        print(format_alert(alert))


def print_result(result: FrameResult) -> None:
    frame = result.frame
    heading = f"[{frame.timestamp:%Y-%m-%d %H:%M}] frame {frame.number}: {frame.description}"
    if result.duplicate:
        print(f"{heading}\nSKIP   already indexed")
        return
    print(heading)
    print_outcome(result)


def visual_search(config: Config, db: Database):
    """The image-text model, if frames with image vectors are stored and it can be loaded."""
    if not db.query("SELECT 1 FROM frame_embeddings LIMIT 1"):
        return None
    from drone_agent.perception.factory import build_embedder

    try:
        return build_embedder(config)
    except (ImportError, FileNotFoundError) as error:
        print(f"WARN   visual search is off: {error}", file=sys.stderr)
        return None


def print_hits(hits: list[EventHit]) -> None:
    for hit in hits:
        reference = f"[F{hit.frame_id}]"
        print(f"{hit.timestamp:%Y-%m-%d %H:%M}  {reference:<7} {hit.message}")
    print(f"{len(hits)} event(s)")


def command_run(args: argparse.Namespace, config: Config, db: Database) -> int:
    scenario = load_scenario(args.scenario, config.site)
    for warning in scenario.warnings:
        print(f"WARN   {warning}", file=sys.stderr)
    if args.reset:
        db.clear()
    pipeline = Pipeline(db, config)
    advisor = None
    if args.advise:
        from drone_agent.agent.advisor import Advisor

        advisor = Advisor(db, config, None if args.offline else language_model(config))
    totals = {"frames": 0, "events": 0, "alerts": 0}
    for record in scenario.records:
        if record.telemetry:
            pipeline.ingest_telemetry(record.telemetry)
        result = pipeline.process(record.frame)
        print_result(result)
        if advisor:
            # Alerts are printed first: advice must never delay them.
            sys.stdout.flush()
            for alert in result.alerts:
                print(format_recommendation(advisor.advise(alert)))
        print()
        if not result.duplicate:
            totals["frames"] += 1
            totals["events"] += len(result.events)
            totals["alerts"] += len(result.alerts)
        if args.delay:
            clock_time.sleep(args.delay)
    print(
        f"Indexed {totals['frames']} frames, {totals['events']} events, "
        f"{totals['alerts']} alerts -> {args.db}"
    )
    return 0


def command_video(args: argparse.Namespace, config: Config, db: Database) -> int:
    from drone_agent.ingest.video import load_manifest, sample_clip
    from drone_agent.perception.factory import build_embedder, build_video_analyzer

    clips = load_manifest(args.manifest)
    if args.reset:
        db.clear()
    embedder = None if args.no_embed else build_embedder(config)
    analyzer = build_video_analyzer(
        config, captions=not args.no_caption, embedder=embedder, reid_threshold=args.reid
    )
    pipeline = Pipeline(db, config, analyzer, embedder, remember=not args.no_memory)

    totals = {"frames": 0, "events": 0, "alerts": 0}
    video_seconds = 0.0
    started = clock_time.perf_counter()
    for clip in clips:
        print(f"== {clip.name}: {clip.file.name}, from {clip.start:%H:%M:%S} at {clip.zone}")
        first = last = None
        for record in sample_clip(clip, config.site, config.models.video):
            pipeline.ingest_telemetry(record.telemetry)
            result = pipeline.process(record.frame)
            first = first or record.frame.timestamp
            last = record.frame.timestamp
            if result.duplicate:
                continue
            totals["frames"] += 1
            totals["events"] += len(result.events)
            totals["alerts"] += len(result.alerts)
            if result.events or result.alerts or result.analysis_error:
                stamp = f"{record.frame.timestamp:%H:%M:%S}"
                print(f"[{stamp}] F{result.frame_id}: {record.frame.description}")
                print_outcome(result)
                sys.stdout.flush()
        if first and last:
            video_seconds += (last - first).total_seconds()

    wall = clock_time.perf_counter() - started
    stats = analyzer.stats
    print(
        f"\nIndexed {totals['frames']} frames, {totals['events']} events, "
        f"{totals['alerts']} alerts -> {args.db}"
    )
    if stats.frames:
        reasons = ", ".join(f"{n} {why}" for why, n in stats.reasons.most_common())
        print(
            f"Detector on every frame ({stats.detector_seconds / stats.frames * 1000:.0f} ms "
            f"each); vision model on {stats.keyframes} keyframes "
            f"({stats.captions} captions, {stats.caption_failures} failed"
            f"{f', {stats.caption_seconds / stats.captions:.1f} s each' if stats.captions else ''})."
        )
        if reasons:
            print(f"Keyframes: {reasons}.")
        if stats.reidentified:
            print(f"{stats.reidentified} new vehicle track(s) matched to an earlier vehicle.")
        print(f"{video_seconds:.0f} s of video in {wall:.0f} s of work.")
    return 0


def command_find(args: argparse.Namespace, config: Config, db: Database) -> int:
    from drone_agent.index.visual import search_visual
    from drone_agent.perception.factory import build_embedder

    embedder = build_embedder(config)
    hits = search_visual(
        db, embedder.embed_text(args.text), embedder.name, args.limit,
        args.date, args.start, args.end,
    )
    for hit in hits:
        reference = f"[F{hit.frame_id}]"
        print(
            f"{hit.score:.3f}  {reference:<7} {hit.timestamp:%Y-%m-%d %H:%M:%S}  "
            f"{config.site.zone_name(hit.zone)}: {hit.description}"
        )
        if hit.image_path:
            print(f"         {hit.image_path}")
    print(f"{len(hits)} frame(s); only the order of scores is meaningful")
    return 0


def command_search(args: argparse.Namespace, config: Config, db: Database) -> int:
    zone = object_type = colour = None
    if args.zone:
        found = config.site.zone_by_alias(args.zone)
        if not found:
            print(f"unknown zone: {args.zone}", file=sys.stderr)
            return 2
        zone = found.id
    if args.object:
        object_type = OBJECT_LOOKUP.get(args.object.lower())
        if not object_type:
            print(f"unknown object: {args.object}", file=sys.stderr)
            return 2
    if args.colour:
        colour = COLOURS.get(args.colour.lower())
        if not colour:
            print(f"unknown colour: {args.colour}", file=sys.stderr)
            return 2
    query = EventQuery(
        object_types=expand_object_type(object_type) if object_type else (),
        colour=colour,
        zone=zone,
        on_date=args.date,
        start_time=args.start,
        end_time=args.end,
        text=args.text,
    )
    print_hits(search_events(db, query))
    return 0


def command_query(args: argparse.Namespace, config: Config, db: Database) -> int:
    latest = db.latest_timestamp()
    try:
        query = parse_query(args.request, config.site, latest.date() if latest else None)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print_hits(search_events(db, query))
    return 0


def command_alerts(args: argparse.Namespace, config: Config, db: Database) -> int:
    alerts = db.list_alerts(Severity[args.min_severity.upper()])
    for alert in alerts:
        print(f"{alert.timestamp:%Y-%m-%d} {format_alert(alert)}")
        if recommendation := db.get_recommendation(alert.id):
            print(format_recommendation(recommendation))
    print(f"{len(alerts)} alert(s)")
    return 0


def command_advise(args: argparse.Namespace, config: Config, db: Database) -> int:
    from drone_agent.agent.advisor import Advisor

    advisor = Advisor(db, config, None if args.offline else language_model(config))
    alerts = db.list_alerts(Severity[args.min_severity.upper()])
    alerts.sort(key=lambda a: (-a.severity, a.timestamp))  # most urgent first
    for alert in alerts:
        stored = db.get_recommendation(alert.id)
        # Playbook fallbacks are retried once a model is available.
        if stored is None or args.refresh or (stored.source == "playbook" and not args.offline):
            stored = advisor.advise(alert)
        print(f"{alert.timestamp:%Y-%m-%d} {format_alert(alert)}")
        print(format_recommendation(stored), flush=True)
    print(f"{len(alerts)} alert(s)")
    return 0


def command_summary(args: argparse.Namespace, config: Config, db: Database) -> int:
    from drone_agent.agent.summaries import Summariser

    summariser = Summariser(db, config, None if args.offline else language_model(config))
    days = recorded_days(db)
    if args.all or not days:
        summary = summariser.everything()
    else:
        summary = summariser.day(args.date or days[-1])
    print(summary.headline)
    print(f"  counted {summary.alerts}")
    for section in summary.sections:
        print(f"  {section.title}: {section.text}")
    written = "the model" if summary.source == "agent" else "record counts"
    print(f"[written from {written}; {summariser.model_calls} model call(s)]")
    return 0


def command_ask(args: argparse.Namespace, config: Config, db: Database) -> int:
    from drone_agent.agent.analyst import SecurityAnalyst

    analyst = SecurityAnalyst(db, config, language_model(config), visual_search(config, db))
    answer = analyst.ask(args.question)
    print_answer(answer)
    return 1 if answer.error else 0


def command_chat(args: argparse.Namespace, config: Config, db: Database) -> int:
    from drone_agent.agent.analyst import SecurityAnalyst

    analyst = SecurityAnalyst(db, config, language_model(config), visual_search(config, db))
    print("Ask about the records. 'reset' forgets the conversation; 'exit' leaves.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if question.lower() in ("exit", "quit"):
            return 0
        if question.lower() == "reset":
            analyst.reset()
            print("Conversation cleared.")
        elif question:
            print_answer(analyst.ask(question))


def command_entities(args: argparse.Namespace, config: Config, db: Database) -> int:
    entities = db.list_entities()
    for entity in entities:
        name = describe(entity)
        known = f" ({entity.known_as})" if entity.known_as else ""
        visits = db.query("SELECT count(*) FROM visits WHERE entity_id = ?", (entity.id,))[0][0]
        history = f", {visits} visit(s)" if visits else ""
        print(
            f"#{entity.id:<3} {name}{known}: {entity.first_seen:%m-%d %H:%M} to "
            f"{entity.last_seen:%m-%d %H:%M}, last at "
            f"{config.site.zone_name(entity.last_zone)}{history}"
        )
    print(f"{len(entities)} entities")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="drone_agent", description="Drone security analyst")
    parser.add_argument("--db", default=DEFAULT_DB, help="index file (default: data/drone.db)")
    parser.add_argument("--config", default=DEFAULT_CONFIG_DIR, help="configuration folder")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="process a text scenario")
    run.add_argument("scenario")
    run.add_argument("--reset", action="store_true", help="clear the index first")
    run.add_argument("--delay", type=float, default=0, help="seconds between frames")
    run.add_argument("--advise", action="store_true", help="recommend actions per alert")
    run.add_argument("--offline", action="store_true", help="advise from the playbook only")
    run.set_defaults(handler=command_run)

    video = commands.add_parser("video", help="process video clips listed in a manifest")
    video.add_argument("manifest", help="YAML file listing clips (see ingest/video.py)")
    video.add_argument("--reset", action="store_true", help="clear the index first")
    video.add_argument("--no-caption", action="store_true", help="detector only, no vision model")
    video.add_argument("--no-embed", action="store_true", help="skip image vectors")
    video.add_argument(
        "--no-memory", action="store_true",
        help="experiment: treat every sighting as a new object",
    )
    video.add_argument(
        "--reid", type=float, metavar="THRESHOLD",
        help="match a new vehicle track to an earlier vehicle if its crop looks this similar (0 to 1)",
    )
    video.set_defaults(handler=command_video)

    find = commands.add_parser("find", help="find frames that look like a description")
    find.add_argument("text", help='e.g. "a white van near the gate"')
    find.add_argument("--limit", type=int, default=5)
    find.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD")
    find.add_argument("--from", dest="start", type=time.fromisoformat, help="HH:MM")
    find.add_argument("--to", dest="end", type=time.fromisoformat, help="HH:MM")
    find.set_defaults(handler=command_find)

    ask = commands.add_parser("ask", help="ask one question about the records")
    ask.add_argument("question")
    ask.set_defaults(handler=command_ask)

    chat = commands.add_parser("chat", help="ask questions and follow-ups")
    chat.set_defaults(handler=command_chat)

    summary = commands.add_parser("summary", help="one-sentence summary")
    scope = summary.add_mutually_exclusive_group()
    scope.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD (default: latest)")
    scope.add_argument("--all", action="store_true", help="the whole record")
    summary.add_argument("--offline", action="store_true", help="counts only, no model")
    summary.set_defaults(handler=command_summary)

    advise = commands.add_parser("advise", help="recommend actions for stored alerts")
    advise.add_argument(
        "--min-severity", default="medium", choices=[s.name.lower() for s in Severity]
    )
    advise.add_argument("--refresh", action="store_true", help="redo stored recommendations")
    advise.add_argument("--offline", action="store_true", help="playbook only, no model")
    advise.set_defaults(handler=command_advise)

    search = commands.add_parser("search", help="search events with filters")
    search.add_argument("--object", help="truck, car, vehicle, person, ...")
    search.add_argument("--colour")
    search.add_argument("--zone")
    search.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD")
    search.add_argument("--from", dest="start", type=time.fromisoformat, help="HH:MM")
    search.add_argument("--to", dest="end", type=time.fromisoformat, help="HH:MM")
    search.add_argument("--text", help="words in the frame description")
    search.set_defaults(handler=command_search)

    query = commands.add_parser("query", help='e.g. "show all truck events"')
    query.add_argument("request")
    query.set_defaults(handler=command_query)

    alerts = commands.add_parser("alerts", help="list stored alerts")
    alerts.add_argument(
        "--min-severity", default="info", choices=[s.name.lower() for s in Severity]
    )
    alerts.set_defaults(handler=command_alerts)

    entities = commands.add_parser("entities", help="list remembered objects")
    entities.set_defaults(handler=command_entities)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        with Database(args.db) as db:
            return args.handler(args, config, db)
    except VideoError as error:
        print(f"video: {error}", file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(f"file not found: {error.filename or error}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as error:
        name = (error.name or "").split(".")[0]
        if name.startswith("lang") or name == "ollama":
            print('agent libraries missing: pip install -e ".[agent]"', file=sys.stderr)
        elif name in VIDEO_MODULES:
            print('video libraries missing: pip install -e ".[video]"', file=sys.stderr)
        else:
            raise
        return 2
