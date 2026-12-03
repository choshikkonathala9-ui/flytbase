"""Read-only tools the agent uses to look at the index.

A small model passes loose arguments ("trucks", "the gate", "today"), so each tool cleans them
up, and a bad value gets a reply listing the accepted ones instead of an error. Results are
capped to fit the context window.
"""

import functools
import re
import threading
from collections.abc import Callable
from datetime import date, time, timedelta

from langchain_core.tools import BaseTool, tool

from drone_agent.config import Config
from drone_agent.context import facts
from drone_agent.index.database import Database
from drone_agent.index.search import (
    OBJECT_LOOKUP,
    EventQuery,
    expand_object_type,
    search_frame_text,
)
from drone_agent.models import Severity
from drone_agent.perception import ImageEmbedder
from drone_agent.vocabulary import COLOURS, MAKE_MODELS

EMPTY_VALUES = {"", "any", "all", "none", "null"}


class BadArgument(ValueError):
    pass


def build_tools(
    db: Database, config: Config, embedder: ImageEmbedder | None = None
) -> list[BaseTool]:
    lock = threading.Lock()
    limit = config.models.agent.tool_result_chars

    def given(value: str) -> str:
        text = value.strip().lower()
        return "" if text in EMPTY_VALUES else text

    def day_of(value: str) -> date | None:
        text = given(value)
        if not text:
            return None
        days = facts.recorded_days(db)
        if text in ("today", "latest") and days:
            return days[-1]
        if text == "yesterday" and days:
            return days[-1] - timedelta(days=1)
        try:
            return date.fromisoformat(text)
        except ValueError:
            raise BadArgument(f"date must be YYYY-MM-DD or 'today', not {value!r}") from None

    def clock_of(value: str) -> time | None:
        text = given(value)
        if not text:
            return None
        try:
            hours, minutes = text.split(":")[:2]
            return time(int(hours), int(minutes))
        except ValueError:
            raise BadArgument(f"time must be HH:MM, not {value!r}") from None

    def zone_of(value: str) -> str | None:
        text = given(value)
        if not text:
            return None
        zone = config.site.zone_by_alias(text.removeprefix("the "))
        if not zone:
            names = ", ".join(z.name for z in config.site.zones)
            raise BadArgument(f"unknown zone {value!r}; zones are: {names}")
        return zone.id

    def vehicle_or_object(value: str) -> tuple[tuple[str, ...], str | None]:
        """Returns (object types, make and model)."""
        text = given(value)
        if not text:
            return (), None
        for pattern, name, _ in MAKE_MODELS:
            if re.search(pattern, text):
                return (), name
        kind = OBJECT_LOOKUP.get(text)
        if not kind:
            kinds = ", ".join(sorted(set(OBJECT_LOOKUP.values())))
            raise BadArgument(f"unknown object {value!r}; objects are: {kinds}")
        return expand_object_type(kind), None

    def colour_of(value: str) -> str | None:
        text = given(value)
        if not text:
            return None
        if text not in COLOURS:
            raise BadArgument(f"unknown colour {value!r}; colours are: {', '.join(COLOURS)}")
        return COLOURS[text]

    def guarded(function: Callable[..., list[str]]) -> Callable[..., str]:
        @functools.wraps(function)
        def run(*args: object, **kwargs: object) -> str:
            with lock:
                try:
                    return facts.fit(function(*args, **kwargs), limit)
                except BadArgument as error:
                    return f"Invalid argument: {error}"

        run.__annotations__ = {**function.__annotations__, "return": str}
        return run

    @tool
    @guarded
    def search_events(
        object_type: str = "",
        colour: str = "",
        zone: str = "",
        date: str = "",
        from_time: str = "",
        to_time: str = "",
        text: str = "",
    ) -> list[str]:
        """List what was seen, one line per sighting. All filters are optional.
        object_type: truck, car, van, vehicle, person, animal, fire, smoke, or a make
        and model such as Ford F150. colour: the colour measured for the object; for
        video frames this is a rough pixel estimate, so ask search_captions about how
        something looked. zone: a zone name. date: YYYY-MM-DD or today.
        from_time and to_time: HH:MM. If from_time is later than to_time the window
        runs overnight, from that date into the next morning.
        text: words in the frame description."""
        types, make_model = vehicle_or_object(object_type)
        query = EventQuery(
            object_types=types,
            make_model=make_model,
            colour=colour_of(colour),
            zone=zone_of(zone),
            on_date=day_of(date),
            start_time=clock_of(from_time),
            end_time=clock_of(to_time),
            text=given(text) or None,
        )
        lines = facts.event_lines(db, query)
        if lines:
            return lines
        if query.colour and db.query("SELECT 1 FROM frames WHERE image_path IS NOT NULL LIMIT 1"):
            return [
                "No events with that measured colour. On video the colour is a rough pixel "
                "estimate and often wrong; try search_captions with the colour and object words. "
                "There is no frame to cite."
            ]
        return ["No matching events in the records. There is no frame to cite."]

    @tool
    @guarded
    def objects_overview(
        date: str = "", from_time: str = "", to_time: str = "", zone: str = ""
    ) -> list[str]:
        """Every distinct vehicle, person, animal and hazard seen. Use this for
        "what was seen" or "what objects were there". Leave all filters empty for
        the whole record."""
        return facts.overview_lines(
            db, day_of(date), clock_of(from_time), clock_of(to_time), zone_of(zone)
        )

    @tool
    @guarded
    def vehicle_visits(vehicle: str = "", colour: str = "", date: str = "") -> list[str]:
        """How often each vehicle visited, when it arrived and left, and whether it
        is a known vehicle. vehicle: truck, car, van or a make and model. Use this
        for "how many times", "when did it leave" and "is it known"."""
        types, make_model = vehicle_or_object(vehicle)
        return facts.visit_lines(db, config, day_of(date), colour_of(colour), make_model, types)

    @tool
    @guarded
    def list_alerts(
        minimum_severity: str = "",
        date: str = "",
        from_time: str = "",
        to_time: str = "",
        zone: str = "",
    ) -> list[str]:
        """Security and safety alerts, most severe first. Includes loitering,
        intrusions, unknown vehicles, repeat visits, drone safety, fire and smoke.
        minimum_severity: info, medium, high or critical."""
        name = given(minimum_severity).upper() or "INFO"
        if name not in Severity.__members__:
            raise BadArgument("minimum_severity must be info, medium, high or critical")
        return facts.alert_lines(
            db,
            Severity[name],
            day_of(date),
            clock_of(from_time),
            clock_of(to_time),
            zone_of(zone),
        )

    @tool
    @guarded
    def drone_status(date: str = "", from_time: str = "", to_time: str = "") -> list[str]:
        """The drone's own health and safety: battery, altitude, geofence breaches
        and lost telemetry."""
        return facts.drone_lines(db, day_of(date), clock_of(from_time), clock_of(to_time))

    tools = [search_events, objects_overview, vehicle_visits, list_alerts, drone_status]

    if db.query("SELECT 1 FROM frames WHERE image_path IS NOT NULL LIMIT 1"):

        @tool
        @guarded
        def search_captions(
            words: str,
            date: str = "",
            from_time: str = "",
            to_time: str = "",
            limit: int = 8,
        ) -> list[str]:
            """Search the written descriptions of video frames. Each frame has a
            caption from a vision model that names colours, clothing, vehicles and what
            they are doing. words: one or more words that must all appear, such as
            "red jacket" or "white van". Use this for questions about how something
            looked. The object colour filter of search_events is not for this. Same date
            and time filters as search_events."""
            if not 1 <= limit <= 20:
                raise BadArgument("limit must be between 1 and 20")
            window = (day_of(date), clock_of(from_time), clock_of(to_time))
            hits = search_frame_text(db, words, *window, limit)
            heading = "Frames whose caption contains all the words (a vision model wrote them):"
            if not hits:
                # Captions word things differently ("stepping out of the driver's side
                # door" is not "stepping out of a car"), so try again with any of the words.
                hits = search_frame_text(db, words, *window, limit, any_word=True)
                heading = (
                    "No caption has all the words. Frames whose caption has some of them, "
                    "best first (check that they show what was asked):"
                )
            if not hits:
                return ["No frame description contains those words. There is no frame to cite."]
            lines = [heading]
            for hit in hits:
                where = config.site.zone_name(hit.zone)
                lines.append(
                    f"[F{hit.frame_id}] {hit.timestamp:%Y-%m-%d %H:%M:%S} at {where}: "
                    f"{hit.description[:220]}"
                )
            return lines

        tools.append(search_captions)

    if embedder is not None:
        # Needs numpy, which the text-only agent does not.
        from drone_agent.index.visual import frames_embedded, search_visual

        @tool
        @guarded
        def search_by_appearance(
            description: str,
            date: str = "",
            from_time: str = "",
            to_time: str = "",
            limit: int = 5,
        ) -> list[str]:
            """Find video frames that look like a description, for example "a person
            carrying a box" or "a white van near the gate". Use it when the question
            is about how something looks. It ranks by picture similarity and can miss;
            for distinctive words such as "red jacket" also try search_captions. Same
            date and time filters as search_events."""
            text = description.strip()
            if not text:
                raise BadArgument("description must not be empty")
            if not 1 <= limit <= 10:
                raise BadArgument("limit must be between 1 and 10")
            if not frames_embedded(db, embedder.name):
                return ["No video frames have been indexed. There is no frame to cite."]
            hits = search_visual(
                db,
                embedder.embed_text(text),
                embedder.name,
                limit,
                day_of(date),
                clock_of(from_time),
                clock_of(to_time),
            )
            if not hits:
                return ["No frames in that period. There is no frame to cite."]
            lines = [
                "Closest frames by image similarity. Scores of 0.2 to 0.3 are normal; only "
                "the order means anything, and the best match may still not show it."
            ]
            for hit in hits:
                where = config.site.zone_name(hit.zone)
                lines.append(
                    f"[F{hit.frame_id}] {hit.timestamp:%Y-%m-%d %H:%M:%S} at {where}, "
                    f"similarity {hit.score:.2f}: {hit.description[:200]}"
                )
            return lines

        tools.append(search_by_appearance)

    for each in tools:
        # By default an unknown argument is silently dropped, and the model then reads
        # unfiltered results as if the filter had applied. Make it an error instead.
        each.args_schema.model_config["extra"] = "forbid"
        each.args_schema.model_rebuild(force=True)
    return tools
