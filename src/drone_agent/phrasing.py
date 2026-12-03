"""Human-readable wording for logs and alerts."""

from datetime import datetime

from drone_agent.models import Detection, Entity

LOGGED_VERBS = {
    "loitering", "entering", "leaving", "climbing", "running", "walking", "standing", "parked",
}


def clock(moment: datetime) -> str:
    return moment.strftime("%H:%M")


def describe(thing: Detection | Entity) -> str:
    """Mid-sentence form, for example "blue Ford F150", "white van" or "person in red"."""
    name = thing.make_model or thing.object_type
    colour = thing.colour
    if thing.object_type == "person" and colour:
        return f"person in {colour} clothing" if colour == "dark" else f"person in {colour}"
    return f"{colour} {name}" if colour else name


def label(thing: Detection | Entity) -> str:
    """The same description, to start a sentence: "Blue Ford F150"."""
    text = describe(thing)
    return text[0].upper() + text[1:]


def log_message(detection: Detection, zone_name: str, moment: datetime) -> str:
    verb = detection.action if detection.action in LOGGED_VERBS else "spotted"
    return f"{label(detection)} {verb} at {zone_name}, {clock(moment)}."


def times(count: int) -> str:
    return {1: "once", 2: "twice"}.get(count, f"{count} times")
