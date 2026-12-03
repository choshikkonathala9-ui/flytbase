"""Words the text analyzer and the query parser understand."""

import re

VEHICLE_TYPES = ("truck", "car", "van", "bus", "motorcycle", "bicycle", "vehicle")
HAZARD_TYPES = ("fire", "smoke")

OBJECT_WORDS: dict[str, tuple[str, ...]] = {
    "person": (
        "person", "persons", "people", "man", "men", "woman", "women", "child", "children",
        "intruder", "intruders", "visitor", "visitors", "individual", "individuals",
        "pedestrian", "pedestrians", "gardener", "guard", "someone", "courier", "driver",
        "stranger", "trespasser", "burglar", "thief",
    ),
    "truck": ("pickup truck", "pickup trucks", "pickup", "truck", "trucks", "lorry"),
    "car": ("car", "cars", "sedan", "sedans", "suv", "suvs", "hatchback", "taxi"),
    "van": ("van", "vans", "minivan"),
    "bus": ("bus", "buses"),
    "motorcycle": ("motorcycle", "motorcycles", "motorbike", "scooter", "motorcyclist"),
    "bicycle": ("bicycle", "bicycles", "bike", "cyclist"),
    "vehicle": ("vehicle", "vehicles"),
    "animal": ("animal", "animals", "dog", "dogs", "cat", "cats"),
    "fire": ("fire", "flames"),
    "smoke": ("smoke",),
}

# pattern, display name, object type
MAKE_MODELS: tuple[tuple[str, str, str], ...] = (
    (r"ford f[- ]?150", "Ford F150", "truck"),
    (r"ford ranger", "Ford Ranger", "truck"),
    (r"toyota hilux", "Toyota Hilux", "truck"),
    (r"toyota camry", "Toyota Camry", "car"),
    (r"honda civic", "Honda Civic", "car"),
    (r"tesla model [3sxy]", "Tesla", "car"),
    (r"ford transit", "Ford Transit", "van"),
)

COLOURS: dict[str, str] = {
    name: name
    for name in (
        "black", "white", "silver", "grey", "blue", "red", "green", "yellow",
        "orange", "brown", "beige", "purple", "dark",
    )
} | {"gray": "grey"}

ACTIONS: dict[str, tuple[str, ...]] = {
    "loitering": ("loitering", "loiters", "lingering", "hanging around"),
    "entering": ("entering", "enters", "entered", "arriving", "arrives", "pulling in"),
    "leaving": ("leaving", "leaves", "exiting", "exits", "departing", "pulling out"),
    "climbing": ("climbing", "climbs"),
    "running": ("running", "runs"),
    "walking": ("walking", "walks"),
    "standing": ("standing", "stands", "waiting"),
    "parked": ("parked", "parking"),
}

NUMBER_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def word_pattern(words: dict[str, tuple[str, ...]]) -> tuple[re.Pattern[str], dict[str, str]]:
    """A whole-word regex over every synonym, plus a synonym -> canonical name map."""
    lookup = {word: name for name, synonyms in words.items() for word in synonyms}
    # Longest first, so "pickup truck" wins over "pickup".
    alternatives = "|".join(re.escape(w) for w in sorted(lookup, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternatives})\b"), lookup
