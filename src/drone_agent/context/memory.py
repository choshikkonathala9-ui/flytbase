"""Entity memory: have we seen this object before?

Matching is a guess based on attributes, place and time. There's no face or number plate
recognition, so two similar vehicles can get merged. Each sighting carries its match score so
that limit stays visible.

- Vehicles can match across hours and zones if they share a colour or a make and model and
  nothing contradicts.
- People and animals are only followed for a few minutes inside one zone.
"""

from datetime import datetime, timedelta

from drone_agent.config import Config
from drone_agent.index.database import Database
from drone_agent.models import Detection, Entity, Sighting
from drone_agent.vocabulary import HAZARD_TYPES, VEHICLE_TYPES


# If a tracker has followed an object, that beats any shared attribute.
TRACK_MATCH_SCORE = 3


class EntityMemory:
    def __init__(self, db: Database, config: Config, enabled: bool = True) -> None:
        """``enabled=False`` is for the ablation experiment: every sighting is then a
        new object, as if nothing were remembered."""
        self._db = db
        self._site = config.site
        self._settings = config.rules.memory
        self._enabled = enabled
        self._tracks: dict[str, int] = {}  # track key -> entity id

    def observe(
        self,
        detection: Detection,
        zone: str | None,
        moment: datetime,
        frame_id: int,
        claimed: set[int],
        late: bool = False,
    ) -> Sighting:
        """Match the detection to an entity (or create one) and update its history.

        ``claimed`` holds entities already matched in this frame: two objects in one
        picture cannot be the same one. A ``late`` (out-of-order) frame adds to an
        entity's time span but never changes visits or current position.
        """
        if detection.object_type in HAZARD_TYPES:
            return Sighting(detection=detection, zone=zone)

        is_vehicle = detection.object_type in VEHICLE_TYPES
        entity, score = self._match(detection, zone, moment, claimed)
        new_visit = False

        if entity is None:
            entity = Entity(
                object_type=detection.object_type,
                colour=detection.colour,
                make_model=detection.make_model,
                known_as=self._known_name(detection),
                first_seen=moment,
                last_seen=moment,
                last_zone=zone,
                on_property=detection.action != "leaving",
            )
            self._db.save_entity(entity)
            if is_vehicle and not late:
                new_visit = True
                self._db.start_visit(entity.id, moment, frame_id)
                if detection.action == "leaving":
                    self._db.end_open_visit(entity.id, moment)
        else:
            if is_vehicle and not late:
                new_visit = self._update_visit(entity, detection.action, moment, frame_id)
            entity.colour = entity.colour or detection.colour
            entity.make_model = entity.make_model or detection.make_model
            entity.known_as = entity.known_as or self._known_name(entity)
            entity.first_seen = min(entity.first_seen, moment)
            if moment >= entity.last_seen:
                entity.last_seen = moment
                entity.last_zone = zone
            self._db.save_entity(entity)

        claimed.add(entity.id)
        if detection.track_key:
            self._tracks[detection.track_key] = entity.id
        return Sighting(
            detection=detection,
            zone=zone,
            entity=entity,
            dwell_seconds=(entity.last_seen - entity.first_seen).total_seconds(),
            new_visit=new_visit,
            visits_today=self._db.count_visits(entity.id, moment.date()) if is_vehicle else 0,
            match_score=score,
        )

    def _update_visit(
        self, entity: Entity, action: str | None, moment: datetime, frame_id: int
    ) -> bool:
        """Decide whether a returning vehicle starts a new visit."""
        absence = moment - entity.last_seen
        moved_again = absence > timedelta(minutes=self._settings.visit_debounce_minutes)
        long_gap = absence > timedelta(hours=self._settings.visit_gap_hours)
        returned = moved_again and (not entity.on_property or action == "entering")

        new_visit = action != "leaving" and (long_gap or returned)
        if new_visit:
            self._db.end_open_visit(entity.id, entity.last_seen)
            self._db.start_visit(entity.id, moment, frame_id)
            entity.on_property = True
        if action == "leaving":
            self._db.end_open_visit(entity.id, moment)
            entity.on_property = False
        return new_visit

    def _match(
        self, detection: Detection, zone: str | None, moment: datetime, claimed: set[int]
    ) -> tuple[Entity | None, int | None]:
        if not self._enabled:
            return None, None
        if detection.track_key:
            # Video: the tracker decides who is who. A new track is a new object; matching by
            # colour merged the many similar cars of a car park into one.
            followed = self._tracks.get(detection.track_key)
            if followed is not None and followed not in claimed:
                entity = self._db.get_entity(followed)
                if entity:
                    return entity, TRACK_MATCH_SCORE
            return None, None

        is_vehicle = detection.object_type in VEHICLE_TYPES
        track = timedelta(minutes=self._settings.track_minutes)
        window = (
            timedelta(hours=self._settings.vehicle_match_hours) if is_vehicle else track
        )

        candidates: list[tuple[int, datetime, Entity]] = []
        for entity in self._db.entities_seen_around(detection.object_type, moment, window):
            if entity.id in claimed or _conflict(entity, detection):
                continue
            # Don't pass trust along: a sighting only joins a known vehicle if it fits the
            # registry by itself. A plain "silver car" could be a stranger.
            if entity.known_as and self._known_name(detection) != entity.known_as:
                continue
            score = _shared_attributes(entity, detection)
            recent_here = entity.last_zone == zone and abs(moment - entity.last_seen) <= track
            if (is_vehicle and score > 0) or recent_here:
                candidates.append((score, entity.last_seen, entity))

        if not candidates:
            return None, None
        score, _, entity = max(candidates, key=lambda c: (c[0], c[1]))
        return entity, score

    def _known_name(self, seen: Detection | Entity) -> str | None:
        for known in self._site.known_vehicles:
            if (
                known.object_type == seen.object_type
                and known.colour in (None, seen.colour)
                and known.make_model in (None, seen.make_model)
            ):
                return known.name
        return None


def _conflict(entity: Entity, detection: Detection) -> bool:
    return any(
        old and new and old != new
        for old, new in (
            (entity.colour, detection.colour),
            (entity.make_model, detection.make_model),
        )
    )


def _shared_attributes(entity: Entity, detection: Detection) -> int:
    """A make and model is stronger evidence than a colour."""
    score = 0
    if detection.make_model and entity.make_model == detection.make_model:
        score += 2
    if detection.colour and entity.colour == detection.colour:
        score += 1
    return score
