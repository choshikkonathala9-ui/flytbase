"""Runs the rules, suppresses repeats and stores what remains."""

from datetime import timedelta

from drone_agent.alerts.rules import ALL_RULES, FrameContext
from drone_agent.config import Config
from drone_agent.index.database import Database
from drone_agent.models import Alert


class AlertEngine:
    def __init__(self, db: Database, config: Config) -> None:
        self._db = db
        self._config = config

    def evaluate(self, context: FrameContext, frame_id: int) -> list[Alert]:
        """New alerts for this frame, most severe first."""
        alerts: list[Alert] = []
        moment = context.frame.timestamp
        for rule_function in ALL_RULES:
            for candidate in rule_function(context, self._config):
                rule = self._config.rules.rules[candidate.rule_id]
                cooldown = timedelta(minutes=rule.cooldown_minutes)
                if self._db.has_recent_alert(candidate.dedupe_key, moment, cooldown):
                    continue
                alert = Alert(
                    rule_id=candidate.rule_id,
                    severity=rule.severity,
                    timestamp=moment,
                    zone=candidate.zone,
                    message=candidate.message,
                    recommendation=rule.recommendation,
                    frame_id=frame_id,
                    entity_id=candidate.entity_id,
                    dedupe_key=candidate.dedupe_key,
                )
                self._db.add_alert(alert)
                alerts.append(alert)
        return sorted(alerts, key=lambda a: (-a.severity, a.rule_id))
