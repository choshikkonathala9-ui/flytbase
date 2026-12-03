"""The agent layer, tested with a scripted model: no server or GPU needed."""

from typing import Any

import pytest

pytest.importorskip("langchain")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from drone_agent.agent.advisor import Advice, Advisor, apply_guard
from drone_agent.agent.analyst import SecurityAnalyst, cited_frames
from drone_agent.agent.summaries import Summariser
from drone_agent.agent.tools import build_tools
from drone_agent.context import facts
from drone_agent.models import Action


class ScriptedModel(BaseChatModel):
    """Returns the given replies in order and records what it was sent."""

    replies: list[Any] = []
    seen: list[list[BaseMessage]] = []
    advice: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            reply = AIMessage(reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def answer(messages):
            self.seen.append(list(messages))
            if isinstance(self.advice, Exception):
                raise self.advice
            return self.advice

        return RunnableLambda(answer)


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"id-{name}"}])


@pytest.fixture
def patrol(run_scenario):
    run_scenario("daily_patrol")


@pytest.fixture
def tool(db, config, patrol):
    tools = {t.name: t for t in build_tools(db, config)}
    return lambda name, **args: tools[name].invoke(args)


# Tools


def test_search_tool_returns_citable_lines(tool):
    output = tool("search_events", object_type="trucks", date="today")
    assert output.count("[F") == 4
    assert "[F9] 2026-12-01 12:00 Blue Ford F150 spotted at garage, 12:00." in output


@pytest.mark.parametrize(
    "args",
    [
        {"object_type": "Ford F-150"},
        {"object_type": "pickup", "colour": "Blue", "zone": ""},
        {"object_type": "truck", "zone": "any"},
    ],
)
def test_search_tool_accepts_loose_arguments(tool, args):
    assert tool("search_events", **args).count("[F") == 4


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"zone": "pool"}, "zones are: dock, main gate"),
        ({"object_type": "dragon"}, "objects are:"),
        ({"date": "last week"}, "YYYY-MM-DD"),
        ({"from_time": "noonish"}, "HH:MM"),
        ({"colour": "plaid"}, "colours are:"),
    ],
)
def test_search_tool_explains_bad_arguments(tool, args, message):
    output = tool("search_events", **args)
    assert output.startswith("Invalid argument") and message in output


def test_overview_filters_by_zone(tool):
    output = tool("objects_overview", zone="backyard")
    assert "People: 1" in output and "[F8]" in output and "[F2]" not in output


def test_unknown_argument_is_reported_to_the_model_not_ignored(db, config, patrol):
    model = ScriptedModel(replies=[call("drone_status", zone="backyard"), "Sorry."])
    SecurityAnalyst(db, config, model).ask("backyard?")
    result = next(m for m in model.seen[-1] if isinstance(m, ToolMessage))
    assert result.status == "error"
    assert "zone" in result.content and "Frames:" not in result.content


def test_overview_counts_distinct_objects(tool):
    output = tool("objects_overview", date="2026-12-01")
    assert "Vehicles: 4" in output
    assert (
        "E4 blue Ford F150, seen 2026-12-01 08:15 to 2026-12-01 17:40 [F7][F9][F11][F12]"
        in output
    )
    assert "known: Resident car" in output


def test_visit_tool_reports_arrivals_and_departures(tool):
    output = tool("vehicle_visits", vehicle="Ford F150")
    assert "2 visit(s)" in output and "unknown vehicle" in output
    assert "first seen 2026-12-01 08:15 [F7], seen leaving 13:05 [F11]" in output
    assert "first seen 2026-12-01 17:40 [F12], no departure observed" in output


def test_alert_tool_filters_and_sorts_by_severity(tool):
    lines = tool("list_alerts", minimum_severity="medium").splitlines()
    assert "HIGH" in lines[0] and len(lines) == 4
    assert tool("list_alerts", minimum_severity="critical") == "No alerts were raised."


def test_drone_status_reports_lost_telemetry(run_scenario, db, config):
    run_scenario("emergency")
    output = facts.fit(facts.drone_lines(db), 1000)
    assert "Lowest battery: 6%" in output
    assert "telemetry lost at 2026-12-02 01:05 [F6]" in output
    assert "[F5] 2026-12-02 HIGH: Drone outside geofence (223 m from dock)" in output
    assert "Drone safety alerts: 5" in output


def test_tool_output_stays_within_budget(feed, db, config):
    for minute in range(60):
        feed(f"2026-12-01T10:{minute:02}", "Red car and a person on the driveway")
    output = {t.name: t for t in build_tools(db, config)}["search_events"].invoke({})
    assert len(output) < config.models.agent.tool_result_chars + 80
    assert "more lines omitted" in output


# Questions


def test_answer_runs_the_tool_and_verifies_citations(db, config, patrol):
    model = ScriptedModel(replies=[
        call("search_events", object_type="truck"),
        "The Blue Ford F150 was at the garage at 12:00 [F9].",
    ])
    answer = SecurityAnalyst(db, config, model).ask("Show truck events")
    assert answer.grounded
    assert answer.cited == [9]
    assert answer.tool_calls == [{"name": "search_events", "args": {"object_type": "truck"}}]
    tool_result = next(m for m in model.seen[-1] if isinstance(m, ToolMessage))
    assert "[F12]" in tool_result.content


def test_invented_citation_is_flagged(db, config, patrol):
    model = ScriptedModel(replies=[
        call("search_events", object_type="truck"), "It came back [F7, F99].",
    ])
    answer = SecurityAnalyst(db, config, model).ask("truck?")
    assert answer.unverified == [99]
    assert not answer.grounded


def test_answer_without_a_lookup_is_not_grounded(db, config, patrol):
    answer = SecurityAnalyst(db, config, ScriptedModel(replies=["Nothing happened."])).ask("?")
    assert not answer.grounded


def test_vehicle_name_is_not_mistaken_for_a_citation():
    assert cited_frames("Ford F150 seen [F7][F9] and (F11); F12") == [7, 9, 11]


def test_follow_up_sees_the_earlier_exchange(db, config, patrol):
    model = ScriptedModel(replies=[
        call("vehicle_visits", vehicle="truck"), "It entered twice [F7][F12].",
        "It left at 13:05 [F7].",
    ])
    analyst = SecurityAnalyst(db, config, model)
    analyst.ask("How often did the truck enter?")
    follow_up = analyst.ask("When did it leave?")
    sent = [m.content for m in model.seen[-1]]
    assert "How often did the truck enter?" in sent
    assert "It entered twice [F7][F12]." in sent
    assert follow_up.unverified == []  # evidence from the earlier turn still counts


def test_history_stays_within_budget(db, config, patrol):
    model = ScriptedModel(replies=[f"answer {n} " + "x" * 900 for n in range(8)])
    analyst = SecurityAnalyst(db, config, model)
    for number in range(8):
        analyst.ask(f"question {number}")
    history = analyst.history()
    assert sum(len(m.content) for m in history) <= config.models.agent.history_chars
    assert history[-1].content.startswith("answer 7")
    analyst.reset()
    assert analyst.history() == []


def test_offline_model_gives_an_error_not_a_crash(db, config, patrol):
    model = ScriptedModel(replies=[ConnectionError("refused")])
    answer = SecurityAnalyst(db, config, model).ask("anything")
    assert "refused" in answer.error


def test_endless_tool_calls_are_stopped(db, config, patrol):
    model = ScriptedModel(replies=[call("list_alerts") for _ in range(20)])
    answer = SecurityAnalyst(db, config, model).ask("loop")
    assert "too many lookups" in answer.error


# Recommendations


def alert_for(db, rule_id):
    return next(a for a in db.list_alerts() if a.rule_id == rule_id)


def test_briefing_includes_history_and_other_alerts(db, config, patrol):
    briefing = Advisor(db, config).briefing(alert_for(db, "R2"))
    assert "Person loitering at main gate, 00:01." in briefing
    assert "Person detected at main gate during quiet hours, 23:59." in briefing
    assert "[F2]" in briefing and "History of this person" in briefing


def test_agent_advice_is_stored(db, config, patrol):
    advice = Advice(assessment="Someone is waiting at the gate.",
                    actions=[Action.NOTIFY_OWNER, Action.HOVER_AND_OBSERVE])
    alert = alert_for(db, "R2")
    result = Advisor(db, config, ScriptedModel(advice=advice)).advise(alert)
    assert result.source == "agent" and result.adjustments == []
    assert db.get_recommendation(alert.id) == result


def test_disallowed_actions_are_removed(db, config, patrol):
    advice = Advice(assessment="Call the police.",
                    actions=[Action.CONTACT_EMERGENCY_SERVICES])
    result = Advisor(db, config, ScriptedModel(advice=advice)).advise(alert_for(db, "R4"))
    assert result.actions == [Action.LOG_ONLY]
    assert len(result.adjustments) == 2


@pytest.mark.parametrize("model", [None, ScriptedModel(advice=ConnectionError("down"))])
def test_without_a_model_the_playbook_is_used(db, config, patrol, model):
    result = Advisor(db, config, model).advise(alert_for(db, "R2"))
    assert result.source == "playbook"
    assert result.actions == config.rules.rules["R2"].required


def test_critical_battery_overrides_everything(run_scenario, db, config):
    run_scenario("emergency")
    fire = next(a for a in db.list_alerts() if a.message.startswith("Fire"))
    result = Advisor(db, config).advise(fire)
    assert result.actions[0] == Action.RETURN_TO_DOCK
    assert Action.CONTACT_EMERGENCY_SERVICES in result.actions
    assert Action.HOVER_AND_OBSERVE not in result.actions


def test_lost_telemetry_does_not_hide_a_critical_battery(run_scenario, db, config):
    run_scenario("emergency")
    after_link_loss = next(
        a for a in db.list_alerts() if a.rule_id == "R1" and "main gate" in a.message
    )
    advisor = Advisor(db, config)
    assert "6% (critical), measured 01:04" in advisor.briefing(after_link_loss)
    result = advisor.advise(after_link_loss)
    assert result.actions == [Action.RETURN_TO_DOCK]


def test_briefing_gives_the_duration_so_the_model_need_not_work_it_out(db, config, patrol):
    briefing = Advisor(db, config).briefing(alert_for(db, "R2"))
    assert "Time since 23:59 in this history: 2 minutes" in briefing


def test_guard_keeps_required_actions_when_trimming():
    actions, _ = apply_guard(
        [Action.SWITCH_ON_SPOTLIGHT, Action.PLAY_AUDIO_WARNING, Action.CAPTURE_CLOSER_VIEW],
        [Action.NOTIFY_OWNER, Action.HOVER_AND_OBSERVE],
        [Action.SWITCH_ON_SPOTLIGHT, Action.PLAY_AUDIO_WARNING, Action.CAPTURE_CLOSER_VIEW],
        battery_critical=False,
    )
    assert len(actions) == 4
    assert {Action.NOTIFY_OWNER, Action.HOVER_AND_OBSERVE} <= set(actions)


# Summaries


def test_offline_summary_is_built_from_counts(db, config, patrol):
    summary = Summariser(db, config).day(facts.recorded_days(db)[-1])
    assert summary.source == "facts"
    assert summary.headline == "Vehicles: 4; People: 4; alerts: 1 high, 2 medium, 1 info."
    assert [s.title for s in summary.sections] == ["night", "morning", "afternoon", "evening"]
    assert summary.alerts == "alerts: 1 high, 2 medium, 1 info."


def test_summaries_are_hierarchical_and_cached(feed, db, config):
    feed("2026-12-01T09:00", "Blue truck on the driveway")
    feed("2026-12-01T13:00", "Red car on the driveway")
    model = ScriptedModel(replies=["morning text", "afternoon text", "day text"])
    summariser = Summariser(db, config, model)
    day = facts.recorded_days(db)[0]
    first = summariser.day(day)
    assert (first.headline, first.source) == ("day text", "agent")
    assert "morning: morning text" in model.seen[-1][-1].content

    assert summariser.day(day) == first
    assert summariser.model_calls == 3  # nothing changed, nothing rewritten

    feed("2026-12-01T14:00", "Dog in the backyard")
    model.replies.extend(["new afternoon", "new day"])
    assert summariser.day(day).headline == "new day"
    assert summariser.model_calls == 5  # the unchanged morning was reused


def test_failed_summary_falls_back_and_is_not_cached(db, config, patrol):
    model = ScriptedModel(replies=[ConnectionError("down")] * 5)
    summary = Summariser(db, config, model).day(facts.recorded_days(db)[-1])
    assert summary.source == "facts"
    assert db.query("SELECT count(*) FROM summaries")[0][0] == 0


def test_reset_removes_agent_data(db, config, patrol):
    Advisor(db, config).advise(alert_for(db, "R2"))
    db.clear()
    assert db.query("SELECT count(*) FROM recommendations")[0][0] == 0


def test_offline_commands(tmp_path, capsys):
    from drone_agent.config import DEFAULT_CONFIG_DIR
    from drone_agent.ui.cli import main

    database = str(tmp_path / "cli.db")
    scenario = str(DEFAULT_CONFIG_DIR.parent / "data" / "scenarios" / "daily_patrol.txt")
    assert main(["--db", database, "run", scenario, "--advise", "--offline"]) == 0
    assert "ADVICE (playbook)" in capsys.readouterr().out
    assert main(["--db", database, "advise", "--offline"]) == 0
    assert main(["--db", database, "summary", "--all", "--offline"]) == 0
    assert "2 days recorded" in capsys.readouterr().out
    assert main(["--db", database, "alerts"]) == 0
    assert "actions:" in capsys.readouterr().out
