# Feature spec

## Why an owner would want it

A drone that sits on a dock and patrols the property every day produces hours of footage
nobody has time to watch. This agent watches it for them. It tells the owner straight
away when something needs attention, with the frame that shows it and a suggested action,
and it can answer "what happened while I was away?" afterwards.

## What it has to do

1. See and log. Turn frames and telemetry into timestamped events with the object, what it
   looks like (colour, make and model when known) and where it is. For example: "Blue Ford
   F150 spotted at garage, 12:00."
2. Alert as it happens. Predefined rules raise an alert as each frame arrives, with the
   evidence frame and a recommended action. For example: "Person loitering at main gate,
   00:01." Code decides what is an alert, not a language model.
3. Remember and answer. Keep track across the day (the same truck coming in twice, how long
   someone stayed) and answer questions and follow-ups from the index, citing the frames
   the answer came from. For example: "show all truck events."

## Where each one lives

1. `src/drone_agent/perception/`, `pipeline.py`, `index/`. Checked by `tests/test_scenarios.py`.
2. `src/drone_agent/alerts/` and `config/rules.yaml`. Checked by `tests/test_rules.py`.
3. `src/drone_agent/context/` and `agent/`. Checked by `tests/test_memory.py` and `tests/test_agent.py`.

## Not in scope

Flying a real drone, recognising faces or number plates, and identifying people. The
telemetry and the clock of the video are simulated.
