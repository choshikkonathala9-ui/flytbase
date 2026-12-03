# Drone Security Analyst Agent

A prototype for a docked drone that watches one fixed property. It reads frames and
telemetry, logs what it sees, raises alerts from a set of rules, keeps a searchable
index of every frame, and answers questions about the day with a LangChain agent.

Frames can be text descriptions ("Frame 1: Blue truck at gate") or real video. Both go
through the same pipeline after the first step.

```text
telemetry ─┐
           ├─> index the frame ─> analyze ─> remember ─> log ─> alert rules
frame ─────┘                                 (SQLite)
```

Short versions of the other documents: `docs/FEATURE_SPEC.md` (what it is for),
`docs/DESIGN.md` (architecture and decisions, with diagrams), `docs/TESTING.md` (how I
checked it), `docs/DATA_SOURCES.md` (footage and model credits).

## Setup

Python 3.12. The text pipeline and the tests need no GPU and no model.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[agent,test]"
```

The agent and the captions use a local model through [Ollama](https://ollama.com):

```powershell
ollama pull qwen3.5:4b
```

That model is 3.3 GB. I ran everything on a laptop with an RTX 3050 (6 GB). The model name
is in `config/models.yaml` if you want to swap it.

Real video needs more. Install the CUDA build of PyTorch first (`requirements.txt` has the
versions I used), then the video extras:

```powershell
pip install -e ".[video]"
```

and put two sets of weights in `~/models/drone-agent/` (the folder is set in
`config/models.yaml`):

- `yolo26s.pt` from the [Ultralytics assets release v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt), 20 MB.
- `clip-ViT-B-32/`, the `0_CLIPModel` folder and the small files next to it (not `pytorch_model.bin`) from [sentence-transformers/clip-ViT-B-32](https://huggingface.co/sentence-transformers/clip-ViT-B-32), 607 MB.

The footage is not in the repository; `docs/DATA_SOURCES.md` says where each clip came
from. Without a GPU the detector falls back to the CPU and is slow.

## Running it

Text scenarios (no model needed):

```powershell
python -m drone_agent run data/scenarios/daily_patrol.txt --reset
python -m drone_agent query "show all truck events"
python -m drone_agent search --object vehicle --from 22:00 --to 06:00
python -m drone_agent alerts --min-severity high
python -m drone_agent entities
```

With Ollama running:

```powershell
python -m drone_agent chat
python -m drone_agent ask "What objects were in the video?"
python -m drone_agent summary
python -m drone_agent run data/scenarios/emergency.txt --reset --advise
```

`summary`, `advise` and `run --advise` take `--offline` if you want the model-free version.

Video, with the clips in `data/footage/`:

```powershell
python -m drone_agent --db data/video_demo.db video data/scenarios/video_demo.yaml --reset
python -m drone_agent --db data/video_demo.db find "a person in a red jacket"
python -m drone_agent --db data/video_demo.db ask "Was anyone at the main gate at night?"
```

`video` also takes `--no-caption` (detector only), `--no-embed` (skip image vectors) and
`--reid 0.80` (join a new vehicle track to an earlier vehicle that looks the same; off by
default because it can merge two similar cars).

`--reset` clears the index; without it, frames that are already indexed are skipped.
`--db path` goes before the command and keeps separate indexes.

The scenarios in `data/scenarios/`:

- `daily_patrol.txt`: a normal day with night loitering, an unknown van and a truck that enters twice.
- `emergency.txt`: an intrusion, a failing battery, fire, a geofence breach and lost telemetry.
- `dynamic_inputs.txt`: duplicate, late and malformed input.
- `video_demo.yaml`: real clips placed on a simulated clock.

### Input format

```text
Date: 2026-12-01
Frame 1: Blue truck at gate
Time: 00:01, Location: Gate
```

The `Time` line can also carry `Battery: 18%`, `Altitude: 30`, `Position: 37.0 -122.0`,
`Status: returning` or `Telemetry: lost`.

Video clips go in a manifest. The footage has no clock or telemetry of its own, so the
start time and the zone are written by hand:

```yaml
clips:
  - file: ../footage/pexels_villa/clip.mp4   # relative to the manifest
    start: "2026-12-01T22:50:00"             # the property's local time
    zone: driveway
    fps: 2                                   # optional, default is in config/models.yaml
```

## Demo page

`demo/index.html` is one file (about 5 MB) that replays the recorded runs. Open it in a
browser; it needs no server or internet. It has a frame viewer for each clip with the
description, logged events and alerts, search by words, object, zone and time, alerts with
the model's advice, the agent's recorded answers (the wrong ones too), the text scenarios,
and the experiment results.

The models do not run inside the page, so it cannot answer new questions. For that, use
`chat` or `ask` from the repository.

To rebuild it from a fresh run (needs Ollama and the video index from the `video` command):

```powershell
python demo/export_data.py
python demo/build_demo.py
```

It has downsized frames from the two footage sources, credited in `docs/DATA_SOURCES.md`.
I left out the frames that are a close-up of a person.

## Layout

| Folder | What is in it |
|---|---|
| `src/drone_agent/ingest/` | Scenario parser, video sampler, telemetry simulator |
| `src/drone_agent/perception/` | Text analyzer; for video the detector and tracker, keyframe gate, captioner, CLIP |
| `src/drone_agent/context/` | Entity memory (repeat visits, time spent) and the facts the agent reads |
| `src/drone_agent/index/` | SQLite schema and search, including image search |
| `src/drone_agent/alerts/` | The rules and repeat suppression |
| `src/drone_agent/agent/` | The LangChain agent, its tools, recommendations and summaries |
| `src/drone_agent/ui/` | Command line |
| `config/` | Zones, rules, thresholds and model settings |
| `tests/` | The test suite |
| `eval/` | Scripts I used to measure things, the labelled frames and saved results |
| `demo/` | The demo page and the scripts that build it |

Zones and the registered vehicles are in `config/zones.yaml`; rules, thresholds and the
actions each rule allows are in `config/rules.yaml`.

## Tests

```powershell
python -m pytest
```

There are 246 tests and they need no model. `docs/TESTING.md` explains what they cover and
how the agent was checked against the real model.

## Design decisions

The longer version is in `docs/DESIGN.md`. The short one:

- Rules raise alerts, not the language model, so the same input always gives the same
  alert and a model mistake can't invent or hide one.
- Text and video analyzers return the same detections, so everything after perception is
  shared and I could test most of it without a model.
- When unsure, fail towards raising the alert: a person at night in an unknown place is an
  alert, and a vehicle counts as known only if the sighting matches the registry by itself.
- A model failure doesn't stop monitoring. The frame is still indexed and the drone safety
  rules still run.
- The detector looks at every frame and the slow vision model only at keyframes, so an
  alert never waits for a caption.
- Counts come from the detector and descriptions from the vision model.

## AI tools and what they did

I built this with Claude Code (Claude Sonnet 5.5). It wrote most of the code, the tests and
the documents, step by step, while I decided what to build next and approved each
download. It also ran the models, read their output and fixed problems it found, which is
where several of the bugs listed in `docs/TESTING.md` came from. The labels I used to score
the experiments were also written by the assistant, not by an independent person, so treat
those scores as rough.

## Known limits

- The text analyzer understands a fixed vocabulary (`vocabulary.py`), not free English.
- Entity matching uses colour, make, place and time, so similar vehicles can be merged. On
  video each tracked object is followed within a clip, but the same vehicle in a later clip,
  or after the tracker loses it, becomes a new object. A parked truck filmed from a moving
  drone produced nine "unknown vehicle" alerts.
- Vehicle colour on video is a rough guess from pixels. Fire and smoke aren't detected on video.
- The 4B model sometimes answers wrongly, forgets citations, overstates in its advice or
  leaves facts out of summaries. Alerts, actions and counts don't depend on it.
- Timestamps are local time at the property, with no time zones.
