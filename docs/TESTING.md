# Testing

```powershell
python -m pytest
```

246 tests, all passing on Windows 11 with Python 3.12. They use the real config files and
an in-memory or temporary index, and need no model, GPU or network. The agent tests use a
scripted stand-in for the model. The video tests use fake detectors, captioners and
image-vector models, with real OpenCV for sampling and colour.

| File | What it checks |
|---|---|
| `test_scenarios.py` | The three scenarios end to end, including the sample output from the brief |
| `test_rules.py` | Each rule just below and just above its threshold, midnight, repeat suppression |
| `test_memory.py` | Visits, matching, late frames, memory after a restart |
| `test_text_analyzer.py` | Reading objects, negation and counts out of text |
| `test_index.py` | Filters, plain-language queries, hostile search text |
| `test_robustness.py` | Model offline, rollback, telemetry alignment, bad input, bad config, the CLI |
| `test_agent.py` | Tools, the citation check, history budget, action guard, summary cache, offline fallbacks |
| `test_gate.py` | When a frame is worth a caption, and that a delayed change isn't lost |
| `test_video.py` | Sampling, manifest errors, colour, tracks and reporting, captions, image vectors, caption and image search |

## The behaviours the brief asks for

| Expected | Test |
|---|---|
| "Blue Ford F150 spotted at garage, 12:00." is logged | `test_truck_is_logged_correctly` |
| "Person loitering at main gate, 00:01." is raised | `test_loitering_alert_is_raised_just_after_midnight` |
| "show all truck events" returns the truck frames | `test_show_all_truck_events` |
| A truck that enters twice is one vehicle with two visits | `test_the_truck_is_one_entity_with_two_visits` |

## Dynamic inputs

| What happens | Behaviour |
|---|---|
| Duplicate frame | Skipped, so replaying a file changes nothing |
| Frame arrives late | Indexed and checked by the rules; visits are left alone |
| Telemetry missing or stale | Safety alert; stale samples are never used |
| Telemetry out of order or corrected | Matched by time, the latest correction wins |
| Malformed line, date or time | Warning, and the run carries on |
| Model offline | Error recorded on the frame; safety rules still run |
| Failure while storing | The whole frame is rolled back and can be retried |

`data/scenarios/dynamic_inputs.txt` feeds several of these in one go.

## Emergencies

`data/scenarios/emergency.txt` checks that alerts raised together come out ordered by
severity, that a critical battery alert isn't swallowed by an earlier low-battery one, and
that intrusion, smoke, fire, altitude, geofence and lost-telemetry alerts each appear. The
battery in that scenario drops to 6% and the link then fails, and the advice for it has to
be to return to dock.

## Checking the agent against the real model

`eval/agent_questions.py` asks fixed questions and marks an answer as passing if it has the
expected words, none of the forbidden ones, and cites only frames the tools returned.

| Question set | Passed |
|---|---|
| Daily patrol, set A (13 questions) | 13 |
| Daily patrol, set B (9) | 8 |
| Emergency (8) | 8 |
| Real video (10) | 7 |

I changed prompts and tools while using these same questions, so the scores are better than
I'd expect on new questions. They also move between runs: 15 of the 30 text answers cited a
frame in the last run and 19 to 20 in earlier ones. The pattern check misses things, so I
also read every answer. Turning entity memory off drops the text score from 29 to 27 of 30
(`--no-memory`).

## Bugs the checks found

Most of these came from reading output, not from a failing test.

Text pipeline:
- A "silver car" was merged into the resident's registered car, so a stranger's car raised no night alert. A sighting now joins a known vehicle only if it matches the registry on its own.
- Alert text said "ford F150" because the first letter was lowercased.
- `search --object trucks` silently matched nothing. Synonyms are mapped and unknown words are rejected.
- When two telemetry samples had the same time, the first one won, so a correction was ignored. The latest now wins.

Agent:
- A date filter cut "overnight" at midnight and missed events after it.
- The search tool silently dropped an argument it didn't know, so a backyard question got a main-gate answer. Unknown arguments are errors now.
- The drone tool didn't report safety alerts, so the agent said the drone hadn't left the geofence when it had.
- Advice allowed hovering after the link dropped at 6% battery, because only the alert frame's battery was read. The latest recent reading is used now.
- The agent worked out a duration itself and said "loitering for over an hour" for 2 minutes. The duration is given to it.

Video:
- Logging every object at every keyframe gave 281 events, and two different silver cars were merged into one "entered twice" alert. Objects are logged when confirmed and then every 20 seconds, and a new tracked object is a new entity.
- "Object moved" fired on almost every frame of the aerial clips, because from a moving drone everything moves. Only people are tested for movement.
- Log lines often pointed at a frame with no caption. The gate now looks at confirmed objects only, and a frame logged between captions quotes the latest one with its age.
- `fps: 0` in a manifest silently used the default. It is an error now.
- Ultralytics pip-installed a missing package on its own. Auto-install is off and the package is pinned.
- Saved frames were 307 MB for 369 frames. They are saved at 1280 px now (85 MB).
- Image search read every vector from SQLite on each query (257 ms at 10,000 frames). The vectors are kept in memory now, so it takes 9 ms at 100,000.
- The agent said no frame showed a person in a red jacket although a caption did, and later missed "stepping out of a car" because the caption said "driver's side door". There is a caption search tool now, and it retries with any of the words.

## Scale

`eval/scale_test.py` pushes synthetic frames through the whole pipeline (rules and memory
included) into a file database. At 100,000 frames it ingested about 143 frames a second,
the database was 448 MB, and the slowest agent tool took 51 ms. It ran while other jobs
were using the laptop, so those rates are lower bounds. Only the text pipeline was scaled;
no model ran.

## Not covered

- Accuracy of the detector, tracker and captions on footage other than my 11 clips, and labels checked by someone other than me and the assistant.
- Agent accuracy on questions it hasn't seen, and other models.
- Weeks of continuous running, or several drones.
- Night footage and a drone that hovers.
- Installing from a clean machine.
