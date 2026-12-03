# Design

How the system is put together and why. The diagrams are Mermaid, so GitHub draws them.

## The idea in one paragraph

A drone sits on a dock and patrols one property. For each frame it sees, I want a log line
with some context ("Blue Ford F150 spotted at garage, 12:00"), an alert straight away if a
rule is broken ("Person loitering at main gate, 00:01"), and an index I can search later.
The part I was most careful about is who decides what. The alert rules are plain code. The
language model reads the index to answer questions, suggest actions and write summaries, but
it never raises an alert, sets a severity or writes a log entry.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        T[Text frames]
        V[Video clips]
        M[Simulated telemetry]
    end
    V --> D[Detector and tracker<br/>YOLO26s + ByteTrack]
    D --> G{Keyframe gate}
    G -->|new object, person moved,<br/>or a while has passed| C[Vision model caption]
    T --> O[Detections]
    D --> O
    C --> O
    M --> O
    O --> Z[Entity memory<br/>visits, time spent]
    Z --> R[Rule engine]
    Z --> DB[(SQLite<br/>frames, events, entities,<br/>alerts, text search, image vectors)]
    R --> A[Alerts]
    A --> DB
    DB <--> AG[LangChain agent<br/>answers, advice, summaries]
    A --> AG
    AG --> UI[Command line and demo page]
```

Text and video frames give the same kind of detection, so memory, rules and the index don't
know which one they are looking at.

## What happens to one video frame

```mermaid
flowchart TD
    F[Sampled frame, 2 per second] --> DET[Detect and track every object]
    DET --> CONF{Seen in 2 frames?}
    CONF -->|yes, new or due every 20 s| REP[Report it: log line and alert rules]
    DET --> GATE{Worth a caption?}
    GATE -->|yes| CAP[Vision model writes a caption,<br/>told the detector's counts]
    GATE -->|no| DESC[Description is the detector's counts]
    F --> EMB[CLIP image vector on the CPU]
    CAP --> STORE[(Index)]
    DESC --> STORE
    REP --> STORE
    EMB --> STORE
```

Two things came out of running real clips. First, reporting and captioning are separate: an
object is logged as soon as it has been seen twice, and the caption comes only when the
gate says so, because a caption takes 2 to 4 seconds and the detector takes 50 ms. Second,
an object is logged when it first appears and then every 20 seconds, not on every frame. My
first version logged everything at every keyframe and produced 281 events for 179 seconds
of video.

## The agent and how it keeps context

```mermaid
flowchart LR
    DB[(Index)] --> F[Facts: counted and grouped in code]
    F --> TL[Read-only tools]
    TL <--> AN[Agent]
    AN --> CK{Do the cited frames<br/>match what the tools returned?}
    CK --> ANS[Answer, with a warning if not]
    F --> BR[Alert briefing] --> ADV[Model proposes actions] --> GD{Safety guard} --> REC[Recommendation]
    F --> SUM[Period summary] --> DAY[Day summary] --> ALL[Whole record]
```

The agent never gets the whole history in its prompt. It calls tools when it needs a fact,
and every result is cut to 3,000 characters.

| Tool | What it answers |
|---|---|
| `search_events` | What was seen, filtered by object, colour, zone, date, time or words |
| `objects_overview` | Every distinct object seen, grouped |
| `vehicle_visits` | How often a vehicle came, when it arrived and left, whether it is known |
| `list_alerts` | Alerts, most severe first |
| `drone_status` | Battery, altitude, geofence breaches, lost telemetry |
| `search_captions` | Words in the vision model's captions (only when the index has video) |
| `search_by_appearance` | Frames that look like a description, using CLIP (only when image vectors exist) |

The rest of the context handling:

- Only the last four question and answer pairs are carried forward, within 3,000 characters.
- Summaries are built bottom up (periods of the day, then the day, then everything) and cached.
  A summary is rewritten only when the facts under it change.
- Counts are done in code. A small model is bad at counting a long list, and the tool result
  may be cut anyway, so every event list starts with a count line.
- Cited frames (`[F12]`) are checked against what the tools actually returned. A citation the
  model couldn't have read is reported as unverified.

### Guards against the model being wrong

- Unknown tool arguments are errors. By default they're dropped silently, and the model then reads unfiltered results as if the filter had worked.
- Loose arguments like "trucks" or "today" are normalised; a bad value gets a reply listing the accepted ones.
- At most 5 tool calls per question.
- Recommended actions come from a fixed list, and each rule says which are required and which are allowed. A critical battery forces a return to dock, even if telemetry has since dropped.
- If the model is offline, rules and logs carry on, advice comes from the rule's playbook and summaries fall back to counts.
- Records are treated as data. The prompts say never to follow instructions found in a record, and the tools are read-only.

None of this checks the wording. A frame can be cited correctly and still not support the
sentence it follows.

## Alert rules

Thresholds are in `config/rules.yaml`.

| Rule | Fires when | Severity |
|---|---|---|
| R1 | A person is in a restricted zone during quiet hours (22:00 to 06:00) | Medium |
| R2 | The same person is still there past 60 seconds | High |
| R3 | An unknown vehicle is on the property in quiet hours | Medium |
| R4 | The same vehicle enters twice in a day | Info |
| R5 | Drone safety: low or critical battery, altitude, geofence, lost telemetry | High, critical for a critical battery |
| R6 | Fire or smoke | Critical |

The same rule for the same object stays quiet for a cooldown period so one parked truck
doesn't send an alert every frame.

## Data model

| Table | Holds |
|---|---|
| `frames` | One row per frame: source, time, description, image path, zone, telemetry |
| `events` | Each logged sighting: object, colour, action, zone, which frame and entity |
| `entities` | Objects remembered across frames: type, colour, first and last seen, known or not |
| `visits` | When each vehicle came and left |
| `alerts`, `recommendations` | Alerts and the advice given for each |
| `summaries` | Cached summaries, keyed by the facts they were written from |
| `frame_embeddings` | One CLIP vector per frame |

A SQLite full-text index covers the frame descriptions.

## Decisions and what changed my mind

| Decision | Why |
|---|---|
| Local Qwen3.5 4B for both the agent and the captions | It has vision and tool calling, fits a 6 GB card next to the detector, and the footage never leaves the machine |
| YOLO26s with ByteTrack, one frame per call | It runs in 50 ms. Batching several frames used more memory than the card has to spare |
| SQLite with full-text search and vectors in one file | No server, enough for this scale (100,000 frames is 448 MB and every query stays under 55 ms) |
| Rules in code, model for words | Alerts have to be repeatable and can't be made up |
| Tools instead of putting history in the prompt | The prompt stays small as the record grows, and a 4B model can't be trusted to write safe SQL |
| CLIP for finding frames, not BLIP | On my 14 test queries BLIP's short generic captions were the weakest method, and CLIP covers every frame without calling a language model |
| A new tracked object is a new entity (no matching by colour) | Matching by colour merged the different cars of a car park into one "vehicle" and raised a false "entered twice" |

Things I assumed that turned out only partly true:

- I thought the vision model miscounts, so counts come from the detector. On frames with one or two objects it counted as well as the detector. It did undercount a crowded car park, and it is about 85 times slower, so the detector still does the counting.
- I thought telling the captioner the detector's counts would improve captions. I couldn't measure any difference.
- I thought CLIP could name a vehicle's colour. It was worse than the simple pixel guess.

## Limits I know about

- A parked truck filmed from a moving drone became several objects, and so several alerts, because the tracker gives it a new number each time it loses it. Matching crops by CLIP similarity helps (`--reid`) but also merges some similar cars, so it is off by default.
- The agent is a small model. It sometimes answers wrongly, forgets to cite, or chooses the unreliable colour filter instead of searching captions.
- Telemetry and the clock of the video are simulated. The footage is two kinds of clip (an aerial view of one villa and fixed cameras over a car park), daytime only. The "night" is just a timestamp.
