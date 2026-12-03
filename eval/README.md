# Evaluation scripts

These are the scripts I used to measure how the system behaves. Most need Ollama and the
models. Results are saved in `results/` as JSON. Run them from the project folder with the
virtual environment active.

| Script | What it measures | Needs |
|---|---|---|
| `feasibility/` | Whether the models fit on the laptop and how fast they run | GPU, Ollama |
| `agent_questions.py` | How many fixed questions the agent answers right. `--no-memory` turns entity memory off, `--db` asks about an existing index | Ollama |
| `memory_alerts.py` | What the rules raise with and without entity memory | nothing |
| `scale_test.py` | Ingest speed, database size and query time at 1k, 10k and 100k frames (about 25 minutes) | nothing |
| `scale_visual.py` | Image search time with the in-memory vector cache | nothing |
| `video_eval.py` | Detector vs vision model alone vs both for counts, and three ways to name a colour | GPU, Ollama, labels |
| `blip_captions.py` | BLIP captions of the labelled frames | BLIP weights (runs on the CPU) |
| `retrieval_eval.py` | CLIP vs vision-model captions vs BLIP captions for finding frames | the two above |
| `gating_run.py` | Captions made and time taken, with the keyframe gate and with a caption on every frame | GPU, Ollama |
| `reid_similarity.py` | Whether CLIP crops can tell one vehicle from another | GPU |
| `compare_indexes.py` | Objects and alerts per clip in indexes built with different settings | indexes |

`labels/frames.json` has the 59 frames I labelled. Read its `about` field first: the
assistant I built this with wrote those labels from contact sheets of the frames, and nobody
else has checked them. `questions/` has the fixed question sets.
