# Footage and model sources

None of the footage is in the repository (`data/footage/` is git-ignored). This is where
each piece came from, so it can be downloaded again and credited properly.

## Villa clips, aerial (Pexels)

By Ahmet Kurt. Free to use under the [Pexels licence](https://www.pexels.com/license/): no
credit needed, but the clips can't be resold or put on other stock sites. I used the 1080p
files; two of them are really 1280x720.

| Pexels video | Size |
|---|---|
| [19120251](https://www.pexels.com/video/the-car-is-parked-in-the-middle-of-the-road-19120251/) | 9.3 MB |
| [19120255](https://www.pexels.com/video/an-aerial-view-of-a-car-in-a-circular-driveway-19120255/) | 13.2 MB |
| [19120563](https://www.pexels.com/video/a-large-house-with-a-driveway-and-a-car-in-the-driveway-19120563/) | 18.8 MB |
| [19120564](https://www.pexels.com/video/aerial-view-of-a-house-with-a-car-in-the-driveway-19120564/) | 20.4 MB |
| [19120570](https://www.pexels.com/video/a-bird-s-eye-view-of-a-house-with-a-driveway-19120570/) | 9.0 MB |

All five show the same villa, its circular driveway and one parked off-road vehicle, in
daytime with nobody in view.

## Car-park and door clips (MEVA)

From the example clips of the MEVA dataset by Kitware Inc. and IARPA, <https://mevadata.org/>,
licensed CC BY 4.0, so the credit is required. They are in the bucket `mevadata-public-01`
under `examples/videos/`: `ex010-enter-through-structure`, `ex014-enter-vehicle`,
`ex020-exit-vehicle`, `ex039-open-facility-door`, `ex085-theft`,
`ex089-vehicle-dropsoff-person`, `ex105-vehicle-stopping` and `ex000-abandon-package` (all
`.mp4`, 4 to 10 MB each). The scenario uses the first six listed; `ex000` and `ex085` are an
indoor waiting room and aren't used.

Things to know before using them:

- They are fixed cameras mounted high, not drone footage.
- Every clip has labels drawn on it (the activity name, boxes, a camera and time stamp). The
  vision model can read them, so these clips are good for testing the pipeline but not for
  judging how well a model sees.
- They are 8 to 16 seconds long, 25 fps, 1920x1080 or 1920x1072.

## Models

- Qwen3.5 4B through Ollama (`ollama pull qwen3.5:4b`), 3.3 GB. Agent and captions.
- `yolo26s.pt` from the [Ultralytics assets release v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt), 20 MB. Detection and tracking.
- [`sentence-transformers/clip-ViT-B-32`](https://huggingface.co/sentence-transformers/clip-ViT-B-32), revision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`, 607 MB. Image search. The repository declares no licence.
- [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base) (BSD-3-Clause), revision `82a37760796d32b1411fe092ab5d4e227313294b`, 990 MB. Only for the comparison in `eval/`.

## Demo page

`demo/index.html` embeds 197 frames from these clips, shrunk to 480 px wide, with the
credits on the page. The close-up of a person (`ex010`) is left out.

## What the footage can't do

There is no night footage, so "night" in the demo is only a timestamp. The two kinds of
clip are different places, so the demo can't follow one property through a day.
