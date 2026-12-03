"""Build demo/index.html: one self-contained page from demo/data.json, the saved frames
and demo/template.html. Open the result by double-clicking it; it needs no server.

Frames kept: every frame with a logged event, every captioned frame, and enough evenly
spaced frames to scrub each clip. Close-ups of a person (the door clip) are withheld.

Usage: python demo/build_demo.py
"""

import base64
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
WITHHELD = {"meva-door"}
THUMB_WIDTH = 480
JPEG_QUALITY = 62
MIN_PER_CLIP = 14


def thumb(path: Path) -> str:
    image = cv2.imread(str(path))
    scale = THUMB_WIDTH / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode()


def write_artifact_fragment(html: str) -> None:
    """demo/artifact.html: the same page without the document wrapper, for the Artifact
    tool, which adds its own <html>, <head> and <body>."""
    import re

    title = re.search(r"<title>.*?</title>", html, re.S).group(0)
    style = re.search(r"<style>.*?</style>", html, re.S).group(0)
    body = re.search(r"<body>(.*)</body>", html, re.S).group(1)
    fragment = f'{title}\n<meta name="claude:viewport-fit-sides" content="cover">\n{style}\n{body}'
    out = ROOT / "demo" / "artifact.html"
    out.write_text(fragment, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    data = json.loads((ROOT / "demo" / "data.json").read_text(encoding="utf-8"))
    video = data["video"]
    event_frames = {e["frame_id"] for e in video["events"]}
    keep: set[int] = set()
    for clip in video["clips"]:
        frames = [f for f in video["frames"] if f["source"] == clip["source"]]
        chosen = {f["id"] for f in frames if f["id"] in event_frames or "Detector:" in f["description"]}
        step = max(1, len(frames) // MIN_PER_CLIP)
        chosen |= {f["id"] for f in frames[::step]}
        keep |= chosen
    kept = 0
    for frame in video["frames"]:
        frame["img"] = None
        if frame["id"] in keep and frame["source"] not in WITHHELD and frame["image_path"]:
            path = ROOT / frame["image_path"]
            if path.is_file():
                frame["img"] = thumb(path)
                kept += 1
        frame.pop("image_path", None)
    template = (ROOT / "demo" / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    html = template.replace("/*DATA*/", payload)
    out = ROOT / "demo" / "index.html"
    out.write_text(html, encoding="utf-8")
    write_artifact_fragment(html)
    print(f"{kept} frames embedded; wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
