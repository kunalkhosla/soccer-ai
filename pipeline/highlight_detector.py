"""Ask Gemini to identify highlight moments in a video.

Splits the source into chunks (default 90s), uploads each via the Files API,
asks Gemini for timestamp ranges of interesting events, and writes
output/highlights.json with absolute timestamps in the source video.

Requires GEMINI_API_KEY in env (or in .env at the repo root).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_PROMPT = """You are analyzing a clip from a youth soccer (football) match.

Return the 3–6 most interesting moments. Be generous — youth play has fewer
dramatic events than pro broadcasts, so include:
  - any shot, save, or scramble in or near the penalty area
  - any 1v1 attempt, breakaway, or skill move
  - any turnover that flips possession in the attacking third
  - any sustained attacking buildup (2+ passes into the final third)
  - any goal-kick, throw-in, or corner that immediately leads to action
A short clip with continuous midfield play is fine — pick the most active
moments even if nothing dramatic happens. Return at least 2 events unless the
clip is truly empty.

Return STRICT JSON with this shape, and nothing else:
{
  "events": [
    {"start_sec": float, "end_sec": float, "event_type": "goal|shot|save|attack|skill|defense|set_piece|other", "description": "short phrase"}
  ]
}

Timestamps are in seconds, relative to the start of THIS clip. start_sec < end_sec.
Each event should be 4-15 seconds long. Output between 0 and 6 events.
"""


def probe_duration(video_path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(video_path)],
        check=True, capture_output=True, text=True,
    )
    return float(r.stdout.strip())


def split_chunk(video: Path, start: float, length: float, out: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", str(video),
         "-t", f"{length:.3f}", "-c", "copy", str(out)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def wait_until_active(client: genai.Client, file_name: str, timeout_s: int = 300) -> None:
    deadline = time.time() + timeout_s
    while True:
        f = client.files.get(name=file_name)
        if f.state.name == "ACTIVE":
            return
        if f.state.name == "FAILED":
            raise RuntimeError(f"gemini file {file_name} failed: {f.error}")
        if time.time() > deadline:
            raise TimeoutError(f"gemini file {file_name} not ACTIVE after {timeout_s}s (state={f.state.name})")
        time.sleep(2)


def parse_events_json(text: str) -> list[dict]:
    # Models sometimes wrap JSON in ```json fences; strip them.
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        if t.endswith("```"):
            t = t[: -3]
        t = t.strip()
    data = json.loads(t)
    events = data.get("events", [])
    out = []
    for e in events:
        try:
            out.append({
                "start_sec": float(e["start_sec"]),
                "end_sec": float(e["end_sec"]),
                "event_type": str(e.get("event_type", "event")),
                "description": str(e.get("description", "")),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return out


def run(
    video_path: Path,
    out_json: Path,
    chunk_seconds: int,
    model: str,
    prompt: str,
) -> None:
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY not set. Add it to .env or export it in your shell.")

    duration = probe_duration(video_path)
    print(f"[highlight_detector] duration={duration:.1f}s chunks of {chunk_seconds}s model={model}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)
    all_events: list[dict] = []
    chunk_idx = 0
    t = 0.0
    MIN_CHUNK = 3.0  # skip trailing slices too short to be informative
    with tempfile.TemporaryDirectory() as tmp:
        while t < duration - 0.5:
            length = min(float(chunk_seconds), duration - t)
            if length < MIN_CHUNK:
                print(f"[highlight_detector] skipping trailing {length:.1f}s slice")
                break
            chunk_path = Path(tmp) / f"chunk_{chunk_idx:03d}.mp4"
            split_chunk(video_path, t, length, chunk_path)
            print(f"[highlight_detector] chunk {chunk_idx} [{t:.1f}–{t + length:.1f}s] uploading…")

            try:
                uploaded = client.files.upload(file=str(chunk_path))
                wait_until_active(client, uploaded.name)
                resp = client.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2,
                    ),
                )
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

                events = parse_events_json(resp.text or "")
                for e in events:
                    e["start_sec"] += t
                    e["end_sec"] += t
                    e["chunk"] = chunk_idx
                    all_events.append(e)
                print(f"[highlight_detector]   → {len(events)} events")
            except Exception as exc:
                print(f"[highlight_detector]   ! chunk {chunk_idx} failed: {exc}")

            # write incrementally so partial progress survives a later crash
            out_json.write_text(json.dumps({"events": all_events}, indent=2))

            t += length
            chunk_idx += 1

    print(f"[highlight_detector] wrote {len(all_events)} events → {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/highlights.json"))
    parser.add_argument("--chunk-seconds", type=int, default=90)
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()
    run(args.video, args.out, args.chunk_seconds, args.model, args.prompt)


if __name__ == "__main__":
    main()
