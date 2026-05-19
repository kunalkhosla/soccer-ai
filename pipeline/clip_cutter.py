"""Cut highlight clips from a video using highlights.json.

Pads each event by --pad-seconds on each side, encodes with -c copy when
possible (fast, no re-encode). Filenames: NN_{event_type}_{start}-{end}.mp4
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s)[:40] or "event"


def run(video: Path, highlights_json: Path, out_dir: Path, pad: float) -> None:
    data = json.loads(highlights_json.read_text())
    events = data.get("events", [])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[clip_cutter] {len(events)} events → {out_dir}")
    for i, e in enumerate(events):
        start = max(0.0, float(e["start_sec"]) - pad)
        end = float(e["end_sec"]) + pad
        name = f"{i:02d}_{safe(e.get('event_type', 'event'))}_{int(start)}-{int(end)}.mp4"
        target = out_dir / name
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", str(video),
             "-to", f"{end - start:.3f}", "-c", "copy", str(target)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"[clip_cutter] [{start:.1f}-{end:.1f}] {e.get('event_type')}: {e.get('description', '')[:60]} → {target.name}")
    print(f"[clip_cutter] done.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--highlights", type=Path, default=Path("output/highlights.json"))
    parser.add_argument("--out", type=Path, default=Path("output/clips"))
    parser.add_argument("--pad-seconds", type=float, default=1.5)
    args = parser.parse_args()
    run(args.video, args.highlights, args.out, args.pad_seconds)


if __name__ == "__main__":
    main()
