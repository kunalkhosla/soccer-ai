"""Download a short soccer sample clip into samples/sample.mp4.

Defaults to a public match-highlights clip from YouTube. Override with --url.
After download we trim to --seconds with ffmpeg so the clip stays small enough
to iterate on quickly.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_URL = "ytsearch1:soccer match full game broadcast"  # yt-dlp resolves this to the top YouTube result


def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def download(url: str, raw: Path, section: str | None, max_height: int) -> None:
    raw.parent.mkdir(parents=True, exist_ok=True)
    fmt = f"bv*[height<={max_height}]+ba/b[height<={max_height}]"
    cmd = [
        "yt-dlp",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "-o", str(raw),
    ]
    if section:
        # Server-side slice: only downloads bytes covering this time range.
        cmd += ["--download-sections", f"*{section}", "--force-keyframes-at-cuts"]
    cmd.append(url)
    print(f"[fetch_sample] downloading {url}  max_height={max_height}" + (f"  section={section}" if section else ""))
    subprocess.run(cmd, check=True)


def trim(raw: Path, out: Path, seconds: int, start: str) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-ss", start,
        "-i", str(raw),
        "-t", str(seconds),
        "-c", "copy",
        str(out),
    ]
    print(f"[fetch_sample] trimming to {seconds}s starting at {start}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--seconds", type=int, default=60, help="length of trimmed clip")
    parser.add_argument("--start", default="00:00:30", help="ffmpeg -ss start time in source")
    parser.add_argument("--section", default=None,
                        help='yt-dlp --download-sections value, e.g. "00:05:00-00:07:00". '
                             "If set, only that slice is downloaded (no full-video fetch). "
                             "When passed, --start/--seconds still apply on top of the slice.")
    parser.add_argument("--max-height", type=int, default=720,
                        help="cap video resolution. Use 2160 for 4K.")
    parser.add_argument("--out", type=Path, default=Path("samples/sample.mp4"))
    args = parser.parse_args()

    if not have("yt-dlp"):
        sys.exit("yt-dlp not on PATH. Run `uv sync` then `uv run python scripts/fetch_sample.py`.")
    if not have("ffmpeg"):
        sys.exit("ffmpeg not on PATH. Install with `brew install ffmpeg`.")

    raw = args.out.with_name("sample_full.mp4")
    download(args.url, raw, args.section, args.max_height)
    # With --section, raw starts at the slice; trim further from --start within it.
    trim(raw, args.out, args.seconds, args.start if not args.section else "00:00:00")
    raw.unlink(missing_ok=True)
    print(f"[fetch_sample] wrote {args.out}")


if __name__ == "__main__":
    main()
