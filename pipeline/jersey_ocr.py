"""Read tracking CSV + source video, OCR jersey numbers, vote per track_id.

Approach:
  - Sequentially walk the video (seeking is slow).
  - For each frame, look up detections from tracks.csv.
  - For each detection, crop the upper-torso region (top ~55% of bbox) and run
    EasyOCR. Keep results that match 1-3 digit numbers with confidence > threshold.
  - Stop OCR'ing a given track once we have `samples_per_track` observations.
  - Majority-vote per track_id → output jerseys.csv.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import easyocr
import torch

NUMBER_RE = re.compile(r"^\d{1,3}$")


def pick_gpu() -> bool:
    # EasyOCR uses CUDA if available; no MPS support yet, so falls back to CPU on Apple.
    return torch.cuda.is_available()


def load_tracks_by_frame(csv_path: Path) -> dict[int, list[tuple[int, float, float, float, float]]]:
    by_frame: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_frame[int(row["frame"])].append(
                (
                    int(row["track_id"]),
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row["x2"]),
                    float(row["y2"]),
                )
            )
    return by_frame


def torso_crop(frame, x1: float, y1: float, x2: float, y2: float):
    h_frame, w_frame = frame.shape[:2]
    x1i, x2i = max(0, int(x1)), min(w_frame, int(x2))
    y1i = max(0, int(y1))
    # top ~55% of bbox tends to cover the jersey (head + chest + back number area)
    y_mid = min(h_frame, int(y1 + 0.55 * (y2 - y1)))
    if x2i <= x1i or y_mid <= y1i:
        return None
    return frame[y1i:y_mid, x1i:x2i]


def run(
    video_path: Path,
    tracks_csv: Path,
    out_csv: Path,
    samples_per_track: int,
    ocr_conf: float,
) -> None:
    tracks_by_frame = load_tracks_by_frame(tracks_csv)
    print(f"[jersey_ocr] {len(tracks_by_frame)} frames in tracks csv")

    reader = easyocr.Reader(["en"], gpu=pick_gpu(), verbose=False)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {video_path}")

    observations: dict[int, Counter] = defaultdict(Counter)
    samples_taken: dict[int, int] = defaultdict(int)
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for track_id, x1, y1, x2, y2 in tracks_by_frame.get(frame_idx, ()):
            if samples_taken[track_id] >= samples_per_track:
                continue
            crop = torso_crop(frame, x1, y1, x2, y2)
            if crop is None or crop.size == 0:
                continue
            try:
                results = reader.readtext(crop, allowlist="0123456789", detail=1)
            except Exception:
                continue
            for _bbox, text, conf in results:
                t = text.strip()
                if conf >= ocr_conf and NUMBER_RE.match(t):
                    observations[track_id][t] += 1
                    samples_taken[track_id] += 1
                    break  # one OCR result per detection is enough
        frame_idx += 1
        if frame_idx % 50 == 0:
            tracks_with_votes = sum(1 for c in observations.values() if c)
            print(f"[jersey_ocr] frame {frame_idx}  tracks_with_votes={tracks_with_votes}")
    cap.release()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "jersey_num", "votes", "total_observations"])
        rows = 0
        for track_id, counter in sorted(observations.items()):
            if not counter:
                continue
            jersey, votes = counter.most_common(1)[0]
            w.writerow([track_id, jersey, votes, sum(counter.values())])
            rows += 1
    print(f"[jersey_ocr] wrote {rows} track→jersey rows to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--tracks", type=Path, default=Path("output/tracks.csv"))
    parser.add_argument("--out", type=Path, default=Path("output/jerseys.csv"))
    parser.add_argument("--samples-per-track", type=int, default=20)
    parser.add_argument("--ocr-conf", type=float, default=0.4)
    args = parser.parse_args()
    run(args.video, args.tracks, args.out, args.samples_per_track, args.ocr_conf)


if __name__ == "__main__":
    main()
