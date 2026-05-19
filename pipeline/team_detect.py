"""Auto-detect team membership from jersey color via HSV k-means clustering.

For each eligible track, samples N torso crops, masks out grass pixels, and
computes a hue histogram. K-means (k=3) groups tracks into home / away / gk.

Outputs
  palette.json    {"home":[R,G,B], "away":[R,G,B], "gk":[R,G,B]}
                  (halo colors derived from the actual jersey hue of each cluster)
  Updates assignments.csv with the "team" column filled in for all tracks.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


# OpenCV hue range for grass / turf green to exclude from jersey sampling.
GRASS_H_LO, GRASS_H_HI = 35, 85   # hue 0-179
GRASS_S_MIN = 60                    # grass is well-saturated
MIN_JERSEY_PIXELS = 40              # skip crops with too few non-grass pixels


def torso_crop(frame, x1, y1, x2, y2):
    """Middle band of the bounding box — skips head (top 20%) and legs (bottom 30%)."""
    h, w = frame.shape[:2]
    box_h = y2 - y1
    y_top = max(0, int(y1 + 0.20 * box_h))
    y_bot = min(h, int(y1 + 0.70 * box_h))
    x_l   = max(0, int(x1))
    x_r   = min(w, int(x2))
    if y_bot - y_top < 10 or x_r - x_l < 10:
        return None
    return frame[y_top:y_bot, x_l:x_r]


def jersey_hue_histogram(crop_bgr) -> np.ndarray | None:
    """18-bin hue histogram of non-grass pixels with sufficient saturation."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    grass = (H >= GRASS_H_LO) & (H <= GRASS_H_HI) & (S >= GRASS_S_MIN)
    saturated = (S >= 50) & ~grass
    if saturated.sum() < MIN_JERSEY_PIXELS:
        return None
    hist, _ = np.histogram(H[saturated], bins=18, range=(0, 180))
    total = hist.sum()
    if total == 0:
        return None
    return hist.astype(np.float32) / total   # normalised histogram


def load_tracks_by_frame(csv_path: Path):
    by_frame: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            by_frame[int(row["frame"])].append(
                (int(row["track_id"]), float(row["x1"]), float(row["y1"]),
                 float(row["x2"]), float(row["y2"]))
            )
    return by_frame


def hue_to_vivid_bgr(h_bin_center: float) -> list[int]:
    """Convert a hue bin centre (0-179) to a vivid BGR colour for the halo."""
    h = int(h_bin_center) % 180
    px = np.array([[[h, 230, 255]]], dtype=np.uint8)
    rgb = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return [int(rgb[0]), int(rgb[1]), int(rgb[2])]


def dominant_hue(histogram: np.ndarray) -> float:
    bins = np.linspace(5, 175, 18)   # bin centres
    return float(np.dot(histogram, bins))


def run(
    video_path: Path,
    tracks_csv: Path,
    assignments_csv: Path,
    palette_out: Path,
    samples_per_track: int,
    min_frames: int,
    k: int,
) -> None:
    tracks_by_frame = load_tracks_by_frame(tracks_csv)

    # eligibility filter
    track_lengths: dict[int, int] = defaultdict(int)
    for items in tracks_by_frame.values():
        for tid, *_ in items:
            track_lengths[tid] += 1
    eligible = {tid for tid, n in track_lengths.items() if n >= min_frames}
    print(f"[team_detect] eligible tracks: {len(eligible)} of {len(track_lengths)}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open: {video_path}")

    track_histograms: dict[int, list[np.ndarray]] = defaultdict(list)
    samples_taken: dict[int, int] = defaultdict(int)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for tid, x1, y1, x2, y2 in tracks_by_frame.get(frame_idx, ()):
            if tid not in eligible or samples_taken[tid] >= samples_per_track:
                continue
            crop = torso_crop(frame, x1, y1, x2, y2)
            if crop is None:
                continue
            h = jersey_hue_histogram(crop)
            if h is not None:
                track_histograms[tid].append(h)
                samples_taken[tid] += 1
        frame_idx += 1
        if frame_idx % 200 == 0:
            print(f"[team_detect] frame {frame_idx}/{len(tracks_by_frame) or '?'}  "
                  f"tracks_with_hue={sum(1 for v in track_histograms.values() if v)}")
    cap.release()

    # aggregate per track
    track_ids, features = [], []
    track_dom_hue: dict[int, float] = {}
    for tid in sorted(track_histograms):
        if not track_histograms[tid]:
            continue
        mean_hist = np.mean(np.stack(track_histograms[tid], axis=0), axis=0)
        track_ids.append(tid)
        features.append(mean_hist)
        track_dom_hue[tid] = dominant_hue(mean_hist)

    if not features:
        print("[team_detect] no features extracted — cannot cluster.")
        return

    X = np.stack(features, axis=0)
    n_tracks = len(X)
    k_actual = min(k, n_tracks)
    print(f"[team_detect] clustering {n_tracks} tracks into {k_actual} groups")
    km = KMeans(n_clusters=k_actual, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    # label clusters: two largest = teams, smallest = gk
    from collections import Counter
    cluster_sizes = Counter(labels)
    sorted_clusters = [c for c, _ in cluster_sizes.most_common()]
    label_names = ["home", "away", "gk"] + [f"extra_{i}" for i in range(k_actual - 3)]
    cluster_to_team = {c: label_names[i] for i, c in enumerate(sorted_clusters)}

    # derive palette colour from cluster centroid dominant hue
    palette: dict[str, list[int]] = {}
    for cluster_id, team_name in cluster_to_team.items():
        centroid = km.cluster_centers_[cluster_id]
        hue = dominant_hue(centroid)
        palette[team_name] = hue_to_vivid_bgr(hue)
    # GK: white halo stands out from both teams
    palette["gk"] = [255, 255, 255]

    print("[team_detect] palette:")
    for team, color in palette.items():
        members = sum(1 for l in labels if cluster_to_team[l] == team)
        print(f"  {team:<8} {color}  ({members} tracks)")

    palette_out.parent.mkdir(parents=True, exist_ok=True)
    palette_out.write_text(json.dumps(palette, indent=2))
    print(f"[team_detect] wrote palette → {palette_out}")

    # build track → team mapping
    tid_to_team = {track_ids[i]: cluster_to_team[labels[i]] for i in range(len(track_ids))}

    # update assignments.csv
    existing: list[dict] = []
    if assignments_csv.exists():
        with assignments_csv.open() as f:
            existing = list(csv.DictReader(f))
    by_tid = {int(r["track_id"]): r for r in existing}
    for tid, team in tid_to_team.items():
        if tid in by_tid:
            by_tid[tid]["team"] = team
        else:
            by_tid[tid] = {
                "track_id": tid, "jersey": "", "name": "", "player_id": "",
                "team": team, "source": "team_detect", "confidence": "1.00",
                "status": "needs_review",
            }
    fields = ["track_id", "jersey", "name", "player_id", "team", "source", "confidence", "status"]
    with assignments_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(by_tid.values(), key=lambda r: int(r["track_id"])))
    print(f"[team_detect] updated team field in {assignments_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--tracks", type=Path, default=Path("output/tracks.csv"))
    parser.add_argument("--assignments", type=Path, default=Path("output/assignments.csv"))
    parser.add_argument("--palette-out", type=Path, default=Path("output/palette.json"))
    parser.add_argument("--samples-per-track", type=int, default=20)
    parser.add_argument("--min-frames", type=int, default=30)
    parser.add_argument("--k", type=int, default=3, help="number of clusters (2=teams only, 3=teams+GK)")
    args = parser.parse_args()
    run(args.video, args.tracks, args.assignments, args.palette_out,
        args.samples_per_track, args.min_frames, args.k)


if __name__ == "__main__":
    main()
