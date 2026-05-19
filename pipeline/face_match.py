"""Per-track face embeddings via InsightFace + identity propagation.

What it does
  1. Sample N frames per track, crop the head region (top ~25 % of bbox).
  2. Run InsightFace on each crop. Keep frames where a face was detected.
  3. Aggregate per track: mean of L2-normalised embeddings → 512-dim vector.
  4. Build a per-player reference bank from existing assignments.csv: for each
     player_id with at least one assigned track, the reference is the mean of
     that player's track embeddings.
  5. For tracks that are 'needs_review' or unassigned but have a usable
     embedding, find the nearest player by cosine similarity; if above
     --threshold, propose a match and write status='face_match'.

Outputs
  - <out_npz>: { 'track_ids': int64[N], 'embeddings': float32[N,512] }
  - augments <assignments> in place (or writes a new file via --assignments-out).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# InsightFace import is deferred so `--help` works even when the heavy install
# isn't ready yet.
def _load_face_app(det_size: int):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(det_size, det_size))
    return app


def load_tracks_by_frame(csv_path: Path):
    by_frame: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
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


def load_assignments(csv_path: Path) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    fields: list[str] = []
    if csv_path.exists():
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            for row in reader:
                rows.append(row)
    return rows, fields


def head_crop(frame, x1, y1, x2, y2, expand: float = 0.15):
    h_frame, w_frame = frame.shape[:2]
    h_box = y2 - y1
    w_box = x2 - x1
    cy_head = y1 + 0.12 * h_box      # center of head ~12% down the box
    head_h = max(20.0, 0.35 * h_box) # ~35% of person height covers head + shoulders
    cx = (x1 + x2) / 2
    head_w = max(20.0, min(w_box, head_h))
    # expand a bit for context
    head_h *= 1 + expand
    head_w *= 1 + expand
    y0i = max(0, int(cy_head - head_h / 2))
    y1i = min(h_frame, int(cy_head + head_h / 2))
    x0i = max(0, int(cx - head_w / 2))
    x1i = min(w_frame, int(cx + head_w / 2))
    if y1i - y0i < 20 or x1i - x0i < 20:
        return None
    return frame[y0i:y1i, x0i:x1i]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def extract_embeddings(
    video_path: Path,
    tracks_csv: Path,
    samples_per_track: int,
    det_size: int,
    min_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    tracks_by_frame = load_tracks_by_frame(tracks_csv)

    # only OCR/embed tracks that survived long enough — saves a lot of compute
    track_lengths: dict[int, int] = defaultdict(int)
    for items in tracks_by_frame.values():
        for tid, *_ in items:
            track_lengths[tid] += 1
    eligible = {tid for tid, n in track_lengths.items() if n >= min_frames}
    print(f"[face_match] eligible tracks (≥{min_frames} frames): {len(eligible)} of {len(track_lengths)}")

    app = _load_face_app(det_size)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {video_path}")

    samples_taken: dict[int, int] = defaultdict(int)
    embeddings: dict[int, list[np.ndarray]] = defaultdict(list)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for tid, x1, y1, x2, y2 in tracks_by_frame.get(frame_idx, ()):
            if tid not in eligible:
                continue
            if samples_taken[tid] >= samples_per_track:
                continue
            crop = head_crop(frame, x1, y1, x2, y2)
            if crop is None or crop.size == 0:
                continue
            try:
                faces = app.get(crop)
            except Exception:
                continue
            if not faces:
                continue
            # take the highest-confidence face
            face = max(faces, key=lambda f: f.det_score)
            emb = face.normed_embedding.astype(np.float32)
            embeddings[tid].append(emb)
            samples_taken[tid] += 1
        frame_idx += 1
        if frame_idx % 120 == 0:
            with_emb = sum(1 for v in embeddings.values() if v)
            print(f"[face_match] frame {frame_idx}  tracks_with_face={with_emb}/{len(eligible)}")
    cap.release()

    track_ids = []
    vectors = []
    for tid in sorted(embeddings):
        if not embeddings[tid]:
            continue
        v = np.mean(np.stack(embeddings[tid], axis=0), axis=0)
        n = np.linalg.norm(v)
        if n == 0:
            continue
        vectors.append(v / n)
        track_ids.append(tid)
    if not vectors:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 512), dtype=np.float32)
    print(f"[face_match] extracted embeddings for {len(track_ids)} / {len(eligible)} tracks")
    return np.asarray(track_ids, dtype=np.int64), np.stack(vectors, axis=0)


def build_reference_bank(track_ids: np.ndarray, embeddings: np.ndarray, assignments: list[dict]) -> dict[str, np.ndarray]:
    by_player: dict[str, list[np.ndarray]] = defaultdict(list)
    idx = {int(tid): i for i, tid in enumerate(track_ids)}
    for row in assignments:
        if row.get("status") != "assigned" or not row.get("player_id"):
            continue
        tid = int(row["track_id"])
        i = idx.get(tid)
        if i is None:
            continue
        by_player[row["player_id"]].append(embeddings[i])
    bank: dict[str, np.ndarray] = {}
    for pid, vecs in by_player.items():
        m = np.mean(np.stack(vecs, axis=0), axis=0)
        n = np.linalg.norm(m)
        if n > 0:
            bank[pid] = m / n
    print(f"[face_match] reference bank: {len(bank)} players")
    return bank


def propose_matches(
    track_ids: np.ndarray,
    embeddings: np.ndarray,
    assignments: list[dict],
    bank: dict[str, np.ndarray],
    threshold: float,
) -> list[dict]:
    by_tid: dict[int, dict] = {int(r["track_id"]): r for r in assignments}
    player_rows = {(r.get("player_id"), r.get("name"), r.get("jersey"), r.get("team")) for r in assignments if r.get("status") == "assigned"}
    player_info = {pid: (name, jersey, team) for pid, name, jersey, team in player_rows if pid}

    augmented = []
    n_face_matches = 0
    matched_track_ids: set[int] = set()
    for i, tid in enumerate(track_ids):
        tid_i = int(tid)
        existing = by_tid.get(tid_i)
        if existing and existing.get("status") == "assigned":
            continue  # already confidently assigned
        if not bank:
            continue
        emb = embeddings[i]
        sims = {pid: float(np.dot(emb, ref)) for pid, ref in bank.items()}
        best_pid, best_sim = max(sims.items(), key=lambda kv: kv[1])
        if best_sim < threshold:
            continue
        name, jersey, team = player_info.get(best_pid, ("", "", ""))
        new_row = {
            "track_id": tid_i,
            "jersey": jersey,
            "name": name,
            "player_id": best_pid,
            "team": team,
            "source": "face",
            "confidence": f"{best_sim:.2f}",
            "status": "face_match",
        }
        augmented.append(new_row)
        matched_track_ids.add(tid_i)
        n_face_matches += 1
    print(f"[face_match] proposed {n_face_matches} face-based matches (threshold={threshold:.2f})")
    return augmented, matched_track_ids


def write_assignments(rows: list[dict], augmented: list[dict], matched_ids: set[int], out_csv: Path) -> None:
    by_tid: dict[int, dict] = {int(r["track_id"]): r for r in rows}
    for aug in augmented:
        by_tid[int(aug["track_id"])] = aug
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["track_id", "jersey", "name", "player_id", "team", "source", "confidence", "status"]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        status_order = {"assigned": 0, "face_match": 1, "needs_review": 2, "unknown_jersey": 3, "": 4}
        sorted_rows = sorted(
            by_tid.values(),
            key=lambda r: (status_order.get(r.get("status", ""), 9), int(r["track_id"])),
        )
        w.writerows(sorted_rows)
    print(f"[face_match] wrote {out_csv}")


def run(
    video_path: Path,
    tracks_csv: Path,
    assignments_csv: Path,
    out_csv: Path,
    out_npz: Path,
    samples_per_track: int,
    det_size: int,
    min_frames: int,
    threshold: float,
) -> None:
    track_ids, embeddings = extract_embeddings(video_path, tracks_csv, samples_per_track, det_size, min_frames)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, track_ids=track_ids, embeddings=embeddings)
    print(f"[face_match] wrote embeddings → {out_npz}  shape={embeddings.shape}")
    if len(track_ids) == 0:
        print("[face_match] no embeddings extracted; nothing to assign.")
        return
    assignments, _ = load_assignments(assignments_csv)
    bank = build_reference_bank(track_ids, embeddings, assignments)
    augmented, matched = propose_matches(track_ids, embeddings, assignments, bank, threshold)
    write_assignments(assignments, augmented, matched, out_csv)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--tracks", type=Path, default=Path("output/tracks.csv"))
    parser.add_argument("--assignments", type=Path, default=Path("output/assignments.csv"))
    parser.add_argument("--out", type=Path, default=Path("output/assignments.csv"))
    parser.add_argument("--embeddings-out", type=Path, default=Path("output/embeddings.npz"))
    parser.add_argument("--samples-per-track", type=int, default=15)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--min-frames", type=int, default=60, help="ignore tracks shorter than this")
    parser.add_argument("--threshold", type=float, default=0.40, help="cosine similarity to accept a face match")
    args = parser.parse_args()
    run(
        args.video,
        args.tracks,
        args.assignments,
        args.out,
        args.embeddings_out,
        args.samples_per_track,
        args.det_size,
        args.min_frames,
        args.threshold,
    )


if __name__ == "__main__":
    main()
