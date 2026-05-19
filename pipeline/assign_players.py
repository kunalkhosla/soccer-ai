"""Join tracks.csv + jerseys.csv + roster.yaml → assignments.csv.

assignments.csv columns:
  track_id, jersey, name, player_id, team, source, confidence, status

  status ∈ {"assigned", "needs_review", "unknown_jersey"}
  source ∈ {"jersey_ocr"} (face-match source comes later)
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import yaml


PLAYER_FIELDS = ("id", "name", "jersey", "team")


def load_roster(path: Path) -> dict[str, dict]:
    """Map jersey_number (as str) → player dict."""
    data = yaml.safe_load(path.read_text())
    out: dict[str, dict] = {}
    for p in data.get("players", []):
        if "jersey" not in p:
            continue
        key = str(p["jersey"]).strip()
        out[key] = {f: p.get(f, "") for f in PLAYER_FIELDS}
    return out


def load_track_lengths(tracks_csv: Path) -> dict[int, int]:
    n: dict[int, int] = defaultdict(int)
    with tracks_csv.open() as f:
        for row in csv.DictReader(f):
            n[int(row["track_id"])] += 1
    return n


def load_jerseys(jerseys_csv: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    with jerseys_csv.open() as f:
        for row in csv.DictReader(f):
            out[int(row["track_id"])] = {
                "jersey": row["jersey_num"],
                "votes": int(row["votes"]),
                "total": int(row["total_observations"]),
            }
    return out


def run(roster_path: Path, tracks_csv: Path, jerseys_csv: Path, out_csv: Path, min_frames: int, min_conf: float) -> None:
    roster = load_roster(roster_path)
    track_lengths = load_track_lengths(tracks_csv)
    jerseys = load_jerseys(jerseys_csv) if jerseys_csv.exists() else {}

    rows = []
    assigned_count = 0
    review_count = 0
    skipped_short = 0

    for tid, n_frames in track_lengths.items():
        if n_frames < min_frames:
            skipped_short += 1
            continue
        j = jerseys.get(tid)
        if not j:
            rows.append({
                "track_id": tid, "jersey": "", "name": "", "player_id": "",
                "team": "", "source": "", "confidence": "0.00", "status": "needs_review",
            })
            review_count += 1
            continue
        conf = j["votes"] / max(1, j["total"])
        if conf < min_conf:
            rows.append({
                "track_id": tid, "jersey": j["jersey"], "name": "", "player_id": "",
                "team": "", "source": "jersey_ocr_low", "confidence": f"{conf:.2f}", "status": "needs_review",
            })
            review_count += 1
            continue
        player = roster.get(j["jersey"])
        if not player:
            rows.append({
                "track_id": tid, "jersey": j["jersey"], "name": "", "player_id": "",
                "team": "", "source": "jersey_ocr", "confidence": f"{conf:.2f}", "status": "unknown_jersey",
            })
            review_count += 1
            continue
        rows.append({
            "track_id": tid,
            "jersey": j["jersey"],
            "name": player["name"],
            "player_id": player["id"],
            "team": player.get("team", ""),
            "source": "jersey_ocr",
            "confidence": f"{conf:.2f}",
            "status": "assigned",
        })
        assigned_count += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["track_id", "jersey", "name", "player_id", "team", "source", "confidence", "status"]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        # sort by status (assigned first), then by jersey
        rows.sort(key=lambda r: (r["status"] != "assigned", r["jersey"], int(r["track_id"])))
        w.writerows(rows)

    print(f"[assign_players] {assigned_count} assigned, {review_count} need review, {skipped_short} short tracks skipped")
    if assigned_count:
        # collapse to player view too
        by_player: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            if r["status"] == "assigned":
                by_player[r["name"]].append(int(r["track_id"]))
        for name, tids in sorted(by_player.items()):
            tids_s = ", ".join(map(str, tids[:6])) + (f" …(+{len(tids) - 6})" if len(tids) > 6 else "")
            print(f"  {name:<28} tracks: {tids_s}")
    print(f"[assign_players] wrote {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", type=Path, default=Path("roster.yaml"))
    parser.add_argument("--tracks", type=Path, default=Path("output/tracks.csv"))
    parser.add_argument("--jerseys", type=Path, default=Path("output/jerseys.csv"))
    parser.add_argument("--out", type=Path, default=Path("output/assignments.csv"))
    parser.add_argument("--min-frames", type=int, default=30, help="ignore tracks shorter than this")
    parser.add_argument("--min-conf", type=float, default=0.4, help="min OCR vote ratio to auto-assign")
    args = parser.parse_args()
    run(args.roster, args.tracks, args.jerseys, args.out, args.min_frames, args.min_conf)


if __name__ == "__main__":
    main()
