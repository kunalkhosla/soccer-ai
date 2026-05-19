"""Demo-mode assignment: take the N longest tracks and map them to roster
entries sequentially. Simulates what an admin would do in the review UI when
jersey OCR can't read the numbers (e.g. Veo footage at 720p with small players).

Output is assignments.csv in the same shape as pipeline.assign_players writes.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import yaml


def run(roster_path: Path, tracks_csv: Path, assignments_csv: Path | None, out_csv: Path, top_n: int) -> None:
    roster = yaml.safe_load(roster_path.read_text())["players"]

    # which tracks are already confidently assigned?
    already_assigned: set[int] = set()
    existing_rows: list[dict] = []
    if assignments_csv and assignments_csv.exists():
        with assignments_csv.open() as f:
            for row in csv.DictReader(f):
                existing_rows.append(row)
                if row.get("status") == "assigned":
                    already_assigned.add(int(row["track_id"]))
    already_used_players: set[str] = {r.get("player_id", "") for r in existing_rows if r.get("status") == "assigned"}

    counts = Counter()
    with tracks_csv.open() as f:
        for row in csv.DictReader(f):
            counts[int(row["track_id"])] += 1

    # only consider unassigned tracks
    unassigned = [tid for tid, _ in counts.most_common() if tid not in already_assigned]
    # only use roster entries not already taken
    available_roster = [p for p in roster if p["id"] not in already_used_players]

    to_assign = unassigned[:top_n]
    n = min(len(to_assign), len(available_roster))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["track_id", "jersey", "name", "player_id", "team", "source", "confidence", "status"]
    new_rows = []
    for i in range(n):
        tid = to_assign[i]
        p = available_roster[i]
        new_rows.append({
            "track_id": tid,
            "jersey": p["jersey"],
            "name": p["name"],
            "player_id": p["id"],
            "team": p.get("team", ""),
            "source": "demo_manual",
            "confidence": "1.00",
            "status": "assigned",
        })

    # merge: existing rows first, then new ones (no duplicates)
    existing_by_tid = {int(r["track_id"]): r for r in existing_rows}
    for row in new_rows:
        existing_by_tid[int(row["track_id"])] = row
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(existing_by_tid.values())

    print(f"[demo_assign] added {n} demo assignments (skipped {len(already_assigned)} already assigned). wrote {out_csv}")
    for i in range(n):
        p = available_roster[i]
        tid = to_assign[i]
        print(f"  track {tid:>5}  →  #{p['jersey']:<3} {p['name']}  ({p.get('team','')})  [{counts[tid]} frames]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", type=Path, default=Path("roster.yaml"))
    parser.add_argument("--tracks", type=Path, default=Path("output/tracks.csv"))
    parser.add_argument("--out", type=Path, default=Path("output/assignments.csv"))
    parser.add_argument("--existing", type=Path, default=None, help="existing assignments.csv to extend (not overwrite)")
    parser.add_argument("--top", type=int, default=11, help="how many longest unassigned tracks to assign")
    args = parser.parse_args()
    run(args.roster, args.tracks, args.existing, args.out, args.top)


if __name__ == "__main__":
    main()
