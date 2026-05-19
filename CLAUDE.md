# CLAUDE.md

## Project overview

`soccer-ai` is a self-hosted soccer video AI pipeline. It ingests raw match footage, tracks every player using YOLO + ByteTrack, identifies them by jersey OCR + face embeddings, and auto-generates per-player highlight clips via Gemini.

## Codebase map

| Path | Purpose |
|---|---|
| `pipeline/detect_track.py` | YOLO11 + ByteTrack. Outputs `tracks.csv` (frame, track_id, bbox, conf) and `annotated.mp4`. Uses MPS on Apple Silicon, CUDA on NVIDIA, CPU fallback. |
| `pipeline/jersey_ocr.py` | EasyOCR on upper-torso crops. Votes across frames per track → `jerseys.csv`. Requires 4K+ for reliable reads. |
| `pipeline/team_detect.py` | HSV histogram k-means (k=3: home/away/gk) on masked torso crops (grass pixels excluded). Writes `palette.json` + updates `assignments.csv` team field. |
| `pipeline/assign_players.py` | Joins `tracks.csv` + `jerseys.csv` + `roster.yaml` → `assignments.csv` with status: assigned / needs_review / unknown_jersey. |
| `pipeline/face_match.py` | InsightFace buffalo_l embeddings per track. Builds reference bank from assigned tracks, proposes cosine-similarity matches for unassigned ones. |
| `pipeline/render_overlay.py` | FIFA-style layered halos (cv2) + Helvetica pill labels (PIL). Reads `palette.json` for team colors. Only draws halos for tracks ≥ `--min-track-frames`. Labels only for named players. Re-encodes to h264 via ffmpeg. |
| `pipeline/highlight_detector.py` | Uploads video chunks to Gemini Files API, prompts for highlight timestamps, writes `highlights.json`. |
| `pipeline/clip_cutter.py` | ffmpeg `-ss`/`-to` clip extraction from `highlights.json`. |
| `scripts/fetch_sample.py` | yt-dlp slice download (`--section`) + ffmpeg trim. Use `--max-height 2160` for 4K. |
| `scripts/demo_assign.py` | Maps top-N longest tracks to roster entries — simulates the admin review UI for cases where OCR can't read numbers. Additive: preserves existing assignments. |
| `roster.yaml` | Team roster: name, jersey, team (home/away/ref). Edit this before each season. |

## Architecture principles

- **Tracks are unstable; players are stable.** `track_id` changes whenever a player is occluded or a camera cut happens. The pipeline exists to collapse many `track_id`s into one `player_id`. Never display raw track IDs to end users.
- **Flow is code; language models phrase and classify.** State machine / pipeline order is hardcoded in Python. Gemini and Claude are called only for text generation (highlight descriptions) and video understanding (timestamp extraction). They don't control pipeline flow.
- **Local models for privacy-sensitive tasks.** Jersey OCR (EasyOCR), face embeddings (InsightFace), and player detection (YOLO) all run locally. Only non-PII video chunks go to Gemini.
- **4K is necessary for jersey OCR.** At 720p, jersey numbers are ~15px tall — EasyOCR can't read them. At 4K with a pole cam, jerseys are ~80-120px and OCR achieves ~80% hit rate.

## Data flow

```
tracks.csv      → jersey_ocr.py   → jerseys.csv
tracks.csv      → team_detect.py  → palette.json + assignments.csv (team field)
jerseys.csv +
roster.yaml     → assign_players  → assignments.csv (name + player_id)
tracks.csv +
assignments.csv → face_match.py   → assignments.csv (augmented) + embeddings.npz
video +
tracks.csv +
assignments.csv +
palette.json    → render_overlay  → annotated_halos.mp4
video           → highlight_det.  → highlights.json
video +
highlights.json → clip_cutter     → clips/
```

## Key files NOT to commit

- `.env` — contains GEMINI_API_KEY
- `samples/` — raw video files
- `output*/` — pipeline artifacts (large)
- `*.pt` — YOLO model weights (auto-downloaded)

## Running on a new clip

1. Edit `roster.yaml` with the real team roster.
2. Run `fetch_sample.py` with `--max-height 2160` to get a 4K slice.
3. Run `detect_track` with `--model yolo11s.pt --imgsz 1280`.
4. Run the rest of the pipeline in order (steps 3–10 in README).
5. If jersey OCR doesn't assign enough players, use `demo_assign.py` or build the admin review UI.

## Known limitations / next steps

- **Face matching requires ≥2 assigned tracks to build a reference bank.** First run is bootstrap-only.
- **InsightFace model init is slow on CPU** (~5–10 min). Runs fast on CUDA; no MPS support yet.
- **team_detect may cluster both teams into the same hue** if they wear similar-colored bibs. Check `palette.json` after running.
- **Admin review UI not built yet** — `demo_assign.py` is the current stand-in.
- **No web app yet** — planned FastAPI + React portal for parents to download clips.
