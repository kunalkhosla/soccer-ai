# soccer-ai

DIY soccer AI tracking & highlights platform. Records a game with a fixed pole-mounted camera, tracks every player with YOLO + ByteTrack, identifies them by jersey number and face, auto-detects team colors, and generates per-player highlight clips.

## How it works

```
Video → detect_track → jersey_ocr → team_detect → assign_players → face_match
                                                                          ↓
                                             render_overlay ← highlight_detector (Gemini)
                                                    ↓
                                              clip_cutter → per-player clips
```

## Setup

```bash
uv sync
cp .env.example .env
# add your GEMINI_API_KEY to .env
```

## Full pipeline

```bash
# 1. grab a sample clip (720p default, use --max-height 2160 for 4K)
uv run python scripts/fetch_sample.py --url "<youtube-url>" --section "00:05:00-00:07:00" --max-height 2160

# 2. detect + track players  →  output/tracks.csv  output/annotated.mp4
uv run python -m pipeline.detect_track samples/sample.mp4 --model yolo11s.pt --imgsz 1280

# 3. OCR jersey numbers per track  →  output/jerseys.csv
uv run python -m pipeline.jersey_ocr samples/sample.mp4

# 4. auto-detect team colors (k-means on jersey HSV)  →  output/palette.json
uv run python -m pipeline.team_detect samples/sample.mp4

# 5. assign roster names to tracks  →  output/assignments.csv
uv run python -m pipeline.assign_players

# 6. face embeddings + propose matches  →  output/embeddings.npz  (augments assignments.csv)
uv run python -m pipeline.face_match samples/sample.mp4

# 7. fill remaining gaps manually (demo / review UI stand-in)
uv run python scripts/demo_assign.py --existing output/assignments.csv

# 8. find highlight moments via Gemini  →  output/highlights.json
uv run python -m pipeline.highlight_detector samples/sample.mp4

# 9. polished halos + name pills  →  output/annotated_halos.mp4  (h264)
uv run python -m pipeline.render_overlay samples/sample.mp4 \
  --palette output/palette.json --min-track-frames 100

# 10. cut per-event clips  →  output/clips/*.mp4
uv run python -m pipeline.clip_cutter samples/sample.mp4
```

## Roster

Edit `roster.yaml` with your team's real names and jersey numbers before running `assign_players`.

## Layout

```
pipeline/
  detect_track.py        YOLOv11 + ByteTrack → tracks.csv + annotated.mp4
  jersey_ocr.py          EasyOCR on torso crops → jerseys.csv
  team_detect.py         HSV k-means → palette.json + team field in assignments
  assign_players.py      roster.yaml + jerseys.csv → assignments.csv
  face_match.py          InsightFace embeddings → augments assignments.csv
  render_overlay.py      FIFA-style halos + PIL pill labels → annotated_halos.mp4
  highlight_detector.py  Gemini video analysis → highlights.json
  clip_cutter.py         ffmpeg clip extraction → clips/
scripts/
  fetch_sample.py        yt-dlp + ffmpeg slice download
  demo_assign.py         manual assignment stand-in (simulates review UI)
roster.yaml              team roster (names + jersey numbers)
samples/                 input videos (gitignored)
output/                  pipeline artifacts (gitignored)
```

## Hardware recommendation

- **Camera**: Insta360 X4 or GoPro Hero 13 on a 5–6m telescoping pole at midfield
- **Processing**: any machine with 8GB+ VRAM (NVIDIA) or Apple Silicon (MPS). CPU works but is ~10× slower.
- **Cloud GPU**: RunPod RTX 3090 (~$0.44/hr) for game-day processing

## Cost estimate

| Item | Cost |
|---|---|
| RunPod GPU (16–24 hrs/mo) | ~$7–11/mo |
| Gemini API (video analysis) | ~$5–15/mo |
| Web VPS (future) | ~$4–7/mo |
| **Total** | **~$16–33/mo** |
