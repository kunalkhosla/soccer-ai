"""Burn polished FIFA-style halos + name pills onto a video.

Reads tracks.csv (required). Optionally reads assignments.csv to label players
by real name + jersey number; falls back to jerseys.csv, then to "#track_id".

Styling:
  - Layered halo: wide soft outer glow + bright thin inner ring at feet.
  - Pill label above each player with drop shadow, rendered with PIL/Helvetica.
  - Team-aware colors: assignment rows can specify a team (e.g. "home"/"away")
    that picks from the palette below. --highlight-track wins → gold.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Fallback BGR palette used when no palette.json is present.
_DEFAULT_TEAM_COLORS = {
    "home":  (255, 200, 60),
    "away":  (90, 90, 240),
    "gk":    (255, 255, 255),
    "ref":   (255, 255, 255),
    None:    (255, 200, 60),
}
GOLD = (60, 200, 255)


def load_palette(palette_path: Path | None) -> dict:
    if palette_path and palette_path.exists():
        raw = json.loads(palette_path.read_text())
        # stored as [B,G,R] lists → convert to tuples
        palette = {k: tuple(v) for k, v in raw.items()}
        palette[None] = palette.get("home", _DEFAULT_TEAM_COLORS[None])
        print(f"[render_overlay] loaded palette from {palette_path}")
        return palette
    return _DEFAULT_TEAM_COLORS
GLOW_ALPHA_OUTER = 0.55
GLOW_ALPHA_INNER = 0.85
LABEL_BG = (24, 24, 28)
LABEL_TEXT = (255, 255, 255)
SHADOW = (0, 0, 0)


def _find_font_path() -> str | None:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",            # macOS
        "/System/Library/Fonts/Supplemental/HelveticaNeue.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


_FONT_PATH = _find_font_path()


def _load_font(size: int) -> ImageFont.ImageFont:
    if _FONT_PATH:
        try:
            return ImageFont.truetype(_FONT_PATH, size, index=0)
        except OSError:
            pass
    return ImageFont.load_default()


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


def load_labels(assignments: Path | None, jerseys: Path | None) -> tuple[dict[int, str], dict[int, str]]:
    """Return (track_id → display_label, track_id → team_key)."""
    labels: dict[int, str] = {}
    teams: dict[int, str] = {}
    if assignments and assignments.exists():
        with assignments.open() as f:
            for row in csv.DictReader(f):
                tid = int(row["track_id"])
                name = row.get("name") or ""
                jersey = row.get("jersey") or ""
                team = row.get("team") or ""
                if name and jersey:
                    labels[tid] = f"{name}  #{jersey}"
                elif jersey:
                    labels[tid] = f"#{jersey}"
                if team:
                    teams[tid] = team
        return labels, teams
    if jerseys and jerseys.exists():
        with jerseys.open() as f:
            for row in csv.DictReader(f):
                labels[int(row["track_id"])] = f"#{row['jersey_num']}"
    return labels, teams


def draw_fifa_halo(frame, x1, y1, x2, y2, color, highlight: bool):
    """Outer soft glow + inner crisp ring at the player's feet."""
    h_frame, w_frame = frame.shape[:2]
    cx = (x1 + x2) / 2.0
    cy = float(y2)
    half_w = max(10.0, (x2 - x1) / 2.0)

    outer_rx = int(half_w * (1.35 if highlight else 1.15))
    outer_ry = max(5, int(outer_rx * 0.34))
    inner_rx = int(outer_rx * 0.72)
    inner_ry = max(3, int(outer_ry * 0.7))

    pad = max(outer_rx, outer_ry) + 14
    x0 = max(0, int(cx - pad)); y0 = max(0, int(cy - pad))
    x1c = min(w_frame, int(cx + pad)); y1c = min(h_frame, int(cy + pad))
    if x1c <= x0 or y1c <= y0:
        return
    roi = frame[y0:y1c, x0:x1c]
    h_roi, w_roi = roi.shape[:2]
    cxr, cyr = int(cx - x0), int(cy - y0)

    # 1) Outer glow: filled wide ellipse, heavy blur, soft alpha
    glow = np.zeros((h_roi, w_roi, 3), dtype=np.uint8)
    cv2.ellipse(glow, (cxr, cyr), (outer_rx, outer_ry), 0, 0, 360, color, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=outer_rx * 0.45, sigmaY=outer_ry * 0.7)
    mask = (glow.max(axis=2, keepdims=True) / 255.0) * GLOW_ALPHA_OUTER
    roi[:] = (roi.astype(np.float32) * (1 - mask) + glow.astype(np.float32) * mask).astype(np.uint8)

    # 2) Inner crisp ring (slightly brighter color)
    bright = tuple(min(255, int(c + 35)) for c in color)
    cv2.ellipse(roi, (cxr, cyr), (inner_rx, inner_ry), 0, 0, 360, bright, thickness=2, lineType=cv2.LINE_AA)
    # 3) Tiny core dot for emphasis
    cv2.ellipse(roi, (cxr, cyr), (max(2, inner_rx // 6), max(2, inner_ry // 3)), 0, 0, 360, bright, thickness=-1, lineType=cv2.LINE_AA)

    frame[y0:y1c, x0:x1c] = roi


def _rounded_rect(draw: ImageDraw.ImageDraw, xy, radius, fill):
    """Pillow has Image.rounded_rectangle on newer versions; this is a safe fallback."""
    try:
        draw.rounded_rectangle(xy, radius=radius, fill=fill)
    except AttributeError:
        x0, y0, x1, y1 = xy
        draw.rectangle((x0 + radius, y0, x1 - radius, y1), fill=fill)
        draw.rectangle((x0, y0 + radius, x1, y1 - radius), fill=fill)
        draw.pieslice((x0, y0, x0 + 2 * radius, y0 + 2 * radius), 180, 270, fill=fill)
        draw.pieslice((x1 - 2 * radius, y0, x1, y0 + 2 * radius), 270, 360, fill=fill)
        draw.pieslice((x0, y1 - 2 * radius, x0 + 2 * radius, y1), 90, 180, fill=fill)
        draw.pieslice((x1 - 2 * radius, y1 - 2 * radius, x1, y1), 0, 90, fill=fill)


def draw_label_pill(frame, text: str, cx_anchor: int, y_anchor: int, accent_bgr, font, highlight: bool):
    """Draw a polished pill label centered horizontally at cx_anchor, above y_anchor.
    Pillow is used for crisp text; we composite back to cv2."""
    if not text:
        return
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    pad_x, pad_y = 10, 5
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(text, font=font)

    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2
    x0 = int(cx_anchor - box_w / 2)
    y0 = int(y_anchor - box_h - 8)
    x1 = x0 + box_w
    y1 = y0 + box_h
    radius = box_h // 2

    # Shadow
    _rounded_rect(draw, (x0 + 2, y0 + 3, x1 + 2, y1 + 3), radius=radius, fill=(0, 0, 0, 130))
    # Background pill (slightly tinted by accent)
    bg = (LABEL_BG[2], LABEL_BG[1], LABEL_BG[0], 220)  # convert BGR→RGB and add alpha
    _rounded_rect(draw, (x0, y0, x1, y1), radius=radius, fill=bg)
    # Accent dot at left
    accent_rgb = (accent_bgr[2], accent_bgr[1], accent_bgr[0], 255)
    dot_r = box_h // 5
    dot_cx = x0 + pad_x // 2 + dot_r
    dot_cy = (y0 + y1) // 2
    draw.ellipse((dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r), fill=accent_rgb)
    # Text
    text_x = x0 + pad_x + (dot_r * 2 + 4 if not highlight else 0)
    text_y = y0 + pad_y - (bbox[1] if "bbox" in dir() else 0)
    # If highlighted, prefix a star and skip the dot
    if highlight:
        text = "★ " + text
    draw.text((text_x, y0 + pad_y), text, font=font, fill=(*LABEL_TEXT, 255))

    composed = Image.alpha_composite(img, overlay).convert("RGB")
    frame[:] = cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def _track_lengths(tracks_by_frame) -> dict[int, int]:
    counts: dict[int, int] = {}
    for items in tracks_by_frame.values():
        for tid, *_ in items:
            counts[tid] = counts.get(tid, 0) + 1
    return counts


def run(
    video_path: Path,
    tracks_csv: Path,
    assignments_csv: Path | None,
    jerseys_csv: Path | None,
    out_path: Path,
    highlight_track: int | None,
    font_size: int,
    palette_path: Path | None = None,
    min_track_frames: int = 100,
) -> None:
    import subprocess
    TEAM_COLORS = load_palette(palette_path)
    tracks_by_frame = load_tracks_by_frame(tracks_csv)
    track_lens = _track_lengths(tracks_by_frame)
    labels, teams = load_labels(assignments_csv, jerseys_csv)

    # Only show label pill for named players (label contains at least one letter)
    named_tracks: set[int] = {tid for tid, lbl in labels.items() if any(c.isalpha() for c in lbl)}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    font = _load_font(font_size)
    halo_tracks = {tid for tid, n in track_lens.items() if n >= min_track_frames}
    print(f"[render_overlay] {width}x{height}@{fps:.1f}fps frames={total}")
    print(f"[render_overlay] halo tracks (≥{min_track_frames} frames): {len(halo_tracks)}  named: {len(named_tracks)}")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_dets = tracks_by_frame.get(frame_idx, ())

        # Pass 1: halos — only for long-lived tracks
        for track_id, x1, y1, x2, y2 in frame_dets:
            if track_id not in halo_tracks:
                continue
            highlighted = highlight_track is not None and track_id == highlight_track
            team_key = teams.get(track_id)
            color = GOLD if highlighted else TEAM_COLORS.get(team_key, TEAM_COLORS.get(None, (255, 200, 60)))
            draw_fifa_halo(frame, x1, y1, x2, y2, color, highlighted)

        # Pass 2: pill labels — only for named/assigned players
        label_dets = [(tid, x1, y1, x2, y2) for tid, x1, y1, x2, y2 in frame_dets if tid in named_tracks]
        if label_dets:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            for track_id, x1, y1, x2, y2 in label_dets:
                highlighted = highlight_track is not None and track_id == highlight_track
                team_key = teams.get(track_id)
                accent = GOLD if highlighted else TEAM_COLORS.get(team_key, TEAM_COLORS.get(None, (255, 200, 60)))
                text = labels[track_id]
                if highlighted:
                    text = "★ " + text

                try:
                    tb = draw.textbbox((0, 0), text, font=font)
                    tw, th, by = tb[2] - tb[0], tb[3] - tb[1], tb[1]
                except AttributeError:
                    tw, th, by = *draw.textsize(text, font=font), 0

                pad_x, pad_y = 10, 5
                box_w, box_h = tw + pad_x * 2, th + pad_y * 2
                cx_anchor = int((x1 + x2) / 2)
                x0p = int(cx_anchor - box_w / 2)
                y0p = int(y1 - box_h - 10)
                if y0p < 2:
                    y0p = int(y2 + 4)
                x1p, y1p = x0p + box_w, y0p + box_h
                radius = box_h // 2

                _rounded_rect(draw, (x0p + 2, y0p + 3, x1p + 2, y1p + 3), radius=radius, fill=(0, 0, 0, 130))
                _rounded_rect(draw, (x0p, y0p, x1p, y1p), radius=radius, fill=(LABEL_BG[2], LABEL_BG[1], LABEL_BG[0], 220))
                accent_rgb = (accent[2], accent[1], accent[0], 255)
                dot_r = box_h // 5
                dot_cx = x0p + pad_x // 2 + dot_r
                draw.ellipse((dot_cx - dot_r, (y0p + y1p) // 2 - dot_r,
                              dot_cx + dot_r, (y0p + y1p) // 2 + dot_r), fill=accent_rgb)
                draw.text((x0p + pad_x + dot_r * 2 + 4, y0p + pad_y - by),
                          text, font=font, fill=(255, 255, 255, 255))

            frame[:] = cv2.cvtColor(np.array(Image.alpha_composite(img, overlay).convert("RGB")), cv2.COLOR_RGB2BGR)

        writer.write(frame)
        frame_idx += 1
        if frame_idx % 60 == 0:
            print(f"[render_overlay] frame {frame_idx}/{total or '?'}")

    writer.release()
    cap.release()

    # Re-encode to h264 — fixes codec artefacts and shrinks file ~10×
    print(f"[render_overlay] re-encoding to h264 → {out_path}")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_path),
         "-c:v", "libx264", "-crf", "20", "-preset", "fast",
         "-movflags", "+faststart", str(out_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    tmp_path.unlink(missing_ok=True)
    print(f"[render_overlay] done → {out_path}  ({out_path.stat().st_size // 1_000_000} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--tracks", type=Path, default=Path("output/tracks.csv"))
    parser.add_argument("--assignments", type=Path, default=Path("output/assignments.csv"))
    parser.add_argument("--jerseys", type=Path, default=Path("output/jerseys.csv"))
    parser.add_argument("--out", type=Path, default=Path("output/annotated_halos.mp4"))
    parser.add_argument("--highlight-track", type=int, default=None)
    parser.add_argument("--font-size", type=int, default=22)
    parser.add_argument("--palette", type=Path, default=None, help="palette.json from team_detect.py")
    parser.add_argument("--min-track-frames", type=int, default=100,
                        help="only draw halos for tracks this long (filters spectators/noise)")
    args = parser.parse_args()
    run(args.video, args.tracks, args.assignments, args.jerseys, args.out,
        args.highlight_track, args.font_size, args.palette, args.min_track_frames)


if __name__ == "__main__":
    main()
