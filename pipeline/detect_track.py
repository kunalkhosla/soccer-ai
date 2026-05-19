"""Player detection + tracking on a video file.

Runs YOLOv11 with ByteTrack on every frame, writes:
  - output/tracks.csv : frame, track_id, x1, y1, x2, y2, conf
  - output/annotated.mp4 : video with bounding boxes + track IDs burned in
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

PERSON_CLASS_ID = 0  # COCO class for "person"


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def color_for_id(track_id: int) -> tuple[int, int, int]:
    # Deterministic-ish color from id; BGR for cv2.
    rng = (track_id * 2654435761) & 0xFFFFFFFF
    return (rng & 0xFF, (rng >> 8) & 0xFF, (rng >> 16) & 0xFF)


def run(video_path: Path, model_name: str, out_dir: Path, conf: float, imgsz: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "tracks.csv"
    annotated_path = out_dir / "annotated.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    device = pick_device()
    print(f"[detect_track] video={video_path.name} {width}x{height}@{fps:.1f}fps frames={total_frames} device={device}")

    model = YOLO(model_name)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (width, height))

    csv_f = csv_path.open("w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "conf"])

    # stream=True yields a generator, one Result per frame; persist=True keeps tracker state across calls
    results = model.track(
        source=str(video_path),
        tracker="bytetrack.yaml",
        classes=[PERSON_CLASS_ID],
        conf=conf,
        imgsz=imgsz,
        device=device,
        stream=True,
        persist=True,
        verbose=False,
    )

    frame_idx = 0
    n_detections = 0
    unique_ids: set[int] = set()

    for result in results:
        frame = result.orig_img.copy()
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.int().cpu().numpy()
            for (x1, y1, x2, y2), c, tid in zip(xyxy, confs, ids):
                tid_i = int(tid)
                unique_ids.add(tid_i)
                n_detections += 1
                csv_w.writerow([frame_idx, tid_i, f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}", f"{c:.3f}"])
                color = color_for_id(tid_i)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"#{tid_i}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (int(x1), int(y1) - th - 6), (int(x1) + tw + 6, int(y1)), color, -1)
                cv2.putText(frame, label, (int(x1) + 3, int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        writer.write(frame)
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"[detect_track] frame {frame_idx}/{total_frames or '?'}  detections={n_detections}  unique_ids={len(unique_ids)}")

    writer.release()
    csv_f.close()
    print(f"[detect_track] done. frames={frame_idx} detections={n_detections} unique_ids={len(unique_ids)}")
    print(f"[detect_track] csv      -> {csv_path}")
    print(f"[detect_track] annotated -> {annotated_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path, help="path to input video")
    parser.add_argument("--model", default="yolo11n.pt", help="ultralytics model (yolo11n/s/m/l/x.pt)")
    parser.add_argument("--out", type=Path, default=Path("output"), help="output directory")
    parser.add_argument("--conf", type=float, default=0.35, help="confidence threshold")
    parser.add_argument("--imgsz", type=int, default=960, help="inference image size")
    args = parser.parse_args()
    run(args.video, args.model, args.out, args.conf, args.imgsz)


if __name__ == "__main__":
    main()
