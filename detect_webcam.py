#!/usr/bin/env python3
"""
Phase 1: YOLOv8 object detection on webcam feed.

Uses the pretrained YOLOv8n model (COCO classes).
COCO doesn't have a 'drone' class, so for testing we detect all objects.
Later we'll swap in a drone-specific model or fine-tune.

Usage:
    uv run detect_webcam.py                  # webcam (device 0)
    uv run detect_webcam.py --source 1       # different camera index
    uv run detect_webcam.py --source video.mp4  # video file
    uv run detect_webcam.py --model yolov8s.pt  # larger model

Press 'q' to quit.
"""

import argparse
import sys
import time

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 webcam/video detector")
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (0,1,...) or path to video file (default: 0)",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model to use (default: yolov8n.pt — smallest/fastest)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="*",
        default=None,
        help="Filter to specific COCO class IDs (e.g. 4 for airplane). "
        "Default: detect all classes.",
    )
    args = parser.parse_args()

    # Load model (downloads automatically on first run)
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video source: {source}")
        sys.exit(1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Source opened: {w}x{h}")
    print("Press 'q' to quit.\n")

    fps_smooth = 0.0
    alpha = 0.1  # EMA smoothing for FPS display

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            print("End of stream / cannot read frame.")
            break

        # Run inference
        results = model(frame, conf=args.conf, classes=args.classes, verbose=False)

        # Draw results on frame
        annotated = results[0].plot()

        # Compute FPS
        dt = time.perf_counter() - t0
        fps_instant = 1.0 / dt if dt > 0 else 0
        fps_smooth = alpha * fps_instant + (1 - alpha) * fps_smooth

        # Print detections to console
        boxes = results[0].boxes
        if len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                print(
                    f"  [{cls_name}] conf={conf:.2f}  "
                    f"bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})  "
                    f"center=({cx:.0f},{cy:.0f})"
                )

        # Overlay FPS
        cv2.putText(
            annotated,
            f"FPS: {fps_smooth:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        cv2.imshow("YOLOv8 Drone Tracker", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
