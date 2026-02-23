"""
Real-time driver drowsiness detection demo.
Usage: python run_inference.py --model models/best.pt --source 0
       python run_inference.py --model models/best.pt --source path/to/video.mp4
"""

import argparse
import time

import cv2

from src.inference import DrowsinessInference
from src.temporal import PERCLOSAggregator


def main():
    parser = argparse.ArgumentParser(description="Run drowsiness detection on webcam or video")
    parser.add_argument("--model", type=str, default="models/best.pt", help="Path to checkpoint")
    parser.add_argument("--source", type=str, default="0", help="Webcam index (0) or video path")
    parser.add_argument("--window_sec", type=float, default=5.0, help="PERCLOS rolling window (seconds)")
    parser.add_argument("--perclos_threshold", type=float, default=0.3, help="PERCLOS threshold for drowsy alert")
    parser.add_argument("--fps_estimate", type=float, default=20.0, help="FPS for window size (or measured)")
    parser.add_argument("--no_display", action="store_true", help="Do not show window (e.g. headless)")
    parser.add_argument("--output", type=str, default="", help="Optional output video path")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Could not open video source:", args.source)
        return

    pipeline = DrowsinessInference(args.model)
    temporal = PERCLOSAggregator(
        window_seconds=args.window_sec,
        fps=args.fps_estimate,
        perclos_threshold=args.perclos_threshold,
    )

    out_writer = None
    fps_start = time.perf_counter()
    fps_frames = 0
    fps_value = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Measure FPS
        fps_frames += 1
        if fps_frames >= 30:
            elapsed = time.perf_counter() - fps_start
            fps_value = fps_frames / elapsed if elapsed > 0 else 0
            fps_frames = 0
            fps_start = time.perf_counter()
        if args.fps_estimate <= 0 and fps_value > 0:
            temporal.fps = fps_value

        is_closed, eye_rois, face_bbox = pipeline.process_frame(frame)
        temporal.update(1 if is_closed else 0)  # treat no-face as open (0)
        drowsy = temporal.is_drowsy()

        # Draw
        if face_bbox is not None:
            x, y, w, h = face_bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for (ex, ey, ew, eh) in eye_rois:
            cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 1)

        label = "DROWSY" if drowsy else "OK"
        color = (0, 0, 255) if drowsy else (0, 255, 0)
        cv2.putText(frame, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        cv2.putText(frame, f"PERCLOS: {temporal.perclos():.2f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        # Debug: frame-level model prediction (remove when done)
        frame_label = "NO FACE" if is_closed is None else ("CLOSED" if is_closed else "OPEN")
        cv2.putText(frame, f"Frame: {frame_label}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1)
        cv2.putText(frame, f"FPS: {fps_value:.1f}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

        if out_writer is None and args.output:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            h, w = frame.shape[:2]
            out_writer = cv2.VideoWriter(args.output, fourcc, args.fps_estimate or 20, (w, h))
        if out_writer is not None:
            out_writer.write(frame)

        if not args.no_display:
            cv2.imshow("Drowsiness Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if out_writer is not None:
        out_writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
