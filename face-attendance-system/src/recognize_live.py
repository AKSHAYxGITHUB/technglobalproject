"""Live attendance from the webcam.

  python -m src.recognize_live
  python -m src.recognize_live --camera 1 --threshold 0.7

Detects and classifies faces every frame, draws labelled boxes, and
marks attendance the first time a person is confidently recognized
each day. Press 'q' to quit.
"""

import argparse
import sys

import cv2

from .attendance import AttendanceLog
from .face_engine import FaceEngine
from .recognize import (DEFAULT_THRESHOLD, KNOWN_COLOR, UNKNOWN_COLOR,
                        annotate, load_classifier, predict)


def run(camera_index=0, threshold=DEFAULT_THRESHOLD, detector="yunet"):
    engine = FaceEngine(detector=detector)
    bundle = load_classifier()
    log = AttendanceLog()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera_index}. "
                 "Check that a webcam is connected and not in use.")

    # The DB already refuses duplicate marks per day; this set just saves
    # a write attempt on every frame once someone has been marked.
    marked_today = {row[0] for row in log.today()}
    print("Live recognition running - press 'q' in the window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped delivering frames.")
                break

            for face_row, embedding in engine.detect_and_embed(frame):
                name, confidence = predict(bundle, embedding, threshold)
                if name is None:
                    annotate(frame, face_row, "Unknown", UNKNOWN_COLOR)
                    continue
                annotate(frame, face_row, f"{name} ({confidence:.2f})",
                         KNOWN_COLOR)
                if name not in marked_today:
                    if log.mark(name, confidence):
                        print(f"Attendance marked: {name} "
                              f"(confidence {confidence:.2f})")
                    marked_today.add(name)

            cv2.putText(frame, f"present today: {len(marked_today)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.imshow("Attendance - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        log.close()


def main():
    parser = argparse.ArgumentParser(description="Live webcam attendance")
    parser.add_argument("--camera", type=int, default=0,
                        help="camera index (default 0)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"min probability to accept a match "
                             f"(default {DEFAULT_THRESHOLD})")
    parser.add_argument("--detector", choices=["yunet", "haar"], default="yunet",
                        help="face detector backend (default yunet)")
    args = parser.parse_args()
    run(args.camera, args.threshold, args.detector)


if __name__ == "__main__":
    main()
