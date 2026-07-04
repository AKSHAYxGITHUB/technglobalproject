"""Recognize faces in a still image and optionally mark attendance.

Usage:
  python -m src.recognize --image data/test_images/obama1.jpg
  python -m src.recognize --image photo.jpg --mark --threshold 0.7

Writes an annotated copy of the image to output/ and prints one line
per detected face. Faces whose best class probability falls below the
threshold are labelled Unknown and never marked present.
"""

import argparse
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

from .attendance import AttendanceLog
from .face_engine import PROJECT_ROOT, FaceEngine, normalize
from .train_classifier import CLASSIFIER_FILE

OUTPUT_DIR = PROJECT_ROOT / "output"

# Rejection threshold on the classifier's best class probability.
# Chosen from testing on the sample set: enrolled people score > 0.75
# while an un-enrolled face (Jon Snow test image) peaks around 0.5-0.6,
# so 0.60 separates the two with margin. Raise it for stricter matching.
DEFAULT_THRESHOLD = 0.60

KNOWN_COLOR = (80, 175, 76)    # green boxes for recognized faces
UNKNOWN_COLOR = (60, 76, 231)  # red for unknowns (BGR)


def load_classifier():
    """Load the trained model and label encoder saved by train_classifier."""
    if not CLASSIFIER_FILE.exists():
        sys.exit(f"{CLASSIFIER_FILE} not found - run "
                 "'python -m src.train_classifier' first.")
    return joblib.load(CLASSIFIER_FILE)


def predict(bundle, embedding, threshold=DEFAULT_THRESHOLD):
    """Classify one embedding. Returns (name_or_None, confidence)."""
    probs = bundle["model"].predict_proba(normalize(embedding).reshape(1, -1))[0]
    best = int(np.argmax(probs))
    confidence = float(probs[best])
    if confidence < threshold:
        return None, confidence
    return bundle["encoder"].classes_[best], confidence


def annotate(image, face_row, label, color):
    """Draw one labelled face box on the image in place."""
    x, y, w, h = FaceEngine.box(face_row)
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    text_y = y - 8 if y > 20 else y + h + 20
    cv2.putText(image, label, (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def recognize_image(image_path, threshold=DEFAULT_THRESHOLD, mark=False,
                    detector="yunet"):
    """Run the full pipeline on one image. Returns a list of result dicts."""
    image = cv2.imread(str(image_path))
    if image is None:
        sys.exit(f"Could not read image: {image_path}")

    engine = FaceEngine(detector=detector)
    bundle = load_classifier()
    log = AttendanceLog() if mark else None

    results = []
    detections = engine.detect_and_embed(image)
    if not detections:
        print(f"No face found in {image_path}")
    for face_row, embedding in detections:
        name, confidence = predict(bundle, embedding, threshold)
        if name is None:
            label = f"Unknown ({confidence:.2f})"
            annotate(image, face_row, label, UNKNOWN_COLOR)
            print(f"  Unknown face (best score {confidence:.2f}, "
                  f"below threshold {threshold:.2f})")
        else:
            label = f"{name} ({confidence:.2f})"
            annotate(image, face_row, label, KNOWN_COLOR)
            marked = log.mark(name, confidence) if log else False
            status = "attendance marked" if marked else (
                "already marked today" if log else "recognition only")
            print(f"  {name}: confidence {confidence:.2f} - {status}")
        results.append({"name": name, "confidence": confidence})

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"{Path(image_path).stem}_annotated.jpg"
    cv2.imwrite(str(out_path), image)
    print(f"Annotated image saved to {out_path}")

    if log:
        log.close()
    return results


def main():
    parser = argparse.ArgumentParser(description="Recognize faces in an image")
    parser.add_argument("--image", required=True, help="path to the input image")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"min probability to accept a match "
                             f"(default {DEFAULT_THRESHOLD})")
    parser.add_argument("--mark", action="store_true",
                        help="record attendance for recognized people")
    parser.add_argument("--detector", choices=["yunet", "haar"], default="yunet",
                        help="face detector backend (default yunet)")
    args = parser.parse_args()
    recognize_image(args.image, args.threshold, args.mark, args.detector)


if __name__ == "__main__":
    main()
