"""Robustness evaluation for the recognition pipeline.

  python -m src.evaluate --image data/test_images/obama1.jpg --expect barack_obama

Applies a fixed set of perturbations (lighting, blur, rotation, scale)
to a probe image and reports whether detection and identification
survive each one. The numbers in reports/report.md come from this
script, so the results there are reproducible.
"""

import argparse

import cv2
import numpy as np

from .face_engine import FaceEngine
from .recognize import DEFAULT_THRESHOLD, load_classifier, predict


def adjust_gamma(image, gamma):
    table = ((np.arange(256) / 255.0) ** gamma * 255).astype("uint8")
    return cv2.LUT(image, table)


def rotate(image, degrees):
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(image, m, (w, h))


def build_variants(image):
    """Perturbations chosen to mimic real classroom conditions."""
    return {
        "original": image,
        "dark (gamma 2.5)": adjust_gamma(image, 2.5),
        "very dark (gamma 4.0)": adjust_gamma(image, 4.0),
        "bright (gamma 0.4)": adjust_gamma(image, 0.4),
        "gaussian blur 7x7": cv2.GaussianBlur(image, (7, 7), 0),
        "gaussian blur 15x15": cv2.GaussianBlur(image, (15, 15), 0),
        "rotated 15 deg": rotate(image, 15),
        "rotated 30 deg": rotate(image, 30),
        "half resolution": cv2.resize(image, None, fx=0.5, fy=0.5),
        "quarter resolution": cv2.resize(image, None, fx=0.25, fy=0.25),
        "mirrored": cv2.flip(image, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Robustness evaluation")
    parser.add_argument("--image", required=True, help="probe image path")
    parser.add_argument("--expect", required=True,
                        help="expected identity label for the probe")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read {args.image}")

    engine = FaceEngine()
    bundle = load_classifier()

    print(f"Probe: {args.image}  expected: {args.expect}  "
          f"threshold: {args.threshold}\n")
    print(f"{'condition':<24} {'detected':<9} {'predicted':<16} "
          f"{'conf':<6} result")
    correct = total = 0
    for label, variant in build_variants(image).items():
        detections = engine.detect_and_embed(variant)
        total += 1
        if not detections:
            print(f"{label:<24} {'no':<9} {'-':<16} {'-':<6} MISS (no face)")
            continue
        # Evaluate on the largest detected face
        row, emb = max(detections, key=lambda d: d[0][2] * d[0][3])
        name, conf = predict(bundle, emb, args.threshold)
        shown = name if name else "Unknown"
        # --expect Unknown lets us verify un-enrolled faces stay rejected
        ok = shown == args.expect
        correct += ok
        print(f"{label:<24} {'yes':<9} {shown:<16} {conf:<6.2f} "
              f"{'OK' if ok else 'MISS'}")
    print(f"\n{correct}/{total} conditions identified correctly")


if __name__ == "__main__":
    main()
