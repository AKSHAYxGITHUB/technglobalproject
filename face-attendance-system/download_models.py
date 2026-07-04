"""Download the pretrained ONNX models from the OpenCV model zoo.

Run once after cloning:  python download_models.py

Fetches YuNet (face detection, ~230 KB) and SFace (face embeddings,
~37 MB) into models/ and verifies both actually load in OpenCV.
"""

import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Primary URLs plus the media.githubusercontent mirror, because the
# raw.githubusercontent path occasionally serves a Git LFS pointer
# instead of the model file itself.
MODELS = {
    "face_detection_yunet_2023mar.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ],
    "face_recognition_sface_2021dec.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
        "models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ],
}

MIN_SIZE = 100 * 1024  # anything smaller is an LFS pointer, not a model


def fetch(url, target):
    """Fetch a URL, falling back to curl when urllib's SSL check fails.

    Corporate proxies and antivirus tools that intercept TLS often break
    Python's certificate verification while the system curl still works
    (curl uses the Windows certificate store).
    """
    try:
        urllib.request.urlretrieve(url, target)
        return True
    except OSError as exc:
        print(f"  urllib failed ({exc}), retrying with curl")
    result = subprocess.run(
        ["curl", "-sL", "--ssl-no-revoke", "-o", str(target), url])
    return result.returncode == 0


def download(filename, urls):
    target = MODELS_DIR / filename
    if target.exists() and target.stat().st_size > MIN_SIZE:
        print(f"{filename} already present, skipping")
        return

    for url in urls:
        print(f"Downloading {filename} ...")
        if not fetch(url, target):
            print(f"  failed from {url.split('/')[2]}")
            continue
        if target.exists() and target.stat().st_size > MIN_SIZE:
            print(f"  ok ({target.stat().st_size / 1e6:.1f} MB)")
            return
        print("  got an LFS pointer instead of the model, trying mirror")
    sys.exit(f"Could not download {filename}. Fetch it manually from the "
             "opencv_zoo repository and place it in models/.")


def verify():
    det = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
    rec = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
    cv2.FaceDetectorYN.create(str(det), "", (320, 320))
    cv2.FaceRecognizerSF.create(str(rec), "")
    print("Both models load correctly in OpenCV.")


if __name__ == "__main__":
    MODELS_DIR.mkdir(exist_ok=True)
    for name, urls in MODELS.items():
        download(name, urls)
    verify()
