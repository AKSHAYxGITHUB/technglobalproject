"""Face detection and embedding extraction.

Wraps two pretrained OpenCV models:
  - YuNet (cv2.FaceDetectorYN) for face detection, with a Haar Cascade
    fallback for machines where the ONNX model is unavailable.
  - SFace (cv2.FaceRecognizerSF) for 128-d face embeddings.

SFace is a FaceNet-style deep metric-learning model, so downstream code
can treat its embeddings the same way it would treat FaceNet or dlib
encodings: nearby vectors mean the same person.
"""

from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# YuNet was trained on modest resolutions; very large photos slow it down
# and hurt recall, so we detect on a downscaled copy and map boxes back.
MAX_DETECT_SIDE = 1024


class FaceEngine:
    """Detects faces and extracts 128-d SFace embeddings from images."""

    def __init__(self, detector="yunet", conf_threshold=0.6):
        if not RECOGNIZER_MODEL.exists():
            raise FileNotFoundError(
                f"Missing {RECOGNIZER_MODEL}. Run 'python download_models.py' first."
            )
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")
        self.detector_name = detector

        if detector == "yunet":
            if not DETECTOR_MODEL.exists():
                raise FileNotFoundError(
                    f"Missing {DETECTOR_MODEL}. Run 'python download_models.py' first."
                )
            # Input size is a placeholder; we reset it per image in detect().
            self.detector = cv2.FaceDetectorYN.create(
                str(DETECTOR_MODEL), "", (320, 320), conf_threshold
            )
        elif detector == "haar":
            self.detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        else:
            raise ValueError(f"Unknown detector '{detector}' (use 'yunet' or 'haar')")

    def detect(self, image):
        """Return detected faces as a list of 15-float YuNet-style rows.

        Each row is [x, y, w, h, five landmark x/y pairs, score] in the
        coordinate space of the original image. Haar detections carry no
        landmarks (zeros) and a nominal score of 1.0.
        """
        if image is None or image.size == 0:
            return []

        scale = 1.0
        h, w = image.shape[:2]
        if max(h, w) > MAX_DETECT_SIDE:
            scale = MAX_DETECT_SIDE / max(h, w)
            image = cv2.resize(image, None, fx=scale, fy=scale)

        if self.detector_name == "yunet":
            self.detector.setInputSize((image.shape[1], image.shape[0]))
            _, faces = self.detector.detect(image)
            faces = [] if faces is None else list(faces)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            boxes = self.detector.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            faces = []
            for (x, y, bw, bh) in boxes:
                row = np.zeros(15, dtype=np.float32)
                row[:4] = (x, y, bw, bh)
                row[14] = 1.0
                faces.append(row)

        if scale != 1.0:
            for row in faces:
                row[:14] /= scale  # boxes and landmarks back to original coords
        return faces

    def embed(self, image, face_row):
        """Extract a 128-d embedding for one detected face.

        With YuNet rows the face is aligned using its landmarks before
        embedding, which is what SFace expects. Haar rows have no
        landmarks, so we fall back to a plain crop-and-resize; accuracy
        drops slightly but the pipeline still works.
        """
        if self.detector_name == "yunet":
            crop = self.recognizer.alignCrop(image, face_row)
        else:
            x, y, w, h = self.box(face_row)
            x, y = max(x, 0), max(y, 0)
            crop = image[y : y + h, x : x + w]
            if crop.size == 0:
                raise ValueError("Face box lies outside the image")
            crop = cv2.resize(crop, (112, 112))

        feature = self.recognizer.feature(crop)
        return feature.flatten().astype(np.float32)

    def detect_and_embed(self, image):
        """Convenience: return a list of (face_row, embedding) pairs."""
        results = []
        for row in self.detect(image):
            try:
                results.append((row, self.embed(image, row)))
            except cv2.error:
                # A box clipped at the image border can fail alignment;
                # skip that face rather than kill the whole frame.
                continue
        return results

    @staticmethod
    def box(face_row):
        """Integer (x, y, w, h) from a detection row."""
        x, y, w, h = face_row[:4]
        return int(x), int(y), int(w), int(h)

    @staticmethod
    def largest_face(faces):
        """Pick the biggest detection - useful for enrollment photos."""
        if not faces:
            return None
        return max(faces, key=lambda r: r[2] * r[3])


def normalize(embeddings):
    """L2-normalize embeddings so Euclidean/linear methods behave like cosine.

    SFace is trained with a cosine objective, so comparing unnormalized
    vectors with dot products or Euclidean distance mixes magnitude into
    the similarity. Accepts a single vector or a 2-D batch.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return embeddings / norms
