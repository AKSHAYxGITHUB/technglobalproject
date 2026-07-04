"""Build the enrollment embedding dataset.

Two ways to enroll people:

  Folder mode (default):
      python -m src.enroll
    Scans data/faces/<person_name>/*.jpg, extracts one embedding per
    photo and writes everything to data/embeddings.npz.

  Capture mode:
      python -m src.enroll --capture "Jane Doe" --num 15
    Grabs frames from the default webcam, saves face crops into
    data/faces/jane_doe/ and then rebuilds the embedding dataset.

Either way, run 'python -m src.train_classifier' afterwards so the
classifier picks up the new identities.
"""

import argparse
import sys
import time

import cv2
import numpy as np

from .attendance import AttendanceLog
from .face_engine import PROJECT_ROOT, FaceEngine

FACES_DIR = PROJECT_ROOT / "data" / "faces"
EMBEDDINGS_FILE = PROJECT_ROOT / "data" / "embeddings.npz"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_dataset(detector="yunet"):
    """Embed every enrollment photo and save the dataset to disk.

    Returns (embeddings, labels). Photos where no face is found are
    reported and skipped so one bad file cannot block enrollment.
    """
    engine = FaceEngine(detector=detector)
    embeddings, labels = [], []
    skipped = []

    person_dirs = sorted(d for d in FACES_DIR.iterdir() if d.is_dir())
    if not person_dirs:
        sys.exit(f"No person folders found in {FACES_DIR}. Add photos first.")

    for person_dir in person_dirs:
        name = person_dir.name
        count = 0
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(img_path))
            if image is None:
                skipped.append((img_path, "could not read file"))
                continue
            face = FaceEngine.largest_face(engine.detect(image))
            if face is None:
                skipped.append((img_path, "no face detected"))
                continue
            embeddings.append(engine.embed(image, face))
            labels.append(name)
            count += 1
        print(f"  {name}: {count} embeddings")

    for path, reason in skipped:
        print(f"  warning: skipped {path.name} ({reason})")

    if not embeddings:
        sys.exit("No embeddings extracted - check your enrollment photos.")

    embeddings = np.vstack(embeddings)
    np.savez(EMBEDDINGS_FILE, embeddings=embeddings, labels=np.array(labels))
    print(f"Saved {len(labels)} embeddings for "
          f"{len(set(labels))} people to {EMBEDDINGS_FILE}")

    # Register everyone on the attendance roster now, so the dashboard
    # counts enrolled students who have never been marked present.
    log = AttendanceLog()
    for name in sorted(set(labels)):
        log.register_student(name)
    log.close()

    return embeddings, labels


def capture_from_webcam(name, num_frames=15, camera_index=0):
    """Capture enrollment photos for one person from the webcam.

    Saves face crops (with margin) so the folder can be re-embedded
    later. Requires a working camera; frames without exactly one face
    are ignored to avoid enrolling bystanders.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera_index}. "
                 "Check that a webcam is connected and not in use.")

    # Create the person folder only once the camera is confirmed working,
    # so a failed capture does not leave an empty folder behind.
    folder = FACES_DIR / name.strip().lower().replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)

    engine = FaceEngine()
    saved = 0
    print(f"Capturing {num_frames} photos for '{name}'. "
          "Look at the camera; press 'q' to stop early.")
    try:
        while saved < num_frames:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped delivering frames.")
                break

            faces = engine.detect(frame)
            display = frame.copy()
            for row in faces:
                x, y, w, h = FaceEngine.box(row)
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(display, f"saved {saved}/{num_frames}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
            cv2.imshow("Enrollment - press q to stop", display)

            if len(faces) == 1:
                x, y, w, h = FaceEngine.box(faces[0])
                # Keep some context around the face so alignment still
                # has landmarks to work with when we re-embed the crop.
                m = int(0.3 * max(w, h))
                y0, y1 = max(y - m, 0), min(y + h + m, frame.shape[0])
                x0, x1 = max(x - m, 0), min(x + w + m, frame.shape[1])
                out = folder / f"{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(out), frame[y0:y1, x0:x1])
                saved += 1
                time.sleep(0.3)  # space captures out for varied poses

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} photos to {folder}")
    if saved:
        print("Rebuilding embedding dataset...")
        build_dataset()
        # The classifier still only knows the old identities at this point.
        print("Done. Now run 'python -m src.train_classifier' so the "
              f"classifier learns to recognize {name}.")
    elif not any(folder.iterdir()):
        # Nothing captured and nothing there before - don't leave an
        # empty person folder to confuse the next build_dataset run.
        folder.rmdir()


def main():
    parser = argparse.ArgumentParser(description="Enroll people for recognition")
    parser.add_argument("--capture", metavar="NAME",
                        help="capture enrollment photos from the webcam")
    parser.add_argument("--num", type=int, default=15,
                        help="frames to capture in --capture mode (default 15)")
    parser.add_argument("--camera", type=int, default=0,
                        help="camera index for --capture mode (default 0)")
    parser.add_argument("--detector", choices=["yunet", "haar"], default="yunet",
                        help="face detector backend (default yunet)")
    args = parser.parse_args()

    if args.capture:
        capture_from_webcam(args.capture, args.num, args.camera)
    else:
        print(f"Building embeddings from {FACES_DIR} ...")
        build_dataset(detector=args.detector)


if __name__ == "__main__":
    main()
