# Face Recognition Attendance System

A complete attendance pipeline: detect faces, extract deep-learning
embeddings, classify them against enrolled students, and log one
attendance mark per person per day into SQLite - with a Streamlit
dashboard on top for viewing and exporting records.

Built as my major project for the Machine Learning with Python
internship.

## How it works

```
photo / webcam frame
        |
        v
  YuNet face detector  (Haar Cascade available as --detector haar fallback)
        |
        v
  landmark alignment + crop (112x112)
        |
        v
  SFace embedding model  ->  128-d face embedding
        |
        v
  SVM classifier (probability output, KNN also trained and compared)
        |
        +-- best probability < 0.60  ->  "Unknown", nothing logged
        |
        v
  AttendanceLog (SQLite)  ->  one row per person per day
        |
        v
  Streamlit dashboard  ->  metrics, charts, CSV export
```

### Why OpenCV models instead of dlib / face_recognition

The classic tutorial stack for this task is `face_recognition`, which
wraps dlib. dlib has no prebuilt wheels for Python 3.13 on Windows, so
installing it means setting up CMake and a C++ toolchain and compiling
from source - exactly the kind of setup friction an attendance tool
should not have. I deliberately used OpenCV's built-in deep models
instead:

- **YuNet** (`cv2.FaceDetectorYN`) for detection - a modern CNN detector
  that also returns 5 facial landmarks, noticeably more reliable than
  Haar cascades on tilted or poorly lit faces. A Haar Cascade fallback
  (`--detector haar`) is kept for machines that cannot load ONNX models.
- **SFace** (`cv2.FaceRecognizerSF`) for recognition - a FaceNet-style
  deep metric-learning model that maps an aligned face to a 128-d
  embedding where distance means identity.

This is the same architecture the brief asks for (pretrained deep
embeddings + a classical SVM/KNN classifier on top); only the embedding
backbone differs, and everything installs with plain `pip`.

## Project structure

```
face-attendance-system/
  download_models.py      fetches the two ONNX models from the OpenCV zoo
  models/                 YuNet + SFace ONNX files, trained classifier
  data/faces/<name>/      enrollment photos, one folder per person
  data/test_images/       held-out photos used for testing
  data/embeddings.npz     embedding dataset built by enroll.py
  data/attendance.db      SQLite attendance log
  src/
    face_engine.py        detection + alignment + embedding wrapper
    enroll.py             build embeddings from folders or webcam capture
    train_classifier.py   SVM vs KNN cross-validation, saves the winner
    attendance.py         SQLite log + CLI (--today, --export)
    recognize.py          recognize a still image, annotate, --mark
    recognize_live.py     live webcam attendance loop
    evaluate.py           robustness test (lighting / blur / angle / scale)
  dashboard/app.py        Streamlit dashboard
  output/                 annotated result images
  reports/report.md       methodology and measured results
```

## Quickstart

From this folder:

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Download the pretrained detection/recognition models (~37 MB)
python download_models.py

# 3. Build embeddings from the enrollment photos in data/faces/
python -m src.enroll

# 4. Train the classifier (prints cross-validated accuracy for SVM and KNN)
python -m src.train_classifier

# 5. Recognize a test image and mark attendance
python -m src.recognize --image data/test_images/obama1.jpg --mark

# 6. View the dashboard
python -m streamlit run dashboard/app.py
```

For live attendance from a webcam:

```bash
python -m src.recognize_live
```

## Enrolling real students

The repository ships with two sample identities (Barack Obama and Joe
Biden, public photos) purely so the pipeline can be run and tested end
to end out of the box. **Replace them with real enrollment photos**:

- Folder mode: create `data/faces/<student_name>/` with 4-10 clear
  photos each (different angles and lighting help), then re-run
  `python -m src.enroll` and `python -m src.train_classifier`.
- Webcam mode: `python -m src.enroll --capture "Jane Doe" --num 15`
  captures photos automatically and rebuilds the dataset, then run
  `python -m src.train_classifier` (the script reminds you) so the
  classifier actually learns the new person.

Either way, enrollment also registers everyone in the attendance
roster, so the dashboard's enrolled count and attendance rate include
students who have never been marked present.

## Results (measured on the sample dataset)

Full details and methodology are in `reports/report.md`. Headline
numbers from actual runs on this machine:

- Detection: 8/8 enrollment photos and 5/5 faces across the 3 test
  images detected by YuNet (100%).
- Classifier: 4-fold stratified cross-validation on 8 embeddings from
  2 people - SVM 1.000 accuracy, KNN 1.000 accuracy (tiny dataset, so
  treat this as a sanity check, not a benchmark).
- Test images: both enrolled identities recognized at 0.80-0.83
  confidence; the un-enrolled face (Jon Snow) and a bystander were both
  rejected as Unknown (0.56-0.57, below the 0.60 threshold).
- Robustness (`src/evaluate.py`): the enrolled probe survived
  all 11 perturbations (strong darkening, blur, 30 degree rotation,
  quarter resolution, mirroring) at 0.72-0.84 confidence, and the
  unknown probe stayed rejected in all 11 conditions (max 0.58).

## Configuration notes

- **Unknown threshold**: 0.60 by default. Measured known-face scores
  were 0.72-0.84 and unknown scores 0.51-0.58, so 0.60 splits them with
  margin on both sides. Tune with `--threshold` on the recognizers; with
  more enrolled students, re-check the gap using `src/evaluate.py`.
- **Detector fallback**: every entry point accepts `--detector haar` to
  use OpenCV's Haar Cascade instead of YuNet. Haar provides no landmarks
  so alignment is skipped; in my test it still recognized the probe at
  0.80 confidence, but expect weaker results on tilted faces.
- **One mark per day** is enforced by a UNIQUE constraint in SQLite, not
  by application code, so re-running recognition never duplicates rows.
- **Dashboard responsiveness**: the internship guidelines ask for a
  mobile-responsive UI; Streamlit lays out responsively by default, so
  the dashboard is usable on phone-sized screens without extra work.

## Limitations

- The sample dataset is tiny (2 people, 4 photos each), which is why the
  cross-validation numbers are perfect. Accuracy with a real classroom
  needs re-measuring after real enrollment.
- The webcam paths were smoke-tested against this machine's built-in
  camera: both `recognize_live.py` and `enroll.py --capture` open the
  camera and run their detection loops on live frames without errors.
  What that cannot cover is an actual live recognition hit - the
  enrolled sample identities are public figures who cannot sit in front
  of my webcam - so live accuracy still needs checking once real
  students are enrolled.
- There is no liveness detection: a printed photo of an enrolled student
  would be marked present. That is out of scope here but would matter in
  production.
