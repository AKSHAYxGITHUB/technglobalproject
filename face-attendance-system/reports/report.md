# Project Report: Face Recognition Attendance System

Machine Learning with Python internship - major project.

## 1. Objective

Automate classroom attendance: detect faces in an image or webcam feed,
identify them against enrolled students using deep facial embeddings and
a classical classifier, and record one timestamped attendance mark per
person per day, with a dashboard for reviewing and exporting records.

## 2. Architecture

```
                 +--------------------+
 image/frame --> |  Face detection    |  YuNet (cv2.FaceDetectorYN)
                 |  + 5 landmarks     |  fallback: Haar Cascade
                 +---------+----------+
                           |  per face
                 +---------v----------+
                 |  Align + crop      |  FaceRecognizerSF.alignCrop
                 |  (112 x 112)       |  (Haar path: plain crop+resize)
                 +---------+----------+
                 +---------v----------+
                 |  SFace embedding   |  128-d vector, L2-normalized
                 +---------+----------+
                 +---------v----------+
                 |  Classifier        |  linear SVM (probability=True)
                 |  SVM vs KNN by CV  |  best prob < 0.60 -> Unknown
                 +---------+----------+
                 +---------v----------+
                 |  AttendanceLog     |  SQLite, UNIQUE(name, date)
                 +---------+----------+
                 +---------v----------+
                 |  Streamlit         |  metrics, charts, CSV export
                 +--------------------+
```

Design decisions worth calling out:

- **OpenCV zoo models instead of dlib/FaceNet.** dlib does not ship
  wheels for Python 3.13 on Windows and requires a C++ toolchain to
  build. YuNet + SFace give the same architecture class (CNN detector,
  deep metric-learning embedder) with a pure-pip install. SFace
  embeddings are 128-d, the same dimensionality as FaceNet/dlib
  encodings, so the downstream classifier design is unchanged.
- **L2-normalization before classification.** SFace is trained with a
  cosine objective, so embeddings are normalized to unit length before
  the SVM/KNN see them; this makes linear kernels and Euclidean
  neighbors behave like cosine similarity.
- **Duplicate prevention in the schema.** The one-mark-per-day rule is a
  UNIQUE constraint, so no code path can double-mark someone.
- **Roster filled at enrollment, not first attendance.** enroll.py
  registers every enrolled identity in the students table, so the
  dashboard's enrolled count and attendance-rate metrics also see
  students who have never been marked present (a 0% attendee shows up
  as 0%, not as missing).

## 3. Dataset

Sample identities used for development and testing (public photos from
the face_recognition example set plus Wikimedia portraits):

| Person        | Enrollment photos | Test photos |
|---------------|-------------------|-------------|
| barack_obama  | 4                 | 2 (one solo, one group) |
| joe_biden     | 4                 | 1 (group)   |
| un-enrolled   | -                 | 1 (Jon Snow) + 1 bystander in group shot |

## 4. Measured results

All numbers below are from actual runs of the committed code on the
sample dataset (Windows 11, Python 3.13, OpenCV 4.12).

### 4.1 Detection rate (YuNet)

- Enrollment set: 8/8 photos -> exactly one face found in each (100%).
- Test set: 5/5 faces found across 3 images, including all 3 faces in
  the group photo (100%).

### 4.2 Classifier cross-validation

`python -m src.train_classifier`, 8 embeddings, 2 classes, 4-fold
stratified CV:

| Model                       | CV accuracy     |
|-----------------------------|-----------------|
| SVM (linear, probability)   | 1.000 +/- 0.000 |
| KNN (k=3, cosine)           | 1.000 +/- 0.000 |

The SVM is kept (ties go to SVM because its calibrated probabilities
drive the Unknown rejection). Perfect scores on 8 samples are expected
and say little beyond "the embeddings separate these two people
cleanly"; accuracy must be re-measured after enrolling a real class.

### 4.3 Per-test-image recognition

`python -m src.recognize --image ... --mark`, threshold 0.60:

| Image                | Face          | Prediction   | Confidence | Correct |
|----------------------|---------------|--------------|------------|---------|
| obama1.jpg           | Obama         | barack_obama | 0.81       | yes     |
| obama_and_biden.jpg  | Biden         | joe_biden    | 0.83       | yes     |
| obama_and_biden.jpg  | Obama         | barack_obama | 0.80       | yes     |
| obama_and_biden.jpg  | bystander     | Unknown      | 0.57       | yes     |
| johnsnow_test1.jpg   | un-enrolled   | Unknown      | 0.56       | yes     |

Attendance behavior verified in the same runs:

- obama1.jpg with `--mark` inserted `(barack_obama, 2026-07-04,
  15:46:59, 0.809)` - the exact row shipped in data/attendance.db; the
  group photo added joe_biden and reported Obama as "already marked
  today".
- Re-running the same image left the table at 2 rows - the UNIQUE
  constraint absorbed the duplicate.
- The unknown-face image produced no attendance row, and a synthetic
  image with no face at all exited cleanly with "No face found".

Haar Cascade fallback (`--detector haar`) on obama1.jpg: barack_obama at
0.80 confidence, so the fallback path works end to end despite skipping
landmark alignment.

### 4.4 Robustness under different conditions

`python -m src.evaluate --image <probe> --expect <label>` perturbs a
probe image and re-runs the full pipeline. Enrolled probe (obama1.jpg,
expected barack_obama):

| Condition             | Detected | Prediction   | Confidence |
|-----------------------|----------|--------------|------------|
| original              | yes      | barack_obama | 0.81 |
| dark (gamma 2.5)      | yes      | barack_obama | 0.79 |
| very dark (gamma 4.0) | yes      | barack_obama | 0.72 |
| bright (gamma 0.4)    | yes      | barack_obama | 0.81 |
| gaussian blur 7x7     | yes      | barack_obama | 0.81 |
| gaussian blur 15x15   | yes      | barack_obama | 0.81 |
| rotated 15 deg        | yes      | barack_obama | 0.81 |
| rotated 30 deg        | yes      | barack_obama | 0.82 |
| half resolution       | yes      | barack_obama | 0.82 |
| quarter resolution    | yes      | barack_obama | 0.84 |
| mirrored              | yes      | barack_obama | 0.81 |

11/11 correct. The same suite on the un-enrolled probe
(johnsnow_test1.jpg, expected Unknown) also scored 11/11: confidence
never exceeded 0.58, so no perturbation pushed an unknown face over the
acceptance threshold.

### 4.5 Confidence threshold choice

Across every run, enrolled faces scored 0.72-0.84 and un-enrolled faces
0.51-0.58. The default threshold of 0.60 sits between the two ranges
with roughly 0.12 of margin on each side. With only two enrolled
classes the floor for predict_proba is 0.50, so this gap will move as
more students are enrolled - the evaluate script exists precisely so the
threshold can be re-checked against real data.

## 5. Limitations and future work

- **Tiny sample dataset.** Two identities and eight photos make every
  headline number optimistic. The pipeline is built to be re-measured:
  enroll real students, re-run training and src.evaluate, and read off
  the new gap before trusting the threshold.
- **Live recognition not yet validated with real people.** Both webcam
  entry points were exercised against this machine's built-in camera:
  the live loop (recognize_live.py) and capture mode (enroll.py
  --capture) open the device and run their detection loops on real
  frames without errors. But the enrolled identities are public
  figures, so no enrolled face can actually appear in front of the
  camera; live recognition and capture quality still need re-checking
  during real enrollment.
- **No liveness detection.** A printed photo would be accepted. Blink
  detection or depth cues would be needed for an anti-spoofing story.
- **Single camera, single classroom model.** Multi-room deployments
  would need per-room device IDs in the schema and probably a proper
  server instead of local SQLite.
