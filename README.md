# Machine Learning with Python — Internship Projects

Final project submission for my Machine Learning with Python internship.
This repository contains both required projects:

| Project | Type | Folder |
|---|---|---|
| Spam Email/SMS Classifier | Minor project | [`spam-email-classifier/`](spam-email-classifier/) |
| Face Recognition Attendance System | Major project | [`face-attendance-system/`](face-attendance-system/) |

Each folder is self-contained with its own README (setup + usage), source
code, trained models, and a methodology report under `reports/` — every
number in those reports comes from actual runs, and both pipelines were
re-run from scratch to confirm the results reproduce.

---

## 1. Spam Email/SMS Classifier (minor project)

Classifies messages as spam or ham using the UCI SMS Spam Collection
(5,574 messages). The pipeline: NLTK-based text cleaning (lowercasing,
punctuation/stopword removal, digit placeholder tokens) → TF-IDF features →
a comparison of three classifiers tuned with 5-fold GridSearchCV.

Results on the held-out 20% test set (1,035 messages, spam as positive class):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Multinomial Naive Bayes** (selected) | **0.9874** | **0.9758** | **0.9237** | **0.9490** |
| Linear SVM (calibrated) | 0.9845 | 0.9675 | 0.9084 | 0.9370 |
| Logistic Regression | 0.9816 | 0.9746 | 0.8779 | 0.9237 |

Beyond the training scripts there is a CLI predictor, an executed Jupyter
notebook with the EDA and experiments (including a CountVectorizer vs TF-IDF
comparison), and a small Flask app exposing `POST /api/predict` plus a
mobile-responsive web page for trying the classifier from a phone.

```bash
cd spam-email-classifier
python -m pip install -r requirements.txt
python -m src.train        # train + compare the three models
python -m src.evaluate     # test-set report + confusion matrix
python -m src.predict 'Congratulations! You won a $1000 gift card'
python app.py              # web UI + JSON API on http://localhost:5000
```

## 2. Face Recognition Attendance System (major project)

Automates attendance from photos or a webcam: YuNet deep face detection
(with a Haar Cascade fallback), 128-d SFace embeddings, an SVM classifier
(KNN compared via cross-validation), and an SQLite attendance log that
enforces one mark per person per day. A Streamlit dashboard shows daily
attendance, per-student percentages, and CSV export.

A note on the stack: the brief suggests dlib/FaceNet, but dlib does not
build cleanly on Windows with Python 3.13, so I used OpenCV's bundled
deep models (YuNet + SFace) — the same architecture (pretrained deep
embeddings + a classical classifier on top), fully pip-installable.

Measured on the included sample data (2 identities, 4 photos each, 3
held-out test images): 100% detection rate, known faces recognized at
0.72–0.84 confidence across 11 lighting/blur/rotation conditions, and an
un-enrolled person correctly rejected as Unknown in all 11 conditions.
Details and limitations are in `face-attendance-system/reports/report.md`.

```bash
cd face-attendance-system
python -m pip install -r requirements.txt
python download_models.py            # fetch the two ONNX models (~37 MB)
python -m src.enroll                 # build embeddings from data/faces/
python -m src.train_classifier       # train SVM/KNN on the embeddings
python -m src.recognize --image data/test_images/obama1.jpg --mark
python -m streamlit run dashboard/app.py   # attendance dashboard
```

To use it for a real class, replace the sample identities in `data/faces/`
with student photos (or enroll via webcam: `python -m src.enroll --capture "Name"`),
then re-run enroll + train.

---

## Tools used

Python 3.13, pandas, NumPy, scikit-learn, NLTK, OpenCV, matplotlib/seaborn,
Flask, Streamlit, SQLite, Jupyter.
