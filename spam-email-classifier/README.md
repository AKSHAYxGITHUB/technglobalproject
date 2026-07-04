# Spam Email/SMS Classifier

Minor project for my "Machine Learning with Python" internship.
The goal is to classify text messages as **spam** or **ham** (legitimate) using
the UCI SMS Spam Collection, compare three classical models, and serve the best
one through a CLI and a small mobile-friendly web app.

## Results at a glance

I compared three models, each as a TF-IDF pipeline tuned with GridSearchCV
(5-fold CV, optimizing F1 on the spam class). Metrics below are on a held-out,
stratified 20% test set (1,035 messages) that was never used for tuning:

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---|---|---|---|
| **Multinomial Naive Bayes** (saved) | **0.9874** | **0.9758** | **0.9237** | **0.9490** |
| Linear SVM (calibrated) | 0.9845 | 0.9675 | 0.9084 | 0.9370 |
| Logistic Regression | 0.9816 | 0.9746 | 0.8779 | 0.9237 |

The best model misclassifies only 3 of 904 legitimate test messages while
catching 121 of 131 spam messages. Full methodology, confusion matrix and
insights are in [reports/report.md](reports/report.md); the exploratory analysis
and experiments (including a CountVectorizer vs TF-IDF comparison) are in
[notebooks/spam_classifier_analysis.ipynb](notebooks/spam_classifier_analysis.ipynb).
The notebook ships with its outputs already executed; install Jupyter
(`python -m pip install jupyter`) only if you want to re-run it.

## Project structure

```
spam-email-classifier/
├── app.py                  Flask app: web form + JSON prediction API
├── requirements.txt
├── data/
│   ├── raw/                UCI SMS Spam Collection (TSV: label, message)
│   └── nltk_data/          bundled NLTK stopwords (no external download needed)
├── src/
│   ├── preprocessing.py    shared text cleaning + data loading/splitting
│   ├── train.py            trains and compares the 3 models, saves the best
│   ├── evaluate.py         test-set evaluation + confusion matrix plot
│   └── predict.py          CLI and predict_message() used by the app
├── notebooks/
│   └── spam_classifier_analysis.ipynb   EDA + experiments (executed outputs)
├── models/                 spam_classifier.joblib (saved best pipeline)
├── reports/                report.md, confusion_matrix.png, model_comparison.csv
└── templates/index.html    single-page, mobile-responsive test UI
```

## Quickstart

All commands are run from the project root (this folder). Python 3.13 was used.

```bash
python -m pip install -r requirements.txt

# 1. Train all three models and save the best pipeline to models/
python -m src.train

# 2. Evaluate the saved model on the held-out test set (writes reports/)
python -m src.evaluate

# 3. Classify your own message from the command line
# (single quotes: in bash, double quotes would expand the $1 in $1000)
python -m src.predict 'Congratulations! You won a $1000 gift card, click here'
# -> SPAM  (confidence: 92.6%)
python -m src.predict "Hey, are we still meeting for lunch tomorrow?"
# -> HAM  (confidence: 99.9%)
```

A trained model is already included, so steps 2 and 3 work without retraining.

## Web app and API

```bash
python app.py
```

Then open http://localhost:5000 — the page is mobile-responsive, so you can test
the classifier from a phone on the same network. The prediction API:

```bash
curl -X POST http://localhost:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"message": "URGENT! You have won a free prize, call now"}'
# {"confidence": 0.9927, "label": "spam"}
```

Requests without a non-empty `message` field return HTTP 400 with an error message.

## How it works

1. **Preprocessing** (`src/preprocessing.py`): lowercase, replace digit sequences
   with a `num` placeholder, tokenize (NLTK), strip punctuation and NLTK English
   stopwords. The digit placeholder mattered a lot — spam is full of prize
   amounts, shortcodes and phone numbers, and keeping "this message contains
   numbers" as a feature raised test F1 from 0.9105 to 0.9490.
2. **Features**: TF-IDF over the cleaned text (n-gram range chosen by the grid
   search). The notebook also benchmarks CountVectorizer.
3. **Split**: stratified 80/20 train/test with a fixed seed; exact duplicate
   messages are dropped first so the same text can never appear on both sides.
4. **Models**: Multinomial Naive Bayes, Logistic Regression, Linear SVM (wrapped
   in Platt calibration so it can report probabilities). Each is tuned with a
   small GridSearchCV and compared on the same test set.

## Dataset

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
(Almeida & Hidalgo, 2011): 5,574 labelled SMS messages, 5,171 after removing
exact duplicates (4,518 ham / 653 spam). The raw file ships in `data/raw/` so the
project runs offline.
