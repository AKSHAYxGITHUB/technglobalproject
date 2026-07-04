"""Train and compare three spam classifiers on the SMS Spam Collection.

Each candidate is a TF-IDF pipeline tuned with a small grid search
(5-fold CV, optimizing F1 on the spam class). All three tuned models are
then scored on the held-out test set; the comparison table is written to
reports/ and the best pipeline is saved to models/spam_classifier.joblib.

Run from the project root:  python -m src.train  (or python src/train.py)
"""

import json
import sys
import time
from pathlib import Path

# When run as a plain script (python src/train.py) the project root is not on
# sys.path, so the "src" package imports below would fail. Add it up front so
# both invocation styles work.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import PROJECT_ROOT, clean_text, load_train_test_split

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42


def build_candidates():
    """Return {model name: (pipeline, parameter grid)} for the three models."""

    def tfidf():
        return TfidfVectorizer(preprocessor=clean_text)

    return {
        "Multinomial Naive Bayes": (
            Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())]),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__alpha": [0.1, 0.5, 1.0],
            },
        ),
        "Logistic Regression": (
            Pipeline([
                ("tfidf", tfidf()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__C": [1.0, 5.0, 10.0],
            },
        ),
        # LinearSVC has no predict_proba, so I wrap it in Platt calibration.
        # That gives the CLI and the web app a real confidence score without
        # changing the underlying decision boundary much.
        "Linear SVM": (
            Pipeline([
                ("tfidf", tfidf()),
                ("clf", CalibratedClassifierCV(LinearSVC(random_state=RANDOM_STATE), cv=3)),
            ]),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__estimator__C": [0.1, 0.5, 1.0],
            },
        ),
    }


def evaluate_on_test(model, X_test, y_test):
    """Score a fitted pipeline on the test set (spam = positive class)."""
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="spam"),
        "recall": recall_score(y_test, y_pred, pos_label="spam"),
        "f1": f1_score(y_test, y_pred, pos_label="spam"),
    }


def main():
    X_train, X_test, y_train, y_test = load_train_test_split()
    print(f"Train: {len(X_train)} messages, Test: {len(X_test)} messages")

    # Optimize for F1 on the spam class: accuracy alone is misleading on an
    # 87/13 imbalanced dataset, and F1 balances catching spam against not
    # binning legitimate messages.
    spam_f1 = make_scorer(f1_score, pos_label="spam")

    rows = []
    best_params = {}
    fitted = {}
    for name, (pipeline, grid) in build_candidates().items():
        start = time.time()
        search = GridSearchCV(pipeline, grid, scoring=spam_f1, cv=5, n_jobs=-1)
        search.fit(X_train, y_train)
        elapsed = time.time() - start

        metrics = evaluate_on_test(search.best_estimator_, X_test, y_test)
        rows.append({"model": name, **metrics, "cv_f1": search.best_score_})
        best_params[name] = search.best_params_
        fitted[name] = search.best_estimator_
        print(
            f"{name}: test F1={metrics['f1']:.4f} "
            f"(cv F1={search.best_score_:.4f}, {elapsed:.0f}s) "
            f"best params: {search.best_params_}"
        )

    results = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    print("\n=== Model comparison (held-out test set) ===")
    print(results.round(4).to_string(index=False))

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    results.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    with open(REPORTS_DIR / "training_summary.json", "w") as fh:
        json.dump(
            {
                "train_size": len(X_train),
                "test_size": len(X_test),
                "best_model": results.loc[0, "model"],
                "best_params": best_params,
                "test_metrics": {r["model"]: {k: r[k] for k in
                                 ("accuracy", "precision", "recall", "f1")} for r in rows},
            },
            fh,
            indent=2,
        )

    best_name = results.loc[0, "model"]
    joblib.dump(fitted[best_name], MODELS_DIR / "spam_classifier.joblib")
    print(f"\nSaved best model ({best_name}) to models/spam_classifier.joblib")


if __name__ == "__main__":
    main()
