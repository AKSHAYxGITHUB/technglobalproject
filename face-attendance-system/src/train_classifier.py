"""Train the face classifier on enrolled embeddings.

Compares a linear SVM and a KNN with stratified cross-validation,
keeps whichever scores higher (SVM on ties - it gives calibrated
probabilities, which the recognizers use to reject unknowns), then
refits the winner on all data and saves it with its label encoder.

Run after enrollment:  python -m src.train_classifier
"""

import sys

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from .enroll import EMBEDDINGS_FILE
from .face_engine import MODELS_DIR, normalize

CLASSIFIER_FILE = MODELS_DIR / "classifier.joblib"


def build_models(n_samples_smallest_class):
    """The two candidate classifiers, sized for the available data."""
    svm = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    # KNN with k larger than the smallest class can never vote correctly
    # for that class, so cap k accordingly.
    k = max(1, min(3, n_samples_smallest_class))
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
    return {"SVM": svm, "KNN": knn}


def main():
    if not EMBEDDINGS_FILE.exists():
        sys.exit(f"{EMBEDDINGS_FILE} not found - run 'python -m src.enroll' first.")

    data = np.load(EMBEDDINGS_FILE, allow_pickle=True)
    X = normalize(data["embeddings"])
    labels = data["labels"]

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    class_counts = np.bincount(y)
    smallest = int(class_counts.min())

    print(f"Dataset: {len(y)} embeddings, {len(encoder.classes_)} people")
    for cls, count in zip(encoder.classes_, class_counts):
        print(f"  {cls}: {count}")

    if len(encoder.classes_) < 2:
        sys.exit("Need at least two enrolled people to train a classifier.")

    models = build_models(smallest)

    # Cross-validation needs at least 2 samples of every class per fold
    # split; with tiny enrollment sets we shrink the fold count instead
    # of crashing, and skip CV entirely if it is impossible.
    n_splits = min(5, smallest)
    scores = {}
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        print(f"\n{n_splits}-fold cross-validation:")
        for name, model in models.items():
            cv_scores = cross_val_score(model, X, y, cv=cv)
            scores[name] = cv_scores.mean()
            print(f"  {name}: {cv_scores.mean():.3f} accuracy "
                  f"(+/- {cv_scores.std():.3f})")
        best_name = max(scores, key=lambda n: (scores[n], n == "SVM"))
    else:
        print("\nToo few samples per person for cross-validation "
              "(need at least 2 photos each). Defaulting to SVM.")
        best_name = "SVM"

    best = models[best_name].fit(X, y)
    joblib.dump(
        {
            "model": best,
            "model_name": best_name,
            "encoder": encoder,
            "cv_accuracy": scores.get(best_name),
        },
        CLASSIFIER_FILE,
    )
    print(f"\nSaved {best_name} classifier to {CLASSIFIER_FILE}")


if __name__ == "__main__":
    main()
