"""Evaluate the saved spam classifier on the held-out test set.

Recreates the same stratified split used in training (same seed), prints
the full classification report, and saves the confusion matrix plot and
report text under reports/.

Run from the project root:  python -m src.evaluate  (or python src/evaluate.py)
"""

import sys
from pathlib import Path

# When run as a plain script the project root is not on sys.path, so the
# "src" package imports below would fail. Add it up front so both invocation
# styles work.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed; we only write PNGs
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from src.preprocessing import PROJECT_ROOT, load_train_test_split

MODEL_PATH = PROJECT_ROOT / "models" / "spam_classifier.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Shared chart chrome so all report figures look consistent.
INK = "#0b0b0b"
MUTED = "#898781"
SURFACE = "#fcfcfb"


def plot_confusion_matrix(cm, labels, out_path):
    """Save a labelled confusion-matrix heatmap (counts in every cell)."""
    fig, ax = plt.subplots(figsize=(4.8, 4.2), facecolor=SURFACE)
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted label", color=MUTED)
    ax.set_ylabel("True label", color=MUTED)
    ax.set_title("Confusion matrix (test set)", color=INK)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Direct labels in each cell; flip to white ink on the darkest cells.
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center", fontsize=13,
                color="white" if cm[i, j] > threshold else INK,
            )

    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    model = joblib.load(MODEL_PATH)
    _, X_test, _, y_test = load_train_test_split()

    y_pred = model.predict(X_test)
    labels = ["ham", "spam"]

    report = classification_report(y_test, y_pred, labels=labels, digits=4)
    print(f"Test set: {len(y_test)} messages\n")
    print(report)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Confusion matrix (rows = true, cols = predicted):")
    print(np.array2string(cm))

    REPORTS_DIR.mkdir(exist_ok=True)
    plot_confusion_matrix(cm, labels, REPORTS_DIR / "confusion_matrix.png")
    with open(REPORTS_DIR / "classification_report.txt", "w") as fh:
        fh.write(f"Test set: {len(y_test)} messages\n\n{report}\n")
        fh.write("Confusion matrix (rows = true, cols = predicted):\n")
        fh.write(np.array2string(cm) + "\n")

    print("\nSaved reports/confusion_matrix.png and reports/classification_report.txt")


if __name__ == "__main__":
    main()
