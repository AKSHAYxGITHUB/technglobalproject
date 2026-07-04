"""Classify a message from the command line or from other Python code.

CLI usage (from the project root):
    python -m src.predict "Congratulations! You won a prize"

The Flask app imports predict_message() from here so the web API and the
CLI always agree.
"""

import argparse
import sys
from pathlib import Path

# When run as a plain script (python src/predict.py) the project root is not
# on sys.path, so the "src" package import below would fail. Add it up front
# so both invocation styles work.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib

from src.preprocessing import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "spam_classifier.joblib"

_model = None


def _get_model():
    # Lazy-load and cache: the Flask app calls predict_message per request
    # and must not reload the pipeline every time.
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "No trained model found. Run 'python -m src.train' first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_message(message):
    """Classify one message. Returns (label, confidence) e.g. ('spam', 0.98)."""
    model = _get_model()
    probabilities = model.predict_proba([message])[0]
    best = int(probabilities.argmax())
    return str(model.classes_[best]), float(probabilities[best])


def main():
    parser = argparse.ArgumentParser(description="Classify an SMS/email message as spam or ham.")
    parser.add_argument("message", help="The message text to classify (quote it)")
    args = parser.parse_args()

    label, confidence = predict_message(args.message)
    print(f"{label.upper()}  (confidence: {confidence:.1%})")


if __name__ == "__main__":
    main()
