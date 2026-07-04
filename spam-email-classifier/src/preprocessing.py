"""Data loading and text cleaning for the SMS spam classifier.

Every part of the project (training, evaluation, the CLI and the Flask app)
imports its preprocessing from here, so the text is guaranteed to be cleaned
the same way everywhere.
"""

import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection"

# NLTK data lives inside the project so a fresh checkout works without any
# machine-level setup. If the stopwords corpus is missing we fetch it once.
_NLTK_DIR = PROJECT_ROOT / "data" / "nltk_data"
if str(_NLTK_DIR) not in nltk.data.path:
    nltk.data.path.append(str(_NLTK_DIR))


def _load_stopwords():
    try:
        return frozenset(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True, download_dir=str(_NLTK_DIR))
        return frozenset(stopwords.words("english"))


STOPWORDS = _load_stopwords()


def clean_text(text):
    """Lowercase, tokenize, and strip punctuation and stopwords.

    Spam leans heavily on numbers (prize amounts, shortcodes, phone
    numbers), so instead of deleting digits I replace each digit sequence
    with a 'num' placeholder: the model learns that the *presence* of
    numbers matters without memorizing specific ones.

    Returns a whitespace-joined string so the function can be plugged
    straight into a scikit-learn vectorizer as its ``preprocessor``.
    I use NLTK's wordpunct tokenizer because SMS text has no sentence
    structure worth modelling, and it needs no extra corpus downloads.
    """
    text = re.sub(r"\d+", " num ", text.lower())
    tokens = wordpunct_tokenize(text)
    kept = [tok for tok in tokens if tok.isalpha() and tok not in STOPWORDS]
    return " ".join(kept)


def load_dataset(path=DATA_PATH):
    """Load the raw UCI TSV and return a DataFrame with label/message columns.

    Exact duplicate rows are dropped (403 in the raw file) — keeping them
    would put identical messages on both sides of the train/test split and
    quietly inflate every score.
    """
    df = pd.read_csv(
        path, sep="\t", header=None, names=["label", "message"], quoting=3
    )
    return df.drop_duplicates().reset_index(drop=True)


def load_train_test_split(test_size=0.2, random_state=42):
    """Return X_train, X_test, y_train, y_test with a stratified split.

    Train and evaluate both call this with the default seed, so the model is
    always scored on messages it never saw during training or tuning.
    """
    df = load_dataset()
    return train_test_split(
        df["message"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
