# Spam SMS Classifier — Methodology and Results

Minor project for the "Machine Learning with Python" internship.

## 1. Objective

Build a classifier that labels a text message as **spam** or **ham** (legitimate),
expose it through a small API/web page, and document which modelling choices
actually mattered.

## 2. Dataset

- **Source:** UCI SMS Spam Collection (also available on Kaggle), 5,574 labelled
  messages in `data/raw/SMSSpamCollection` (tab-separated: label, message).
- **Cleaning:** I dropped 403 exact duplicate rows. Duplicates would otherwise land
  on both sides of the train/test split and inflate every score.
- **Final corpus:** 5,171 messages — 4,518 ham, 653 spam (12.6% spam).

The imbalance drives two decisions: the split is stratified, and models are tuned
and compared on **F1 of the spam class** rather than accuracy (a classifier that
never says "spam" would already be ~87% accurate).

## 3. Preprocessing (`src/preprocessing.py`)

Each message goes through `clean_text()`:

1. lowercase;
2. replace every digit sequence with a `num` placeholder token;
3. tokenize with NLTK's `wordpunct_tokenize`;
4. keep alphabetic tokens only (removes punctuation);
5. remove NLTK English stopwords.

Step 2 was the single most valuable change I made. My first version simply deleted
non-alphabetic tokens, which threw away prize amounts, shortcodes and phone
numbers — exactly the things spam is full of. Replacing digits with a shared
placeholder lets the model learn "this message contains numbers, and lots of them"
without memorizing specific values. It raised the best model's test F1 from
**0.9105 to 0.9490**.

## 4. Features and split

- **TF-IDF** over the cleaned text (unigrams vs word 1-2 grams left to the grid
  search). The notebook also benchmarks plain `CountVectorizer` — see insight 3.
- **Stratified 80/20 split** (`random_state=42`): 4,136 training / 1,035 test
  messages. The test set is only used for the final comparison, never for tuning.

## 5. Models and tuning

Three scikit-learn pipelines (`TfidfVectorizer` + classifier), each tuned with
`GridSearchCV` (5-fold, scoring = spam F1) on the training split:

| Model | Grid | Best parameters |
|---|---|---|
| Multinomial Naive Bayes | ngrams (1,1)/(1,2); alpha 0.1/0.5/1.0 | ngrams (1,2), alpha 0.1 |
| Logistic Regression | ngrams (1,1)/(1,2); C 1/5/10 | ngrams (1,1), C 10 |
| Linear SVM | ngrams (1,1)/(1,2); C 0.1/0.5/1.0 | ngrams (1,1), C 1.0 |

The SVM is wrapped in `CalibratedClassifierCV` (Platt scaling) because `LinearSVC`
has no `predict_proba` and the CLI/web app report a confidence score.

## 6. Results (held-out test set, spam = positive class)

| Model | Accuracy | Precision | Recall | F1 | CV F1 |
|---|---|---|---|---|---|
| **Multinomial Naive Bayes** | **0.9874** | **0.9758** | **0.9237** | **0.9490** | 0.9506 |
| Linear SVM (calibrated) | 0.9845 | 0.9675 | 0.9084 | 0.9370 | 0.9370 |
| Logistic Regression | 0.9816 | 0.9746 | 0.8779 | 0.9237 | 0.9281 |

Multinomial Naive Bayes wins and is the saved model
(`models/spam_classifier.joblib`). Its confusion matrix on the 1,035 test messages
(also in `reports/confusion_matrix.png`):

|  | Predicted ham | Predicted spam |
|---|---|---|
| **True ham** (904) | 901 | 3 |
| **True spam** (131) | 10 | 121 |

Only 3 legitimate messages out of 904 are flagged as spam (0.33%), while 121 of
131 spam messages are caught.

## 7. Insights

1. **Numbers are the strongest spam signal.** Spam contains ~4.4 digit sequences
   per message versus ~0.25 for ham. Keeping that signal via the `num` placeholder
   (instead of deleting digits) improved test F1 by almost 4 points (0.9105 to
   0.9490) — more than any choice of classifier did.
2. **The learned features read like a scam glossary.** The tokens that most
   increase the spam probability in the final model are *claim, prize, nokia,
   num prize, num cash, box num, guaranteed, tone, co uk* (with *www* and
   *ringtone* just outside the top ten). On the ham side, the three strongest
   features are actually encoding artifacts — *gt*, *lt* and *lt gt*, left over
   from `&gt;`/`&lt;` HTML escapes in the corpus; after those, the most
   ham-indicating tokens are casual conversation: *lor, later, lol, home, da*
   (the corpus has many Singaporean English messages).
3. **TF-IDF only beats raw counts after tuning.** With default hyperparameters,
   CountVectorizer + Naive Bayes clearly beats TF-IDF + Naive Bayes (CV F1 0.9287
   vs 0.8463) because NB's default smoothing (alpha=1.0) swamps TF-IDF's small
   fractional values. After tuning (alpha=0.1, bigrams) the ranking flips: TF-IDF
   0.9506 vs counts 0.9315. Vectorizer comparisons are meaningless without tuning
   the downstream model.
4. **All three models fail in the same direction: precision > recall.** The
   remaining errors are mostly spam slipping through (10) rather than ham being
   blocked (3). For a message filter that is the right trade-off — a lost
   legitimate message is worse than a spam message getting through.
5. **Message length alone is almost a classifier.** Spam averages 138 characters
   (std 30, padded toward the 160-char SMS limit); ham averages 71 (std 57).
   I did not add length as an explicit feature since the word-level features
   already separate the classes well, but it explains why even simple models do
   well here.

## 8. Limitations and next steps

- The corpus is from 2011 and UK/Singapore-centric; modern spam (phishing links,
  crypto scams) would need retraining on fresher data.
- Recall on spam (0.9237) could likely be pushed higher with character n-grams,
  which are robust to the obfuscation ("fr33", "w1n") that spammers use.
- The probability threshold is fixed at 0.5; a deployment could expose it as a
  sensitivity setting (lower threshold = stricter filtering).
