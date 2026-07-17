# Phishing Email Detection Model

A Scikit-learn pipeline that classifies emails as **Phishing** or **Safe**
using a combination of TF-IDF text features and handcrafted phishing
signals (URLs, urgency keywords, sender/brand mismatch, etc.).

## Files

| File | Purpose |
|---|---|
| `dataset.py` | Generates a labeled synthetic dataset of phishing & legitimate emails (600 samples). Swap this out for a real dataset — see below. |
| `features.py` | Extracts handcrafted features: URL count, IP-based/shortened links, suspicious TLDs, urgency keywords, exclamation marks, ALL-CAPS words, brand/sender mismatch, etc. |
| `train.py` | Builds the combined feature matrix (TF-IDF + handcrafted), trains Logistic Regression & Random Forest, picks the best, evaluates (accuracy, precision/recall/F1, confusion matrix, ROC-AUC), saves the model, and demos predictions on new emails. |
| `emails_dataset.csv` | The generated dataset (subject, body, sender, label). |
| `confusion_matrix.png` | Confusion matrix plot from the best model. |
| `phishing_model.joblib`, `tfidf_vectorizer.joblib`, `feature_scaler.joblib` | Saved trained artifacts for reuse. |

## Run it

```bash
pip install scikit-learn pandas numpy scipy matplotlib joblib
python train.py
```

This prints accuracy/classification reports for both models, saves a
confusion matrix image, persists the trained model, and runs a demo
classification on two brand-new example emails.

## Classify a new email in your own code

```python
from train import predict_email

label, proba = predict_email(
    subject="Urgent: Verify your account",
    body="Click here to verify your account: http://fake-bank.tk/login",
    sender="alerts@fake-bank.tk",
)
print(label, proba)   # -> Phishing {'phishing': 0.98, 'safe': 0.02}
```

## Features extracted

**URL-based:** number of links, IP-address links, URL shorteners
(bit.ly, tinyurl, ...), suspicious TLDs (.ru, .tk, .xyz, .click, ...).

**Keyword/urgency-based:** counts of phrases like "verify your account",
"suspended", "click here", "final notice", "act now", "credit card", etc.

**Structural:** exclamation mark count, ALL-CAPS word count, body/subject
length, presence of dollar amounts.

**Sender-based:** brand name mentioned in the email but absent from the
sender's domain (classic spoofing signal), suspicious sender TLD.

These are combined with **TF-IDF** (unigrams + bigrams, 1500 features)
over the subject + body text, then fed into the classifier.

## Using a real-world dataset instead of the synthetic one

The synthetic dataset in `dataset.py` is intentionally template-based
so the pipeline runs end-to-end without any external files, which is
why accuracy comes out at/near 100% — the templates are cleanly
separable. For realistic performance numbers, replace `load_data()` in
`train.py` with a loader for a real corpus, e.g.:

```python
import pandas as pd

def load_data():
    df = pd.read_csv("your_real_emails.csv")   # needs: subject, body, sender, label
    df["label"] = df["label"].map({1: "phishing", 0: "safe"})  # if numeric
    df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    return df
```

Good public sources to try: the Kaggle "Phishing Email Detection" /
"Nazario phishing corpus" datasets, or the SpamAssassin public corpus
for the "safe" class. Real-world data will have noisier, overlapping
signals, so expect accuracy in the 90–98% range rather than 100%
depending on the dataset and feature set.

## Notes / next steps

- Add more handcrafted features (e.g., DKIM/SPF pass-fail, attachment
  types, HTML-to-text ratio) if you have access to raw `.eml` files.
- Try `GridSearchCV` to tune `C` for Logistic Regression or
  `max_depth`/`n_estimators` for Random Forest.
- For production use, retrain periodically — phishing language and
  domains evolve quickly.
