"""
Phishing Email Detection — Training & Evaluation
=================================================

Pipeline:
    1. Load labeled email dataset (subject, body, sender, label)
    2. Extract handcrafted features (URLs, keywords, structure, sender)
    3. Extract TF-IDF features from the email text
    4. Combine both feature sets
    5. Train a classifier (Logistic Regression & Random Forest, pick best)
    6. Evaluate: accuracy, precision/recall/F1, confusion matrix
    7. Save trained model + vectorizer to disk for reuse
    8. Provide predict_email() for classifying brand-new emails
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, roc_auc_score
)

from dataset import build_dataset
from features import extract_features, FEATURE_NAMES

RANDOM_STATE = 42


def load_data():
    rows = build_dataset(n_per_class=300)
    df = pd.DataFrame(rows, columns=["subject", "body", "sender", "label"])
    df["text"] = df["subject"] + " " + df["body"]
    return df


def build_feature_matrix(df, tfidf_vectorizer=None, scaler=None, fit=True):
    """
    Combines TF-IDF text features with handcrafted numeric features into
    a single sparse matrix. If fit=True, fits the vectorizer/scaler;
    otherwise reuses the ones passed in (for transforming new/test data).
    """
    handcrafted = extract_features(df)

    if fit:
        tfidf_vectorizer = TfidfVectorizer(
            max_features=1500, ngram_range=(1, 2), stop_words="english"
        )
        text_features = tfidf_vectorizer.fit_transform(df["text"])

        scaler = StandardScaler()
        numeric_features = scaler.fit_transform(handcrafted.values)
    else:
        text_features = tfidf_vectorizer.transform(df["text"])
        numeric_features = scaler.transform(handcrafted.values)

    combined = hstack([text_features, csr_matrix(numeric_features)])
    return combined, tfidf_vectorizer, scaler


def plot_confusion_matrix(y_true, y_pred, labels, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Phishing Detection — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def main():
    print("=" * 60)
    print("PHISHING EMAIL DETECTION MODEL")
    print("=" * 60)

    # 1. Load data
    df = load_data()
    print(f"\nDataset loaded: {len(df)} emails "
          f"({(df['label'] == 'phishing').sum()} phishing, "
          f"{(df['label'] == 'safe').sum()} safe)")

    # 2. Train/test split (stratified to keep class balance)
    train_df, test_df = train_test_split(
        df, test_size=0.25, random_state=RANDOM_STATE, stratify=df["label"]
    )
    print(f"Train set: {len(train_df)} | Test set: {len(test_df)}")

    # 3. Build combined feature matrices
    X_train, tfidf, scaler = build_feature_matrix(train_df, fit=True)
    X_test, _, _ = build_feature_matrix(
        test_df, tfidf_vectorizer=tfidf, scaler=scaler, fit=False
    )
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    # 4. Train candidate models and pick the best on held-out test accuracy
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, C=2.0
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, max_depth=None,
            n_jobs=-1
        ),
    }

    results = {}
    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = {"model": clf, "preds": preds, "accuracy": acc}
        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, digits=3))

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = results[best_name]["model"]
    best_preds = results[best_name]["preds"]
    print(f"\n>>> Best model: {best_name} "
          f"(accuracy = {results[best_name]['accuracy']:.4f})")

    # 5. Confusion matrix for the best model
    labels = sorted(df["label"].unique())  # ['phishing', 'safe']
    cm = plot_confusion_matrix(
        y_test, best_preds, labels, out_path="confusion_matrix.png"
    )
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(pd.DataFrame(cm, index=[f"actual_{l}" for l in labels],
                        columns=[f"pred_{l}" for l in labels]))

    # ROC-AUC (binary: phishing=1)
    y_test_bin = (y_test == "phishing").astype(int)
    if hasattr(best_model, "predict_proba"):
        proba = best_model.predict_proba(X_test)
        phishing_idx = list(best_model.classes_).index("phishing")
        auc = roc_auc_score(y_test_bin, proba[:, phishing_idx])
        print(f"\nROC-AUC: {auc:.4f}")

    # 6. Feature importance (Random Forest only) for interpretability
    if best_name == "Random Forest":
        tfidf_feature_names = tfidf.get_feature_names_out()
        all_feature_names = list(tfidf_feature_names) + FEATURE_NAMES
        importances = best_model.feature_importances_
        top_idx = np.argsort(importances)[-15:][::-1]
        print("\nTop 15 most important features:")
        for i in top_idx:
            print(f"  {all_feature_names[i]:<30s} {importances[i]:.4f}")

    # 7. Persist model + preprocessing objects
    joblib.dump(best_model, "phishing_model.joblib")
    joblib.dump(tfidf, "tfidf_vectorizer.joblib")
    joblib.dump(scaler, "feature_scaler.joblib")
    print(f"\nSaved: phishing_model.joblib, tfidf_vectorizer.joblib, "
          f"feature_scaler.joblib, confusion_matrix.png")

    return best_model, tfidf, scaler


def predict_email(subject, body, sender, model=None, tfidf=None, scaler=None):
    """
    Classify a single new email. Loads saved artifacts from disk if not
    passed explicitly.
    """
    if model is None:
        model = joblib.load("phishing_model.joblib")
    if tfidf is None:
        tfidf = joblib.load("tfidf_vectorizer.joblib")
    if scaler is None:
        scaler = joblib.load("feature_scaler.joblib")

    single_df = pd.DataFrame([{
        "subject": subject, "body": body, "sender": sender
    }])
    single_df["text"] = single_df["subject"] + " " + single_df["body"]

    X, _, _ = build_feature_matrix(
        single_df, tfidf_vectorizer=tfidf, scaler=scaler, fit=False
    )
    pred = model.predict(X)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        proba = dict(zip(classes, model.predict_proba(X)[0]))

    label = "Phishing" if pred == "phishing" else "Safe"
    return label, proba


if __name__ == "__main__":
    model, tfidf, scaler = main()

    print("\n" + "=" * 60)
    print("DEMO: Classifying new, unseen emails")
    print("=" * 60)

    demo_emails = [
        dict(
            subject="Urgent: Verify your PayPal account immediately",
            body="Your account has been limited. Click here to verify: "
                 "http://paypal-verify-account.com/login. Failure to act "
                 "within 24 hours will result in permanent suspension!!!",
            sender="support@paypal-security.tk",
        ),
        dict(
            subject="Team lunch this Friday",
            body="Hey everyone, let's grab lunch this Friday at noon to "
                 "celebrate the product launch. Let me know if you can make it!",
            sender="alex@company.com",
        ),
    ]

    for email in demo_emails:
        label, proba = predict_email(
            email["subject"], email["body"], email["sender"],
            model=model, tfidf=tfidf, scaler=scaler
        )
        print(f"\nSubject: {email['subject']}")
        print(f"Prediction: {label}")
        if proba:
            print(f"Probabilities: { {k: round(v, 3) for k, v in proba.items()} }")
