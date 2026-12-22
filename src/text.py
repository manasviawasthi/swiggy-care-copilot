"""Ticket text cleaning, TF-IDF, embedding and classification helpers (Part C)."""

import math
import os
import re
import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

CLASS_LABELS = [
    "app_or_account",
    "food_quality",
    "late_delivery",
    "payment_failure",
    "refund_status",
    "wrong_or_missing_item",
]

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
RANDOM_STATE = 42

_STEMMER = PorterStemmer()
_STOP_WORDS = set(ENGLISH_STOP_WORDS)

# Compiled in strict task C1 order: URLs -> mentions -> order refs -> hashtags -> punct/digits
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_ORDER_REF_RE = re.compile(r"\border\s+#?ord\d+\b|#?ord\d+\b")
_HASHTAG_RE = re.compile(r"#\w+")
_NON_ALPHA_SPACE_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(s):
    """Clean ticket text in strict order and return a list of word tokens (Decision D4).

    Order:
    1. Lowercase
    2. Remove URLs, user mentions, and order references (before hashtags)
    3. Remove hashtags
    4. Remove punctuation and digits
    5. Tokenise into words
    """
    text = str(s).lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _ORDER_REF_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _NON_ALPHA_SPACE_RE.sub(" ", text)
    return text.split()


def preprocess(s):
    """Clean text, remove scikit-learn English stop words, and apply PorterStemmer."""
    tokens = clean_text(s)
    return [_STEMMER.stem(tok) for tok in tokens if tok not in _STOP_WORDS]


def preprocess_to_string(s):
    """Return preprocessed tokens joined by spaces (module-level for pickle safety)."""
    return " ".join(preprocess(s))


def light_clean_text(s):
    """Lightly clean ticket text without stemming or stop-word removal (for embeddings)."""
    text = str(s).lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _ORDER_REF_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def tfidf_manual(corpus, doc_index, term):
    """Compute manual TF-IDF using natural log with no smoothing or normalisation (D5).

    tf  = (count of term in doc) / (total terms in doc)
    idf = ln(total documents / documents containing term)
    """
    if not corpus:
        raise ValueError("corpus must be non-empty.")
    doc = corpus[doc_index]
    if not doc:
        return 0.0

    term_count = doc.count(term)
    if term_count == 0:
        return 0.0

    tf = term_count / len(doc)
    df = sum(1 for d in corpus if term in d)
    idf = math.log(len(corpus) / df)
    return tf * idf


def get_ticket_split(tickets_path=TICKETS_PATH):
    """Return deterministic stratified 80/20 split of raw tickets."""
    df = pd.read_csv(tickets_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["ticket_text"].tolist(),
        df["category"].tolist(),
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["category"],
    )
    return X_train, X_test, y_train, y_test


def train_tfidf_classifier(save_path=TFIDF_MODEL_PATH):
    """Train TF-IDF + Logistic Regression pipeline (C4) and save to models/."""
    X_train, X_test, y_train, y_test = get_ticket_split()

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_to_string,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    train_pred = pipeline.predict(X_train)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    joblib.dump(pipeline, save_path)

    metrics = {
        "train_macro_f1": float(f1_score(y_train, train_pred, average="macro")),
        "test_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "report": classification_report(
            y_test, y_pred, labels=CLASS_LABELS, digits=4, output_dict=True
        ),
        "report_text": classification_report(
            y_test, y_pred, labels=CLASS_LABELS, digits=4
        ),
        "cm": confusion_matrix(y_test, y_pred, labels=CLASS_LABELS),
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": list(y_pred),
    }
    return pipeline, metrics


if __name__ == "__main__":
    # Import via module path so custom preprocessors pickle as src.text.*, not __main__.*
    from src.text import train_tfidf_classifier as _train_tfidf

    _, m = _train_tfidf()
    print("=== C4: TF-IDF + LOGISTIC REGRESSION ===")
    print(f"Train macro-F1: {m['train_macro_f1']:.4f}")
    print(f"Test  macro-F1: {m['test_macro_f1']:.4f}")
    print("\nClassification report (test):")
    print(m["report_text"])
    print("Confusion matrix (rows=true, cols=pred):")
    print(CLASS_LABELS)
    print(m["cm"])
    print("Row sums:", m["cm"].sum(axis=1).tolist())
    print("\nTest errors:")
    for i, (txt, yt, yp) in enumerate(zip(m["X_test"], m["y_test"], m["y_pred"])):
        if yt != yp:
            print(f"  [{i}] true={yt} pred={yp} | {txt}")
