"""Ticket text cleaning, TF-IDF, embedding and classification helpers (Part C)."""

import math
import os
import re
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
LABEL_TO_IDX = {label: i for i, label in enumerate(CLASS_LABELS)}

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
RANDOM_STATE = 42

_STEMMER = PorterStemmer()
_STOP_WORDS = set(ENGLISH_STOP_WORDS)
_EMBED_MODEL_CACHE = {}
_MLP_MODEL_CACHE = {}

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


def get_embedding_model(model_name=EMBED_MODEL_NAME):
    """Load and cache the sentence-transformers model (local cache first, download fallback)."""
    if model_name not in _EMBED_MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        try:
            _EMBED_MODEL_CACHE[model_name] = SentenceTransformer(
                model_name, local_files_only=True
            )
        except Exception:
            _EMBED_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBED_MODEL_CACHE[model_name]


def encode_texts(texts, model_name=EMBED_MODEL_NAME, batch_size=64):
    """Encode a list of strings with all-MiniLM-L6-v2 and assert 384 columns."""
    model = get_embedding_model(model_name)
    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    assert embeddings.ndim == 2 and embeddings.shape[1] == EMBED_DIM, (
        f"Expected ({len(texts)}, {EMBED_DIM}) embeddings, got {embeddings.shape}"
    )
    return embeddings


class TicketMLP(nn.Module):
    """Small PyTorch MLP mapping 384-dim sentence embeddings to raw class logits."""

    def __init__(self, input_dim=EMBED_DIM, hidden_dim=128, num_classes=len(CLASS_LABELS), dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)  # raw logits (no softmax before CrossEntropyLoss)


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
    y_pred = list(pipeline.predict(X_test))
    train_pred = list(pipeline.predict(X_train))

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
        "y_pred": y_pred,
    }
    return pipeline, metrics


def train_mlp_classifier(
    save_path=MLP_MODEL_PATH,
    epochs=120,
    lr=1e-3,
    weight_decay=1e-4,
    dropout=0.3,
    hidden_dim=128,
):
    """Train sentence-embedding PyTorch MLP (C5) and save weights to models/."""
    torch.manual_seed(RANDOM_STATE)
    X_train_raw, X_test_raw, y_train_str, y_test_str = get_ticket_split()

    X_train_emb = encode_texts([light_clean_text(t) for t in X_train_raw])
    X_test_emb = encode_texts([light_clean_text(t) for t in X_test_raw])

    X_train_t = torch.tensor(X_train_emb, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_emb, dtype=torch.float32)
    y_train_t = torch.tensor([LABEL_TO_IDX[y] for y in y_train_str], dtype=torch.long)

    model = TicketMLP(
        input_dim=EMBED_DIM,
        hidden_dim=hidden_dim,
        num_classes=len(CLASS_LABELS),
        dropout=dropout,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_history = []
    model.train()
    for epoch in range(1, epochs + 1):
        # Explicit 5-step training loop in required order
        optimizer.zero_grad()
        logits = model(X_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            loss_history.append((epoch, float(loss.item())))

    # Evaluation mode with no gradient updates
    model.eval()
    with torch.no_grad():
        train_logits = model(X_train_t)
        test_logits = model(X_test_t)
        train_pred_idx = torch.argmax(train_logits, dim=1).numpy()
        test_pred_idx = torch.argmax(test_logits, dim=1).numpy()

    train_pred = [CLASS_LABELS[i] for i in train_pred_idx]
    test_pred = [CLASS_LABELS[i] for i in test_pred_idx]

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), save_path)

    metrics = {
        "embed_shape_train": X_train_emb.shape,
        "embed_shape_test": X_test_emb.shape,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "loss_history": loss_history,
        "train_macro_f1": float(f1_score(y_train_str, train_pred, average="macro")),
        "test_macro_f1": float(f1_score(y_test_str, test_pred, average="macro")),
        "train_report_text": classification_report(
            y_train_str, train_pred, labels=CLASS_LABELS, digits=4
        ),
        "report": classification_report(
            y_test_str, test_pred, labels=CLASS_LABELS, digits=4, output_dict=True
        ),
        "report_text": classification_report(
            y_test_str, test_pred, labels=CLASS_LABELS, digits=4
        ),
        "cm": confusion_matrix(y_test_str, test_pred, labels=CLASS_LABELS),
        "X_test": X_test_raw,
        "y_test": y_test_str,
        "y_pred": test_pred,
    }
    return model, metrics


def load_mlp_classifier(model_path=MLP_MODEL_PATH):
    """Load and cache the trained TicketMLP weights for routing inference."""
    if model_path not in _MLP_MODEL_CACHE:
        model = TicketMLP(
            input_dim=EMBED_DIM,
            hidden_dim=128,
            num_classes=len(CLASS_LABELS),
            dropout=0.3,
        )
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        _MLP_MODEL_CACHE[model_path] = model
    return _MLP_MODEL_CACHE[model_path]


def classify_ticket(text):
    """Classify a ticket message using the chosen MiniLM + PyTorch MLP router.

    Returns (category, confidence) where confidence is the softmax probability.
    """
    cleaned = light_clean_text(text)
    emb = encode_texts([cleaned])
    x = torch.tensor(emb, dtype=torch.float32)

    model = load_mlp_classifier()
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(probs).item())
        conf = float(probs[idx].item())

    return CLASS_LABELS[idx], conf


if __name__ == "__main__":
    # Import via module path so custom preprocessors pickle as src.text.*, not __main__.*
    from src.text import (
        train_mlp_classifier as _train_mlp,
        train_tfidf_classifier as _train_tfidf,
    )

    _, m_tfidf = _train_tfidf()
    print("=== C4: TF-IDF + LOGISTIC REGRESSION ===")
    print(f"Train macro-F1: {m_tfidf['train_macro_f1']:.4f}")
    print(f"Test  macro-F1: {m_tfidf['test_macro_f1']:.4f}")
    print(m_tfidf["report_text"])
    print("Confusion matrix:", m_tfidf["cm"].tolist(), "Row sums:", m_tfidf["cm"].sum(axis=1).tolist())

    _, m_mlp = _train_mlp()
    print("\n=== C5: MINILM EMBEDDINGS + PYTORCH MLP ===")
    print("Embed shapes:", m_mlp["embed_shape_train"], m_mlp["embed_shape_test"])
    print("Optimizer: Adam | lr:", m_mlp["lr"], "| weight_decay:", m_mlp["weight_decay"], "| dropout:", m_mlp["dropout"])
    print("Loss history (every 10 epochs):", m_mlp["loss_history"])
    print(f"Train macro-F1: {m_mlp['train_macro_f1']:.4f}")
    print(f"Test  macro-F1: {m_mlp['test_macro_f1']:.4f}")
    print("Train report:")
    print(m_mlp["train_report_text"])
    print("Test report:")
    print(m_mlp["report_text"])
    print("Confusion matrix:", m_mlp["cm"].tolist(), "Row sums:", m_mlp["cm"].sum(axis=1).tolist())
    print("\n=== C6: COMPARISON ===")
    print(f"{'Class':24s} {'TFIDF_F1':>10s} {'MLP_F1':>10s}")
    for c in CLASS_LABELS:
        print(f"{c:24s} {m_tfidf['report'][c]['f1-score']:10.4f} {m_mlp['report'][c]['f1-score']:10.4f}")
    print(f"{'macro_f1':24s} {m_tfidf['test_macro_f1']:10.4f} {m_mlp['test_macro_f1']:10.4f}")
    print("\n=== TF-IDF TEST ERRORS ===")
    for i, (txt, yt, yp) in enumerate(zip(m_tfidf["X_test"], m_tfidf["y_test"], m_tfidf["y_pred"])):
        if yt != yp:
            print(f"  [TFIDF #{i}] true={yt} pred={yp} | {txt}")
    print("\n=== MLP TEST ERRORS ===")
    for i, (txt, yt, yp) in enumerate(zip(m_mlp["X_test"], m_mlp["y_test"], m_mlp["y_pred"])):
        if yt != yp:
            print(f"  [MLP #{i}] true={yt} pred={yp} | {txt}")
