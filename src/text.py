"""Ticket text cleaning, TF-IDF, embedding and classification helpers (Part C)."""

import math
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CLASS_LABELS = [
    "app_or_account",
    "food_quality",
    "late_delivery",
    "payment_failure",
    "refund_status",
    "wrong_or_missing_item",
]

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
