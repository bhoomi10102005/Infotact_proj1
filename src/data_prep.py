from __future__ import annotations

import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "real_grievance_v2.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "grievances_week1_cleaned.csv"
SENTIMENT_DISPLAY_ORDER = ["Critical", "Negative", "Neutral", "Positive"]
SENTIMENT_LABEL_MAP = {
    "Critical": -2,
    "Negative": -1,
    "Neutral": 0,
    "Positive": 1,
}

NEGATIONS = {"no", "not", "never", "nor", "cannot", "can't", "won't"}
DOMAIN_STOPWORDS = {
    "please",
    "kindly",
    "sir",
    "madam",
    "hello",
    "regard",
    "thanks",
    "thank",
}
STOPWORDS = set(ENGLISH_STOP_WORDS).union(DOMAIN_STOPWORDS) - NEGATIONS
TOKENIZER = RegexpTokenizer(r"[A-Za-z']+")
LEMMATIZER = WordNetLemmatizer()

IRREGULAR_MAP = {
    "buses": "bus",
    "children": "child",
    "citizens": "citizen",
    "complaints": "complaint",
    "drains": "drain",
    "feet": "foot",
    "geese": "goose",
    "leaks": "leak",
    "men": "man",
    "meters": "meter",
    "mice": "mouse",
    "people": "person",
    "potholes": "pothole",
    "roads": "road",
    "services": "service",
    "teeth": "tooth",
    "women": "woman",
    "workers": "worker",
}


def wordnet_available() -> bool:
    try:
        nltk.data.find("corpora/wordnet")
        nltk.data.find("corpora/omw-1.4")
        return True
    except LookupError:
        return False


def light_lemmatize(token: str) -> str:
    if token in NEGATIONS:
        return token
    if token in IRREGULAR_MAP:
        return IRREGULAR_MAP[token]
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ves") and len(token) > 4:
        return token[:-3] + "f"
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if token.endswith(("ches", "shes", "sses", "xes", "zes")) and len(token) > 4:
        return token[:-2]
    if token.endswith("es") and len(token) > 4:
        return token[:-1]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def normalize_token(token: str) -> str:
    if wordnet_available():
        return LEMMATIZER.lemmatize(token)
    return light_lemmatize(token)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    tokens = TOKENIZER.tokenize(text)

    cleaned_tokens = []
    for token in tokens:
        if token in STOPWORDS:
            continue
        if len(token) < 2:
            continue
        normalized = normalize_token(token)
        if normalized:
            cleaned_tokens.append(normalized)
    return " ".join(cleaned_tokens)


def load_processed_grievances(processed_path: Path | None = None) -> pd.DataFrame:
    path = processed_path or PROCESSED_DATA_PATH
    if path.exists():
        return pd.read_csv(path)

    df = pd.read_csv(RAW_DATA_PATH)
    df["clean_text"] = df["text"].apply(clean_text)
    df["text_word_count"] = df["text"].fillna("").str.split().str.len()
    df["clean_word_count"] = df["clean_text"].str.split().str.len()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_department_training_frame(processed_path: Path | None = None, deduplicate: bool = True) -> pd.DataFrame:
    df = load_processed_grievances(processed_path)
    training_df = df.loc[:, ["text", "clean_text", "department"]].dropna().copy()

    if deduplicate:
        training_df = training_df.drop_duplicates(subset=["text", "department"]).reset_index(drop=True)

    training_df["text"] = training_df["text"].astype(str)
    training_df["clean_text"] = training_df["clean_text"].astype(str)
    training_df["department"] = training_df["department"].astype(str)
    return training_df


def load_sentiment_training_frame(processed_path: Path | None = None, deduplicate: bool = True) -> pd.DataFrame:
    df = load_processed_grievances(processed_path)
    training_df = df.loc[:, ["text", "clean_text", "sentiment_text", "sentiment_label"]].dropna().copy()

    if deduplicate:
        training_df = training_df.drop_duplicates(subset=["text", "sentiment_text"]).reset_index(drop=True)

    training_df["text"] = training_df["text"].astype(str)
    training_df["clean_text"] = training_df["clean_text"].astype(str)
    training_df["sentiment_text"] = training_df["sentiment_text"].astype(str)
    training_df["sentiment_label"] = training_df["sentiment_label"].astype(int)
    return training_df
