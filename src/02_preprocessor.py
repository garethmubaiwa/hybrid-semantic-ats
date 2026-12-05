"""
File: src/02_preprocessor.py
Purpose: Cleans text for Transformers and Lexical models, and extracts a
         compact profile with HR/EEO boilerplate removed.
"""

import html
import re
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from logger import get_logger

logger = get_logger("02_preprocessor")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STOPWORDS = set(ENGLISH_STOP_WORDS) - {"no", "not", "c", "r"}

BOILERPLATE_PHRASES = [
    "equal opportunity", "eeo", "without regard to race", "sexual orientation",
    "veteran status", "protected veteran", "reasonable accommodations",
    "dental and vision", "medical, dental", "401k", "compensation:",
    "salary range", "base + equity",
]


def clean_text_for_transformers(raw_text: str) -> str:
    """Removes HTML tags, URLs, and emails while keeping natural sentences."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""

    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " ", text)
    text = re.sub(r"[^\w\s\.,;:/\+\-#\(\)&%\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text_for_lexical(clean_text: str) -> str:
    """Lowercases text and removes stopwords while keeping C++, C#, .NET, Node.js."""
    if not isinstance(clean_text, str) or not clean_text.strip():
        return ""

    text = clean_text.lower()
    raw_tokens = re.findall(r"\.?[a-z0-9]+(?:[\.\-/][a-z0-9]+)*[\+\#]*", text)

    kept_words = []
    for word in raw_tokens:
        if not word.startswith(".net"):
            word = word.lstrip(".-/")
        word = word.rstrip(".-/")

        if word and word not in STOPWORDS:
            if len(word) > 1 or word in {"c", "r"}:
                kept_words.append(word)

    return " ".join(kept_words)


def extract_compact_profile(raw_text: str, max_words: int = 85) -> str:
    """Removes HR/EEO boilerplate lines and keeps the first max_words words."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""

    lines = re.split(r"[\n\r•]+|(?<=[\.\!\?])\s+", raw_text)
    kept_words = []

    for line in lines:
        clean_line = clean_text_for_transformers(line)
        words = clean_line.split()
        if len(words) < 3:
            continue

        lower_line = clean_line.lower()
        if any(phrase in lower_line for phrase in BOILERPLATE_PHRASES):
            continue

        remaining = max_words - len(kept_words)
        if remaining <= 0:
            break
        kept_words.extend(words[:remaining])

    if not kept_words:
        return " ".join(clean_text_for_transformers(raw_text).split()[:max_words])
    return " ".join(kept_words)


def find_text_column(df: pd.DataFrame, candidates: tuple[str, ...], file_label: str) -> str:
    """Returns the first matching text column name from candidates."""
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(
        f"None of {candidates} found in {file_label}. Available columns: {df.columns.tolist()}"
    )


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    paired_in = RAW_DIR / "paired_evaluation_data.csv"
    if not paired_in.exists():
        raise FileNotFoundError(f"Missing required raw dataset: {paired_in}")

    logger.info("Preprocessing paired dataset...")
    df = pd.read_csv(paired_in)
    df["resume_clean"] = df["resume_text"].fillna("").apply(clean_text_for_transformers)
    df["jd_clean"] = df["job_description_text"].fillna("").apply(clean_text_for_transformers)
    df["resume_lexical"] = df["resume_clean"].apply(normalize_text_for_lexical)
    df["jd_lexical"] = df["jd_clean"].apply(normalize_text_for_lexical)
    df["resume_compact"] = df["resume_text"].fillna("").apply(extract_compact_profile)
    df["jd_compact"] = df["job_description_text"].fillna("").apply(extract_compact_profile)

    paired_out = PROCESSED_DIR / "paired_processed.csv"
    df.to_csv(paired_out, index=False, encoding="utf-8")
    logger.info("Saved processed paired dataset to: %s", paired_out)

    res_in = RAW_DIR / "kaggle_resumes_sample.csv"
    if res_in.exists():
        res_df = pd.read_csv(res_in)
        res_col = find_text_column(res_df, ("resume_text", "Resume_str", "resume"), res_in.name)
        res_df["resume_clean"] = res_df[res_col].fillna("").apply(clean_text_for_transformers)
        res_df["resume_lexical"] = res_df["resume_clean"].apply(normalize_text_for_lexical)
        res_df["resume_compact"] = res_df[res_col].fillna("").apply(extract_compact_profile)
        res_df.to_csv(PROCESSED_DIR / "kaggle_resumes_processed.csv", index=False, encoding="utf-8")
        logger.info("Saved processed Kaggle resumes.")

    jobs_in = RAW_DIR / "linkedin_jobs_sample.csv"
    if jobs_in.exists():
        jobs_df = pd.read_csv(jobs_in)
        jd_col = find_text_column(
            jobs_df,
            ("jd_text", "job_description_text", "description", "job_description"),
            jobs_in.name,
        )
        jobs_df["jd_clean"] = jobs_df[jd_col].fillna("").apply(clean_text_for_transformers)
        jobs_df["jd_lexical"] = jobs_df["jd_clean"].apply(normalize_text_for_lexical)
        jobs_df["jd_compact"] = jobs_df[jd_col].fillna("").apply(extract_compact_profile)
        jobs_df.to_csv(PROCESSED_DIR / "linkedin_jobs_processed.csv", index=False, encoding="utf-8")
        logger.info("Saved processed LinkedIn jobs.")