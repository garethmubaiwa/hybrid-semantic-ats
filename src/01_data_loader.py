"""
File: src/01_data_loader.py
Purpose: Automatically downloads and caches the paired Hugging Face dataset
         and the two unpaired Kaggle datasets into data/raw/.
"""

from pathlib import Path
import kagglehub
import pandas as pd
from datasets import load_dataset
from logger import get_logger

logger = get_logger("01_data_loader")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

LABEL_TO_SCORE = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}


def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures label_score (0/1/2) and is_good_fit (0/1) columns exist."""
    if "label_score" in df.columns and "is_good_fit" in df.columns:
        return df

    if "label" not in df.columns:
        raise KeyError(f"Expected 'label' column. Available columns: {df.columns.tolist()}")

    df["label_score"] = df["label"].map(LABEL_TO_SCORE)
    if df["label_score"].isna().any():
        unknown = df.loc[df["label_score"].isna(), "label"].unique().tolist()
        raise ValueError(f"Unexpected label values found: {unknown}")

    df["label_score"] = df["label_score"].astype(int)
    df["is_good_fit"] = (df["label_score"] == 2).astype(int)
    return df


def load_paired_dataset() -> pd.DataFrame:
    """Loads or downloads the 8,000 labeled resume-job pairs from Hugging Face."""
    out_path = RAW_DIR / "paired_evaluation_data.csv"
    if out_path.exists():
        logger.info("Loading cached paired dataset from: %s", out_path)
        df = pd.read_csv(out_path)
        if "label_score" not in df.columns or "is_good_fit" not in df.columns:
            df = add_label_columns(df)
            df.to_csv(out_path, index=False, encoding="utf-8")
        return df

    logger.info("Downloading Hugging Face dataset: cnamuangtoun/resume-job-description-fit")
    try:
        ds = load_dataset("cnamuangtoun/resume-job-description-fit")
    except Exception as exc:
        logger.error("Failed to download paired dataset: %s", exc)
        raise

    train_df = pd.DataFrame(ds["train"])
    train_df["split"] = "train"

    test_df = pd.DataFrame(ds["test"])
    test_df["split"] = "test"

    df = pd.concat([train_df, test_df], ignore_index=True)
    df = add_label_columns(df)

    df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved %d paired rows to: %s", len(df), out_path)
    return df


def load_kaggle_resumes(n_samples: int = 500) -> pd.DataFrame:
    """Downloads snehaanbhawal/resume-dataset via kagglehub and saves a 500-row sample."""
    out_path = RAW_DIR / "kaggle_resumes_sample.csv"
    if out_path.exists():
        logger.info("Loading cached Kaggle resumes from: %s", out_path)
        return pd.read_csv(out_path)

    logger.info("Downloading Kaggle dataset: snehaanbhawal/resume-dataset")
    dataset_dir = Path(kagglehub.dataset_download("snehaanbhawal/resume-dataset"))
    csv_files = list(dataset_dir.rglob("Resume.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Resume.csv not found inside {dataset_dir}")

    df = pd.read_csv(csv_files[0])
    df = df.rename(columns={"ID": "resume_id", "Category": "category", "Resume_str": "resume_text"})
    df = df[["resume_id", "category", "resume_text"]].dropna(subset=["resume_text"])
    df = df[df["resume_text"].str.strip().str.len() > 100]

    sample_df = df.sample(n=min(n_samples, len(df)), random_state=42).reset_index(drop=True)
    sample_df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved %d Kaggle resumes to: %s", len(sample_df), out_path)
    return sample_df


def load_linkedin_jobs(n_samples: int = 100) -> pd.DataFrame:
    """Downloads arshkon/linkedin-job-postings via kagglehub and saves a 100-row sample."""
    out_path = RAW_DIR / "linkedin_jobs_sample.csv"
    if out_path.exists():
        logger.info("Loading cached LinkedIn jobs from: %s", out_path)
        return pd.read_csv(out_path)

    logger.info("Downloading Kaggle dataset: arshkon/linkedin-job-postings")
    dataset_dir = Path(kagglehub.dataset_download("arshkon/linkedin-job-postings"))
    csv_files = list(dataset_dir.rglob("postings.csv"))
    if not csv_files:
        raise FileNotFoundError(f"postings.csv not found inside {dataset_dir}")

    df = pd.read_csv(csv_files[0], usecols=["title", "description"])
    df = df.rename(columns={"description": "jd_text"}).dropna(subset=["title", "jd_text"])
    df = df[df["jd_text"].str.strip().str.len() > 200]

    sample_df = df.sample(n=min(n_samples, len(df)), random_state=42).reset_index(drop=True)
    sample_df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved %d LinkedIn jobs to: %s", len(sample_df), out_path)
    return sample_df


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    load_paired_dataset()
    load_kaggle_resumes(n_samples=500)
    load_linkedin_jobs(n_samples=100)
    logger.info("Data loading stage complete.")