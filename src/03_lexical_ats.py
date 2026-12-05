"""
File: src/03_lexical_ats.py
Purpose: Evaluates Traditional Keyword Baselines (TF-IDF and Okapi BM25).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from logger import get_logger

logger = get_logger("03_lexical_ats")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"


def compute_tfidf_scores(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Fits TF-IDF on the training text and computes Cosine Similarity on the test set."""
    vectorizer = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True)
    train_texts = pd.concat([train_df["resume_lexical"].fillna(""), train_df["jd_lexical"].fillna("")])
    vectorizer.fit(train_texts)

    res_vecs = vectorizer.transform(test_df["resume_lexical"].fillna(""))
    jd_vecs = vectorizer.transform(test_df["jd_lexical"].fillna(""))
    return np.asarray(res_vecs.multiply(jd_vecs).sum(axis=1)).ravel()


def compute_bm25_scores(test_df: pd.DataFrame) -> np.ndarray:
    """Computes Okapi BM25 keyword overlap scores on the test pairs."""
    if len(test_df) == 0:
        return np.array([], dtype=float)

    resumes_tokens = [str(text).split() for text in test_df["resume_lexical"].fillna("")]
    jds_tokens = [str(text).split() for text in test_df["jd_lexical"].fillna("")]

    bm25 = BM25Okapi(resumes_tokens, k1=1.5, b=0.75)
    scores = np.array(
        [bm25.get_batch_scores(jds_tokens[i], [i])[0] for i in range(len(test_df))],
        dtype=float,
    )

    max_val = float(np.percentile(scores, 99))
    if max_val <= 0.0:
        max_val = float(np.max(scores)) if np.max(scores) > 0 else 1.0
    return np.clip(scores / max_val, 0.0, 1.0)


def evaluate_model(test_df: pd.DataFrame, scores: np.ndarray, model_name: str) -> dict:
    """Calculates Spearman rho, ROC-AUC, Binary F1, Accuracy, and Class Means."""
    y_3 = test_df["label_score"].values
    y_bin = test_df["is_good_fit"].values

    rho, _ = spearmanr(scores, y_3)
    rho = 0.0 if np.isnan(rho) else float(rho)
    auc_val = float(roc_auc_score(y_bin, scores))

    threshold = np.quantile(scores, 1.0 - np.mean(y_bin))
    preds = (scores >= threshold).astype(int)
    f1_val = float(f1_score(y_bin, preds))
    acc_val = float(accuracy_score(y_bin, preds))

    logger.info(
        "EVAL [%s] -> Spearman: %.4f | ROC-AUC: %.4f | F1: %.4f | Acc: %.4f",
        model_name,
        rho,
        auc_val,
        f1_val,
        acc_val,
    )
    return {
        "model": model_name,
        "spearman_rho": round(rho, 4),
        "roc_auc": round(auc_val, 4),
        "f1_score": round(f1_val, 4),
        "accuracy": round(acc_val, 4),
        "mean_no_fit": round(float(np.mean(scores[y_3 == 0])), 4),
        "mean_potential_fit": round(float(np.mean(scores[y_3 == 1])), 4),
        "mean_good_fit": round(float(np.mean(scores[y_3 == 2])), 4),
    }


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paired_path = PROCESSED_DIR / "paired_processed.csv"
    if not paired_path.exists():
        raise FileNotFoundError(f"Missing processed dataset: {paired_path}")

    df = pd.read_csv(paired_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    test_df["tfidf_score"] = compute_tfidf_scores(train_df, test_df)
    test_df["bm25_score"] = compute_bm25_scores(test_df)

    metrics = [
        evaluate_model(test_df, test_df["tfidf_score"].values, "Lexical TF-IDF (Unigram+Bigram)"),
        evaluate_model(test_df, test_df["bm25_score"].values, "Lexical Okapi BM25"),
    ]

    test_df.to_csv(RESULTS_DIR / "test_predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "benchmark_metrics.csv", index=False, encoding="utf-8")
