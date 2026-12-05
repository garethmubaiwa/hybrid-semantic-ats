"""
File: src/04_semantic_biencoder.py
Purpose: Evaluates Zero-Shot Bi-Encoder Transformers (SBERT MiniLM and JobBERT-v3).
"""

import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from logger import get_logger

logger = get_logger("04_semantic_biencoder")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
CACHE_DIR = PROJECT_ROOT / "data" / "embeddings_cache"

MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
JOBBERT_MODEL_ID = "TechWolf/JobBERT-v3"


def compute_cosine_scores(df: pd.DataFrame,model_id: str,res_col: str,jd_col: str,cache_name: str,) -> np.ndarray:
    """Encodes Resume and JD columns using a Bi-Encoder and returns Cosine Similarities."""
    cache_path = CACHE_DIR / f"{cache_name}_scores.npy"
    if cache_path.exists():
        logger.info("Loading cached scores from: %s", cache_path)
        return np.load(cache_path)

    logger.info("Running Bi-Encoder '%s' on %s...", model_id, cache_name)
    model = SentenceTransformer(model_id, device="cpu")

    res_vecs = model.encode(df[res_col].fillna("").tolist(),batch_size=64,normalize_embeddings=True,show_progress_bar=True,)
    jd_vecs = model.encode(df[jd_col].fillna("").tolist(),batch_size=64,normalize_embeddings=True,show_progress_bar=True,)

    scores = np.sum(res_vecs * jd_vecs, axis=1)
    np.save(cache_path, scores)
    return scores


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

    logger.info("EVAL [%s] -> Spearman: %.4f | ROC-AUC: %.4f | F1: %.4f | Acc: %.4f",model_name,rho,auc_val,f1_val,acc_val,)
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = RESULTS_DIR / "test_predictions.csv"
    metrics_path = RESULTS_DIR / "benchmark_metrics.csv"
    if not pred_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Run 03_lexical_ats.py before 04_semantic_biencoder.py.")

    test_df = pd.read_csv(pred_path)
    metrics_df = pd.read_csv(metrics_path)

    sbert_clean = compute_cosine_scores(test_df, MINILM_MODEL_ID, "resume_clean", "jd_clean", "minilm_clean")
    sbert_comp = compute_cosine_scores(test_df, MINILM_MODEL_ID, "resume_compact", "jd_compact", "minilm_compact")
    jobbert_clean = compute_cosine_scores(test_df, JOBBERT_MODEL_ID, "resume_clean", "jd_clean", "jobbert_clean")
    jobbert_comp = compute_cosine_scores(test_df, JOBBERT_MODEL_ID, "resume_compact", "jd_compact", "jobbert_compact")

    test_df["sbert_minilm_score"] = 0.5 * sbert_clean + 0.5 * sbert_comp
    test_df["jobbert_score"] = 0.5 * jobbert_clean + 0.5 * jobbert_comp
    test_df["dual_semantic_score"] = 0.5 * test_df["sbert_minilm_score"] + 0.5 * test_df["jobbert_score"]

    new_rows = [
        evaluate_model(test_df, test_df["sbert_minilm_score"].values, "Semantic SBERT (all-MiniLM-L6-v2)"),
        evaluate_model(test_df, test_df["jobbert_score"].values, "HR-Domain Transformer (JobBERT-v3)"),
        evaluate_model(test_df, test_df["dual_semantic_score"].values, "Dual-Semantic (MiniLM + JobBERT-v3)"),
    ]

    test_df.to_csv(pred_path, index=False, encoding="utf-8")
    base_df = metrics_df[~metrics_df["model"].isin([r["model"] for r in new_rows])]
    pd.concat([base_df, pd.DataFrame(new_rows)], ignore_index=True).to_csv(
        metrics_path, index=False, encoding="utf-8"
    )
