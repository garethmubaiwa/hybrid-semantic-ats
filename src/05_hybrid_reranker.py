"""
File: src/05_hybrid_reranker.py
Purpose:
    Trains Tier 1 (Domain-Adapted Dual-Window SBERT) and Tier 2 (Proposed Angle A-Hybrid Meta-Learner) via 5-Fold Stratified Cross-Validation.
"""

import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from logger import get_logger

logger = get_logger("05_hybrid_reranker")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
CACHE_DIR = PROJECT_ROOT / "data" / "embeddings_cache"

MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def encode_text_column(series: pd.Series, model: SentenceTransformer) -> np.ndarray:
    """Encodes unique texts in deterministic order and maps back to all rows."""
    texts = series.fillna("").astype(str).tolist()
    unique_texts = list(dict.fromkeys(texts))

    unique_vecs = model.encode(
        unique_texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    text_to_index = {text: idx for idx, text in enumerate(unique_texts)}
    return unique_vecs[[text_to_index[t] for t in texts]]


def get_or_compute_embeddings(df: pd.DataFrame, model: SentenceTransformer) -> tuple:
    """Loads or computes Dual-Window SBERT embeddings."""
    cache_file = CACHE_DIR / "full_corpus_dual_window_vecs.npz"
    if cache_file.exists():
        logger.info("Loading cached Dual-Window embeddings from: %s", cache_file)
        data = np.load(cache_file)
        return data["res_clean"], data["jd_clean"], data["res_compact"], data["jd_compact"]

    logger.info("Computing Dual-Window SBERT embeddings...")
    res_clean = encode_text_column(df["resume_clean"], model)
    jd_clean = encode_text_column(df["jd_clean"], model)
    res_compact = encode_text_column(df["resume_compact"], model)
    jd_compact = encode_text_column(df["jd_compact"], model)

    np.savez_compressed(
        cache_file,
        res_clean=res_clean,
        jd_clean=jd_clean,
        res_compact=res_compact,
        jd_compact=jd_compact,
    )
    return res_clean, jd_clean, res_compact, jd_compact


def get_or_compute_cross_encoder(df: pd.DataFrame) -> np.ndarray:
    """Loads or computes Cross-Encoder scores, standardized strictly on the training split."""
    cache_path = CACHE_DIR / "cross_encoder_full_scores.npy"
    if cache_path.exists():
        logger.info("Loading cached Cross-Encoder scores from: %s", cache_path)
        return np.load(cache_path)

    logger.info("Running Cross-Encoder ('%s') on %d pairs...", CROSS_ENCODER_ID, len(df))
    cross_encoder = CrossEncoder(CROSS_ENCODER_ID, device="cpu", max_length=256)
    pairs = list(zip(df["jd_compact"].fillna(""), df["resume_compact"].fillna("")))
    raw_logits = np.array(
        cross_encoder.predict(pairs, batch_size=64, show_progress_bar=True),
        dtype=float,
    )

    train_mask = (df["split"] == "train").values
    train_mean = float(np.mean(raw_logits[train_mask]))
    train_std = float(np.std(raw_logits[train_mask])) + 1e-8
    probs = 1.0 / (1.0 + np.exp(-((raw_logits - train_mean) / train_std)))

    np.save(cache_path, probs)
    test_mask = (df["split"] == "test").values
    np.save(CACHE_DIR / "cross_encoder_test_scores.npy", probs[test_mask])
    return probs


def compute_rrf(test_df: pd.DataFrame, k: int = 60) -> np.ndarray:
    """Per-job Unsupervised Reciprocal Rank Fusion (BM25 + SBERT + CrossEncoder)."""
    scores = np.zeros(len(test_df), dtype=float)
    for _, group in test_df.groupby("jd_clean"):
        idx = group.index.values
        n = len(group)
        if n <= 1:
            scores[idx] = 0.5
            continue

        rank_bm25 = (n + 1) - rankdata(group["bm25_score"])
        rank_sbert = (n + 1) - rankdata(group["multi_window_semantic"])
        rank_ce = (n + 1) - rankdata(group["cross_encoder_score"])

        rrf = (1.0 / (k + rank_bm25)) + (1.0 / (k + rank_sbert)) + (1.0 / (k + rank_ce))
        scores[idx] = (rrf - rrf.min()) / (rrf.max() - rrf.min() + 1e-8)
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paired_path = PROCESSED_DIR / "paired_processed.csv"
    pred_path = RESULTS_DIR / "test_predictions.csv"
    metrics_path = RESULTS_DIR / "benchmark_metrics.csv"
    for p in (paired_path, pred_path, metrics_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input file: {p}")

    full_df = pd.read_csv(paired_path)
    test_df = pd.read_csv(pred_path)
    metrics_df = pd.read_csv(metrics_path)

    train_mask = (full_df["split"] == "train").values
    test_mask = (full_df["split"] == "test").values
    if int(np.sum(test_mask)) != len(test_df):
        raise ValueError(
            "Row count mismatch between paired_processed.csv test split and test_predictions.csv."
        )

    y_binary = full_df["is_good_fit"].values

    sbert_model = SentenceTransformer(MINILM_MODEL_ID, device="cpu")
    res_clean, jd_clean, res_comp, jd_comp = get_or_compute_embeddings(full_df, sbert_model)
    ce_scores = get_or_compute_cross_encoder(full_df)

    sim_clean = np.sum(res_clean * jd_clean, axis=1, keepdims=True)
    sim_comp = np.sum(res_comp * jd_comp, axis=1, keepdims=True)

    test_df["multi_window_semantic"] = (
        0.5 * sim_clean[test_mask].ravel() + 0.5 * sim_comp[test_mask].ravel()
    )
    test_df["cross_encoder_score"] = ce_scores[test_mask]
    test_df["hybrid_rrf_score"] = compute_rrf(test_df)

    X_semantic = np.hstack([
        sim_clean,
        sim_comp,
        res_clean * jd_clean,
        np.abs(res_clean - jd_clean),
        res_comp * jd_comp,
        np.abs(res_comp - jd_comp),
    ])

    tfidf_vec = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
    tfidf_vec.fit(
        pd.concat([
            full_df.loc[train_mask, "resume_lexical"].fillna(""),
            full_df.loc[train_mask, "jd_lexical"].fillna(""),
        ])
    )
    res_tfidf = tfidf_vec.transform(full_df["resume_lexical"].fillna(""))
    jd_tfidf = tfidf_vec.transform(full_df["jd_lexical"].fillna(""))
    lexical_scores = np.asarray(res_tfidf.multiply(jd_tfidf).sum(axis=1)).ravel()

    logger.info("Training Tier 1 (Domain-Adapted SBERT) and Tier 2 (Angle A Meta-Learner)...")
    tier1_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=500, random_state=42),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_tier1 = cross_val_predict(
        tier1_model,
        X_semantic[train_mask],
        y_binary[train_mask],
        cv=cv,
        method="predict_proba",
    )[:, 1]
    tier1_model.fit(X_semantic[train_mask], y_binary[train_mask])
    tier1_test_preds = tier1_model.predict_proba(X_semantic[test_mask])[:, 1]

    X_meta_train = np.column_stack([oof_tier1, ce_scores[train_mask], lexical_scores[train_mask]])
    X_meta_test = np.column_stack([tier1_test_preds, ce_scores[test_mask], lexical_scores[test_mask]])

    meta_learner = LogisticRegression(random_state=42)
    meta_learner.fit(X_meta_train, y_binary[train_mask])
    angle_a_test_preds = meta_learner.predict_proba(X_meta_test)[:, 1]

    raw_weights = np.maximum(meta_learner.coef_[0], 0.0)
    norm_weights = (
        raw_weights / np.sum(raw_weights)
        if np.sum(raw_weights) > 0
        else np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    )
    w_sbert, w_ce, w_lex = float(norm_weights[0]), float(norm_weights[1]), float(norm_weights[2])
    logger.info(
        "Learned Angle A Weights -> SBERT: %.1f%% | Cross-Encoder: %.1f%% | Lexical: %.1f%%",
        w_sbert * 100,
        w_ce * 100,
        w_lex * 100,
    )

    joblib.dump(
        {"live_weights": {"w_sbert": w_sbert, "w_ce": w_ce, "w_lex": w_lex}},
        CACHE_DIR / "angle_a_trained_bundle.joblib",
    )

    test_df["adapted_sbert_score"] = tier1_test_preds
    test_df["angle_a_hybrid_score"] = angle_a_test_preds
    test_df.to_csv(pred_path, index=False, encoding="utf-8")

    new_metrics = [
        evaluate_model(
            test_df,
            test_df["hybrid_rrf_score"].values,
            "Unsupervised Hybrid RRF (BM25 + SBERT + CrossEnc)",
        ),
        evaluate_model(
            test_df,
            tier1_test_preds,
            "Domain-Adapted Transformer (Dual-Window SBERT)",
        ),
        evaluate_model(
            test_df,
            angle_a_test_preds,
            "Proposed Angle A: Hybrid Neural ATS (Full Pipeline)",
        ),
    ]
    base_metrics_df = metrics_df[~metrics_df["model"].isin([m["model"] for m in new_metrics])]
    pd.concat([base_metrics_df, pd.DataFrame(new_metrics)], ignore_index=True).to_csv(
        metrics_path, index=False, encoding="utf-8"
    )
