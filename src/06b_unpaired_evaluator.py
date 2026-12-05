"""
File: src/06b_unpaired_evaluator.py
Purpose: Evaluates 5 unsupervised retrieval models across 100 LinkedIn Jobs x 500 Kaggle Resumes.
"""

import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from logger import get_logger

logger = get_logger("06b_unpaired_evaluator")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = PROJECT_ROOT / "data" / "embeddings_cache"

MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def infer_unsupervised_domain_centroids(resumes_df: pd.DataFrame,jd_vecs: np.ndarray,res_vecs: np.ndarray,) -> np.ndarray:
    """Assigns each job to its nearest resume category centroid via cosine similarity."""
    unique_categories = sorted(resumes_df["category"].unique().tolist())
    centroids = []
    for cat in unique_categories:
        mean_vec = np.mean(res_vecs[(resumes_df["category"] == cat).values], axis=0)
        centroids.append(mean_vec / (np.linalg.norm(mean_vec) + 1e-8))

    sims = jd_vecs @ np.vstack(centroids).T
    return np.array([unique_categories[idx] for idx in np.argmax(sims, axis=1)])


def compute_unsupervised_search_matrices(jobs_df: pd.DataFrame,resumes_df: pd.DataFrame,sbert_model: SentenceTransformer,) -> tuple:
    """Computes the 100 x 500 similarity matrices across all 5 unsupervised models."""
    n_jobs, n_resumes = len(jobs_df), len(resumes_df)
    k_rrf = 60

    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    tfidf.fit(pd.concat([resumes_df["resume_lexical"].fillna(""), jobs_df["jd_lexical"].fillna("")]))
    tfidf_matrix = (tfidf.transform(jobs_df["jd_lexical"].fillna(""))@ tfidf.transform(resumes_df["resume_lexical"].fillna("")).T).toarray()

    tokenized_resumes = [str(t).split() for t in resumes_df["resume_lexical"].fillna("")]
    bm25 = BM25Okapi(tokenized_resumes, k1=1.5, b=0.75)
    bm25_matrix = np.zeros((n_jobs, n_resumes), dtype=float)
    for i, jd_lex in enumerate(jobs_df["jd_lexical"].fillna("")):
        raw_scores = bm25.get_scores(str(jd_lex).split())
        max_s = float(np.max(raw_scores)) if np.max(raw_scores) > 0 else 1.0
        bm25_matrix[i] = raw_scores / max_s

    cache_path = CACHE_DIR / "unpaired_linkedin_kaggle_vecs.npz"
    if cache_path.exists():
        cached = np.load(cache_path)
        jd_clean_vecs, res_clean_vecs = cached["jd_clean"], cached["res_clean"]
        jd_comp_vecs, res_comp_vecs = cached["jd_comp"], cached["res_comp"]
    else:
        jd_clean_vecs = sbert_model.encode(
            jobs_df["jd_clean"].fillna("").tolist(),
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        res_clean_vecs = sbert_model.encode(
            resumes_df["resume_clean"].fillna("").tolist(),
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        jd_comp_vecs = sbert_model.encode(
            jobs_df["jd_compact"].fillna("").tolist(),
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        res_comp_vecs = sbert_model.encode(
            resumes_df["resume_compact"].fillna("").tolist(),
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        np.savez_compressed(
            cache_path,
            jd_clean=jd_clean_vecs,
            res_clean=res_clean_vecs,
            jd_comp=jd_comp_vecs,
            res_comp=res_comp_vecs,
        )

    jd_dual_vecs = jd_clean_vecs + jd_comp_vecs
    jd_dual_vecs = jd_dual_vecs / (np.linalg.norm(jd_dual_vecs, axis=1, keepdims=True) + 1e-8)
    res_dual_vecs = res_clean_vecs + res_comp_vecs
    res_dual_vecs = res_dual_vecs / (np.linalg.norm(res_dual_vecs, axis=1, keepdims=True) + 1e-8)
    sbert_dual_matrix = np.clip(jd_dual_vecs @ res_dual_vecs.T, 0.0, 1.0)

    hybrid_rrf_matrix = np.zeros((n_jobs, n_resumes), dtype=float)
    for i in range(n_jobs):
        r_bm25 = (n_resumes + 1) - rankdata(bm25_matrix[i], method="average")
        r_sbert = (n_resumes + 1) - rankdata(sbert_dual_matrix[i], method="average")
        rrf_row = (1.0 / (k_rrf + r_bm25)) + (1.0 / (k_rrf + r_sbert))
        hybrid_rrf_matrix[i] = (rrf_row - rrf_row.min()) / (rrf_row.max() - rrf_row.min() + 1e-8)

    ce_cache_path = CACHE_DIR / "unpaired_angle_a_unsup_matrix.npy"
    if ce_cache_path.exists():
        angle_a_matrix = np.load(ce_cache_path)
    else:
        cross_encoder = CrossEncoder(CROSS_ENCODER_ID, device="cpu", max_length=256)
        top_k = min(20, n_resumes)
        jd_texts = jobs_df["jd_compact"].fillna("").astype(str).tolist()
        res_texts = resumes_df["resume_compact"].fillna("").astype(str).tolist()

        pairs_to_score, top_indices_per_job = [], []
        for i in range(n_jobs):
            top_indices = np.argsort(hybrid_rrf_matrix[i])[::-1][:top_k]
            top_indices_per_job.append(top_indices)
            for j in top_indices:
                pairs_to_score.append((jd_texts[i], res_texts[j]))

        logits = np.array(
            cross_encoder.predict(pairs_to_score, batch_size=64, show_progress_bar=True),
            dtype=float,
        ).reshape(n_jobs, top_k)

        angle_a_matrix = np.zeros((n_jobs, n_resumes), dtype=float)
        for i in range(n_jobs):
            r_bm25 = (n_resumes + 1) - rankdata(bm25_matrix[i], method="average")
            r_sbert = (n_resumes + 1) - rankdata(sbert_dual_matrix[i], method="average")
            rrf_row = (1.0 / (k_rrf + r_bm25)) + (1.0 / (k_rrf + r_sbert))

            r_ce = (top_k + 1) - rankdata(logits[i], method="average")
            for pos, j in enumerate(top_indices_per_job[i]):
                rrf_row[j] += 1.0 / (k_rrf + r_ce[pos])

            angle_a_matrix[i] = (rrf_row - rrf_row.min()) / (rrf_row.max() - rrf_row.min() + 1e-8)
        np.save(ce_cache_path, angle_a_matrix)

    matrices = {
        "Lexical TF-IDF": tfidf_matrix,
        "Lexical Okapi BM25": bm25_matrix,
        "Unsupervised SBERT (Dual-Window)": sbert_dual_matrix,
        "Stage-1 Hybrid RRF (BM25 + SBERT)": hybrid_rrf_matrix,
        "Proposed Angle A (RRF + CrossEnc)": angle_a_matrix,
    }
    return matrices, jd_dual_vecs, res_dual_vecs


def evaluate_unsupervised_retrieval(jobs_df: pd.DataFrame,resumes_df: pd.DataFrame,score_matrices: dict,inferred_domains: np.ndarray,sbert_matrix: np.ndarray,) -> pd.DataFrame:
    """Evaluates Cluster MRR, P@5, P@10, Semantic Density, and Non-Lexical Discovery Rate."""
    resume_cats = resumes_df["category"].values
    tfidf_matrix = score_matrices["Lexical TF-IDF"]

    rows = []
    for model_name, matrix in score_matrices.items():
        p5_list, p10_list, mrr_list, density_list, discovery_list = [], [], [], [], []
        for i in range(len(jobs_df)):
            ranked = np.argsort(matrix[i])[::-1]
            matches = (resume_cats[ranked] == inferred_domains[i]).astype(int)
            p5_list.append(np.mean(matches[:5]))
            p10_list.append(np.mean(matches[:10]))

            hits = np.where(matches == 1)[0]
            mrr_list.append(1.0 / (hits[0] + 1) if len(hits) > 0 else 0.0)

            top5 = ranked[:5]
            density_list.append(np.mean(sbert_matrix[i, top5]))
            tfidf_top10 = set(np.argsort(tfidf_matrix[i])[::-1][:10].tolist())
            discovery_list.append(sum(1 for idx in top5 if idx not in tfidf_top10) / 5.0)

        row = {
            "model": model_name,
            "Cluster_MRR": round(float(np.mean(mrr_list)), 4),
            "Cluster_P@5": round(float(np.mean(p5_list)), 4),
            "Cluster_P@10": round(float(np.mean(p10_list)), 4),
            "Top5_Semantic_Density": round(float(np.mean(density_list)), 4),
            "Non_Lexical_Discovery_Rate": round(float(np.mean(discovery_list)), 4),
        }
        rows.append(row)
        logger.info(
            "UNPAIRED [%s] -> MRR: %.4f | P@5: %.4f | Discovery: %.4f",
            model_name,
            row["Cluster_MRR"],
            row["Cluster_P@5"],
            row["Non_Lexical_Discovery_Rate"],
        )

    unpaired_df = pd.DataFrame(rows)
    unpaired_df.to_csv(RESULTS_DIR / "unpaired_linkedin_kaggle_metrics.csv", index=False, encoding="utf-8")
    return unpaired_df


def plot_fig5_unsupervised_results(unpaired_df: pd.DataFrame) -> None:
    """Generates Figure 4.5: Unsupervised Retrieval Benchmark."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(unpaired_df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=300)
    b1 = ax.bar(x - width, unpaired_df["Cluster_MRR"], width, label="Unsupervised Cluster MRR", color="#4E79A7")
    b2 = ax.bar(x, unpaired_df["Cluster_P@5"], width, label="Cluster Precision@5", color="#F28E2B")
    b3 = ax.bar(x + width, unpaired_df["Top5_Semantic_Density"], width, label="Top-5 Semantic Density", color="#59A14F")

    ax.set_ylabel("Unsupervised Retrieval Score", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Figure 4.5: Unsupervised Production Benchmark (100 LinkedIn Jobs x 500 Kaggle Resumes)",
        fontsize=11.5,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(unpaired_df["model"], fontsize=9.2, fontweight="bold", rotation=10)
    ax.set_ylim(0, 0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=9.5, loc="upper left", frameon=True)

    for group in (b1, b2, b3):
        for rect in group:
            h = rect.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_unpaired_linkedin_kaggle_eval.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    resumes_path = PROCESSED_DIR / "kaggle_resumes_processed.csv"
    jobs_path = PROCESSED_DIR / "linkedin_jobs_processed.csv"
    if not resumes_path.exists() or not jobs_path.exists():
        raise FileNotFoundError(
            "Missing processed unpaired CSVs. Run 02_preprocessor.py with unpaired raw files present."
        )

    resumes_df = pd.read_csv(resumes_path)
    jobs_df = pd.read_csv(jobs_path)
    sbert_model = SentenceTransformer(MINILM_MODEL_ID, device="cpu")

    score_matrices, jd_dual_vecs, res_dual_vecs = compute_unsupervised_search_matrices(jobs_df, resumes_df, sbert_model)
    inferred_domains = infer_unsupervised_domain_centroids(resumes_df, jd_dual_vecs, res_dual_vecs)
    unpaired_df = evaluate_unsupervised_retrieval(
        jobs_df,
        resumes_df,
        score_matrices,
        inferred_domains,
        score_matrices["Unsupervised SBERT (Dual-Window)"],
    )
    plot_fig5_unsupervised_results(unpaired_df)
