"""
File: src/06_evaluator.py
Purpose: Computes Per-Job IR Ranking Metrics (MRR, P@5, nDCG@5/10) and generates : Figures 4.1 - 4.4 in data/results/figures/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, ndcg_score

from logger import get_logger

logger = get_logger("06_evaluator")

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

MODEL_SCORE_COLUMNS = {
    "tfidf_score": "Lexical TF-IDF",
    "bm25_score": "Lexical Okapi BM25",
    "sbert_minilm_score": "Zero-Shot SBERT (MiniLM)",
    "jobbert_score": "Zero-Shot JobBERT-v3",
    "dual_semantic_score": "Dual-Semantic (MiniLM + JobBERT-v3)",
    "hybrid_rrf_score": "Unsupervised Hybrid RRF",
    "adapted_sbert_score": "Domain-Adapted SBERT",
    "angle_a_hybrid_score": "Proposed Angle A Hybrid",
}


def compute_ir_ranking_metrics_per_job(test_df: pd.DataFrame) -> pd.DataFrame:
    """Computes MRR, Precision@5, nDCG@5, and nDCG@10 across multi-applicant jobs."""
    job_groups = [group for _, group in test_df.groupby("jd_clean")if len(group) >= 5 and group["is_good_fit"].sum() >= 1]
    if not job_groups:
        raise ValueError("No multi-applicant job groups with at least 1 Good Fit found.")

    logger.info("Evaluating IR ranking across %d multi-applicant jobs...", len(job_groups))
    ir_rows = []
    for col_name, display_name in MODEL_SCORE_COLUMNS.items():
        if col_name not in test_df.columns:
            continue

        mrr_list, p5_good_list, p5_any_list, ndcg5_list, ndcg10_list = [], [], [], [], []
        for group in job_groups:
            ranked = group.sort_values(by=col_name, ascending=False, kind="mergesort").reset_index(drop=True)
            true_good = ranked["is_good_fit"].values
            true_graded = ranked["label_score"].values
            pred_scores = ranked[col_name].values

            good_idx = np.where(true_good == 1)[0]
            mrr_list.append(1.0 / (good_idx[0] + 1) if len(good_idx) > 0 else 0.0)
            p5_good_list.append(np.mean(true_good[:5]))
            p5_any_list.append(np.mean((true_graded[:5] >= 1).astype(int)))
            ndcg5_list.append(ndcg_score([true_graded], [pred_scores], k=5))
            ndcg10_list.append(ndcg_score([true_graded], [pred_scores], k=10))

        row = {
            "model": display_name,
            "MRR": round(float(np.mean(mrr_list)), 4),
            "Precision@5 (Good Fit)": round(float(np.mean(p5_good_list)), 4),
            "Precision@5 (Any Fit)": round(float(np.mean(p5_any_list)), 4),
            "nDCG@5": round(float(np.mean(ndcg5_list)), 4),
            "nDCG@10": round(float(np.mean(ndcg10_list)), 4),
        }
        ir_rows.append(row)
        logger.info(
            "IR [%s] -> MRR: %.4f | P@5: %.4f | nDCG@5: %.4f | nDCG@10: %.4f",
            display_name,
            row["MRR"],
            row["Precision@5 (Good Fit)"],
            row["nDCG@5"],
            row["nDCG@10"],
        )

    ir_df = pd.DataFrame(ir_rows)
    ir_df.to_csv(RESULTS_DIR / "ir_ranking_metrics.csv", index=False, encoding="utf-8")
    return ir_df


def plot_fig1_overall_metrics(metrics_df: pd.DataFrame) -> None:
    """Generates Figure 4.1: Grouped Bar Chart of Spearman, F1, and ROC-AUC."""
    target_models = [
        "Lexical TF-IDF (Unigram+Bigram)",
        "Lexical Okapi BM25",
        "Semantic SBERT (all-MiniLM-L6-v2)",
        "Domain-Adapted Transformer (Dual-Window SBERT)",
        "Proposed Angle A: Hybrid Neural ATS (Full Pipeline)",
    ]
    short_labels = {
        target_models[0]: "Lexical TF-IDF",
        target_models[1]: "Lexical BM25",
        target_models[2]: "Zero-Shot SBERT",
        target_models[3]: "Domain-Adapted SBERT",
        target_models[4]: "Proposed Angle A Hybrid",
    }

    sub_df = metrics_df[metrics_df["model"].isin(target_models)].copy()
    sub_df["order"] = sub_df["model"].apply(target_models.index)
    sub_df = sub_df.sort_values("order")
    labels = sub_df["model"].map(short_labels).tolist()

    x = np.arange(len(sub_df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    r1 = ax.bar(x - width, sub_df["spearman_rho"], width, label="Spearman Rank Corr (ρ)", color="#4C72B0")
    r2 = ax.bar(x, sub_df["f1_score"], width, label="Binary F1-Score (Good Fit)", color="#55A868")
    r3 = ax.bar(x + width, sub_df["roc_auc"], width, label="ROC-AUC Score", color="#C44E52")

    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_title(
        "Figure 4.1: Benchmark Comparison of Lexical, Semantic, and Hybrid ATS Models",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold", rotation=12)
    ax.set_ylim(0, 0.82)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=10, loc="upper left")

    for group in (r1, r2, r3):
        for rect in group:
            h = rect.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_model_comparison_bar.png", dpi=300)
    plt.close()


def plot_fig2_roc_curves(test_df: pd.DataFrame) -> None:
    """Generates Figure 4.2: Multi-Model ROC Curves."""
    y_true = test_df["is_good_fit"].values
    curves = [
        ("angle_a_hybrid_score", "Proposed Angle A Hybrid ATS", "#D62728", "-", 2.6),
        ("adapted_sbert_score", "Domain-Adapted SBERT (Dual-Window)", "#1F77B4", "-.", 2.0),
        ("bm25_score", "Lexical Okapi BM25 Baseline", "#2CA02C", "--", 1.8),
        ("tfidf_score", "Lexical TF-IDF Baseline", "#FF7F0E", ":", 1.8),
        ("sbert_minilm_score", "Zero-Shot SBERT Cosine (Unadapted)", "#9467BD", ":", 1.6),
    ]

    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=300)
    for col, label, color, ls, lw in curves:
        if col in test_df.columns:
            fpr, tpr, _ = roc_curve(y_true, test_df[col].values)
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC = {auc(fpr, tpr):.4f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Figure 4.2: ROC Curves for Identifying 'Good Fit' Candidates (n = 1,759 Test Pairs)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_roc_curves.png", dpi=300)
    plt.close()


def plot_fig3_class_separation_boxplots(test_df: pd.DataFrame) -> None:
    """Generates Figure 4.3: Score Distributions Across Human Fit Classes."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), dpi=300, sharey=False)
    order = ["No Fit", "Potential Fit", "Good Fit"]
    palette = ["#E15759", "#F28E2B", "#59A14F"]
    panels = [
        ("tfidf_score", "A. Lexical TF-IDF Baseline", axes[0]),
        ("sbert_minilm_score", "B. Zero-Shot SBERT Cosine", axes[1]),
        ("angle_a_hybrid_score", "C. Proposed Angle A Hybrid ATS", axes[2]),
    ]

    for col, title, ax in panels:
        sns.boxplot(
            data=test_df,
            x="label",
            y=col,
            hue="label",
            order=order,
            palette=palette,
            legend=False,
            ax=ax,
            width=0.5,
            fliersize=2,
            boxprops=dict(alpha=0.88),
        )
        means = [test_df[test_df["label"] == lbl][col].mean() for lbl in order]
        ax.plot([0, 1, 2], means, "D--", color="black", markersize=6, label="Class Mean")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Human Recruiter Ground-Truth Label", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Predicted Match Score", fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8.5)

    plt.suptitle(
        "Figure 4.3: Score Distribution Across Ground-Truth Fit Levels (Test Set, n = 1,759)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_score_distributions_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fig4_ir_ranking_metrics(ir_df: pd.DataFrame) -> None:
    """Generates Figure 4.4: Per-Job Ranking Performance."""
    target_models = [
        "Lexical TF-IDF",
        "Lexical Okapi BM25",
        "Zero-Shot SBERT (MiniLM)",
        "Domain-Adapted SBERT",
        "Proposed Angle A Hybrid",
    ]
    sub_ir = ir_df[ir_df["model"].isin(target_models)].copy()
    sub_ir["order"] = sub_ir["model"].apply(target_models.index)
    sub_ir = sub_ir.sort_values("order")

    x = np.arange(len(sub_ir))
    width = 0.20
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=300)
    b1 = ax.bar(x - 1.5 * width, sub_ir["MRR"], width, label="MRR (First Good Fit)", color="#4E79A7")
    b2 = ax.bar(x - 0.5 * width, sub_ir["Precision@5 (Good Fit)"], width, label="Precision@5 (Good Fit)", color="#F28E2B")
    b3 = ax.bar(x + 0.5 * width, sub_ir["nDCG@5"], width, label="nDCG@5 (Graded)", color="#E15759")
    b4 = ax.bar(x + 1.5 * width, sub_ir["nDCG@10"], width, label="nDCG@10 (Graded)", color="#76B7B2")

    ax.set_ylabel("Information Retrieval Score", fontsize=11, fontweight="bold")
    ax.set_title(
        "Figure 4.4: Top-K Recruiter Ranking Performance Across Multi-Applicant Job Postings",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(sub_ir["model"], fontsize=9.5, fontweight="bold", rotation=10)
    ax.set_ylim(0, 0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(ncol=2, fontsize=9.5, loc="upper left", frameon=True)

    for group in (b1, b2, b3, b4):
        for rect in group:
            h = rect.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_ranking_metrics_at_k.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = RESULTS_DIR / "test_predictions.csv"
    metrics_path = RESULTS_DIR / "benchmark_metrics.csv"
    if not pred_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Run stages 03-05 before 06_evaluator.py.")

    test_df = pd.read_csv(pred_path)
    metrics_df = pd.read_csv(metrics_path)

    ir_df = compute_ir_ranking_metrics_per_job(test_df)
    plot_fig1_overall_metrics(metrics_df)
    plot_fig2_roc_curves(test_df)
    plot_fig3_class_separation_boxplots(test_df)
    plot_fig4_ir_ranking_metrics(ir_df)
    logger.info("All evaluations and thesis figures completed successfully.")
