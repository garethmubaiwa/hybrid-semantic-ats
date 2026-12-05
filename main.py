"""
File: main.py
Purpose:
    Master CLI Orchestrator for the ATS pipeline. Automatically checks for cached data, embeddings, and evaluation results, executes any missing stages in order (01 -> 06b), and launches the Streamlit web interface.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.append(str(SRC_DIR))

from logger import get_logger

logger = get_logger("main_orchestrator")

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
EMBEDDINGS_CACHE_DIR = PROJECT_ROOT / "data" / "embeddings_cache"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Define the ordered pipeline stages and the exact output files that prove completion
PIPELINE_STAGES = [
    {
        "id": "01",
        "name": "Data Ingestion & Caching",
        "script": SRC_DIR / "01_data_loader.py",
        "expected_outputs": [
            RAW_DATA_DIR / "paired_evaluation_data.csv",
            RAW_DATA_DIR / "kaggle_resumes_sample.csv",
            RAW_DATA_DIR / "linkedin_jobs_sample.csv",
        ],
    },
    {
        "id": "02",
        "name": "Asymmetric Preprocessing & Profile Sampling",
        "script": SRC_DIR / "02_preprocessor.py",
        "expected_outputs": [
            PROCESSED_DATA_DIR / "paired_processed.csv",
            PROCESSED_DATA_DIR / "kaggle_resumes_processed.csv",
            PROCESSED_DATA_DIR / "linkedin_jobs_processed.csv",
        ],
    },
    {
        "id": "03",
        "name": "Lexical ATS Baselines (TF-IDF & Okapi BM25)",
        "script": SRC_DIR / "03_lexical_ats.py",
        "expected_outputs": [
            RESULTS_DIR / "test_predictions.csv",
            RESULTS_DIR / "benchmark_metrics.csv",
        ],
    },
    {
        "id": "04",
        "name": "Stage-1 Bi-Encoder Semantic Retrieval (SBERT & JobBERT-v3)",
        "script": SRC_DIR / "04_semantic_biencoder.py",
        "expected_outputs": [
            EMBEDDINGS_CACHE_DIR / "minilm_clean_scores.npy",
            EMBEDDINGS_CACHE_DIR / "jobbert_compact_scores.npy",
        ],
    },
    {
        "id": "05",
        "name": "Stage-2 Proposed Angle A Hybrid & Cross-Encoder Re-Ranking",
        "script": SRC_DIR / "05_hybrid_reranker.py",
        "expected_outputs": [
            EMBEDDINGS_CACHE_DIR / "full_corpus_dual_window_vecs.npz",
            EMBEDDINGS_CACHE_DIR / "cross_encoder_test_scores.npy",
        ],
    },
    {
        "id": "06",
        "name": "Per-Job IR Ranking Evaluation & Publication Figures (4.1 - 4.4)",
        "script": SRC_DIR / "06_evaluator.py",
        "expected_outputs": [
            RESULTS_DIR / "ir_ranking_metrics.csv",
            FIGURES_DIR / "fig1_model_comparison_bar.png",
            FIGURES_DIR / "fig2_roc_curves.png",
            FIGURES_DIR / "fig3_score_distributions_boxplot.png",
            FIGURES_DIR / "fig4_ranking_metrics_at_k.png",
        ],
    },
    {
        "id": "06b",
        "name": "Unsupervised Production Benchmark (100 LinkedIn x 500 Kaggle)",
        "script": SRC_DIR / "06b_unpaired_evaluator.py",
        "expected_outputs": [
            EMBEDDINGS_CACHE_DIR / "unpaired_linkedin_kaggle_vecs.npz",
            EMBEDDINGS_CACHE_DIR / "unpaired_angle_a_unsup_matrix.npy",
            RESULTS_DIR / "unpaired_linkedin_kaggle_metrics.csv",
            FIGURES_DIR / "fig5_unpaired_linkedin_kaggle_eval.png",
        ],
    },
]


def clear_cached_artifacts() -> None:
    """Clears processed data, cached embeddings, and results when --rebuild is passed."""
    logger.warning("Rebuild flag detected (--rebuild). Clearing processed, cache, and results directories...")
    for folder in [PROCESSED_DATA_DIR, EMBEDDINGS_CACHE_DIR, RESULTS_DIR]:
        if folder.exists():
            shutil.rmtree(folder)
            logger.info("Cleared directory: %s", folder)


def stage_outputs_exist(expected_paths: list[Path]) -> bool:
    """Returns True if all expected output artifacts for a stage already exist on disk."""
    return all(p.exists() for p in expected_paths)


def run_pipeline(rebuild: bool = False) -> None:
    """Verifies or executes all pipeline stages from 01 through 06b."""
    if rebuild:
        clear_cached_artifacts()

    total_start = time.perf_counter()
    logger.info("Starting ATS Pipeline Verification across %d stages...", len(PIPELINE_STAGES))

    for stage in PIPELINE_STAGES:
        stage_id = stage["id"]
        stage_name = stage["name"]
        script_path = stage["script"]
        outputs = stage["expected_outputs"]

        if not rebuild and stage_outputs_exist(outputs):
            logger.info(
                "[Stage %s] SKIPPED (Cached artifacts verified) -> %s",
                stage_id,
                stage_name,
            )
            continue

        logger.info("[Stage %s] RUNNING -> %s (%s)...", stage_id, stage_name, script_path.name)
        stage_start = time.perf_counter()

        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            check=False,
        )

        if result.returncode != 0:
            logger.error(
                "[Stage %s] FAILED with exit code %d in %s. Aborting pipeline.",
                stage_id,
                result.returncode,
                script_path.name,
            )
            sys.exit(result.returncode)

        stage_elapsed = time.perf_counter() - stage_start
        logger.info("[Stage %s] COMPLETED in %.2f seconds.", stage_id, stage_elapsed)

    total_elapsed = time.perf_counter() - total_start
    logger.info("All pipeline stages verified and ready in %.2f seconds.", total_elapsed)


def launch_streamlit_app() -> None:
    """Launches the interactive Streamlit ATS application."""
    app_path = PROJECT_ROOT / "app.py"
    logger.info("Launching Streamlit Web UI from: %s", app_path)
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(app_path)],
            cwd=str(PROJECT_ROOT),
            check=True,
        )
    except KeyboardInterrupt:
        logger.info("Streamlit server stopped by user (KeyboardInterrupt).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Master Orchestrator for the AI-Based Semantic Resume Matching System."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear cached artifacts and re-run all pipeline stages (01 -> 06b) from scratch.",
    )
    parser.add_argument(
        "--pipeline-only",
        action="store_true",
        help="Verify/run all data and model stages without launching the Streamlit browser UI.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(rebuild=args.rebuild)

    if not args.pipeline_only:
        launch_streamlit_app()