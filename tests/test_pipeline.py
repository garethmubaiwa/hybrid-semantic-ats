"""
File: tests/test_pipeline.py
Purpose: Simple, easy-to-explain pytest checks for text cleaning, scoring sanity checks, and final benchmark verification.
"""

import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Allow importing modules from the src/ folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

preprocessor = importlib.import_module("02_preprocessor")
lexical_ats = importlib.import_module("03_lexical_ats")
hybrid_reranker = importlib.import_module("05_hybrid_reranker")
evaluator = importlib.import_module("06_evaluator")


# 1. Text Cleaning and Preprocessing Tests

def test_transformer_cleaning():
    """Checks that HTML tags, links, and emails are removed."""
    raw = "<p>Senior Data Engineer</p> Visit https://visa.com or email hr@visa.com!"
    cleaned = preprocessor.clean_text_for_transformers(raw)

    assert "<p>" not in cleaned
    assert "https://" not in cleaned
    assert "hr@visa.com" not in cleaned
    assert "Senior Data Engineer" in cleaned


def test_technical_symbol_preservation():
    """Checks that C++, C#, .NET, and Node.js are not broken by cleaning."""
    raw = "Expert in C++, C#, .NET Core, and Node.js development."
    tokens = preprocessor.normalize_text_for_lexical(raw).split()

    assert "c++" in tokens
    assert "c#" in tokens
    assert ".net" in tokens
    assert "node.js" in tokens


def test_compact_profile_word_limit():
    """Checks word limit and EEO boilerplate removal."""
    raw = (
        "Senior Python Data Engineer building Spark and Airflow ETL pipelines. " * 10
        + "Equal opportunity employer without regard to race, religion, or veteran status."
    )
    compact = preprocessor.extract_compact_profile(raw, max_words=40)

    assert len(compact.split()) <= 40
    assert "veteran" not in compact.lower()


def test_empty_input_safety():
    """Checks that empty or missing text returns an empty string without crashing."""
    assert preprocessor.clean_text_for_transformers("") == ""
    assert preprocessor.clean_text_for_transformers(None) == ""
    assert preprocessor.normalize_text_for_lexical("") == ""
    assert preprocessor.extract_compact_profile("") == ""


# 2. Scoring Sanity Checks

def test_sanity_tfidf_exact_vs_no_match():
    """Identical text should score ~1.0; completely different text should score 0.0."""
    train = pd.DataFrame({
        "resume_lexical": ["python sql spark", "accounting tax audit"],
        "jd_lexical": ["python sql spark", "accounting tax audit"],
    })
    test = pd.DataFrame({
        "resume_lexical": ["python sql spark", "accounting tax audit"],
        "jd_lexical": ["python sql spark", "python sql spark"],
    })
    scores = lexical_ats.compute_tfidf_scores(train, test)

    assert round(float(scores[0]), 2) == 1.0
    assert round(float(scores[1]), 2) == 0.0


def test_sanity_bm25_ordering():
    """More matching skills should produce a higher BM25 score."""
    test = pd.DataFrame({
        "resume_lexical": [
            "python docker kubernetes aws",   # 4/4 match
            "python docker",                  # 2/4 match
            "sales marketing retail",         # 0/4 match
        ],
        "jd_lexical": ["python docker kubernetes aws"] * 3,
    })
    scores = lexical_ats.compute_bm25_scores(test)

    assert scores[0] > scores[1] > scores[2]


def test_sanity_rrf_score_range():
    """RRF scores should stay between 0 and 1, with top candidate ranked highest."""
    df = pd.DataFrame({
        "jd_clean": ["Job 1", "Job 1", "Job 1"],
        "bm25_score": [0.9, 0.5, 0.1],
        "multi_window_semantic": [0.8, 0.6, 0.2],
        "cross_encoder_score": [0.9, 0.4, 0.1],
    })
    rrf = hybrid_reranker.compute_rrf(df)

    assert rrf.min() >= 0.0
    assert rrf.max() <= 1.0
    assert rrf[0] > rrf[1] > rrf[2]


def test_sanity_ranking_metrics():
    """If the best candidate is ranked #1, MRR and nDCG@5 must equal 1.0."""
    df = pd.DataFrame({
        "jd_clean": ["Job A"] * 5,
        "label_score": [2, 1, 1, 0, 0],
        "is_good_fit": [1, 0, 0, 0, 0],
        "angle_a_hybrid_score": [0.9, 0.7, 0.6, 0.3, 0.1],
        "tfidf_score": [0.1, 0.3, 0.6, 0.7, 0.9],
    })
    ir = evaluator.compute_ir_ranking_metrics_per_job(df).set_index("model")

    assert ir.loc["Proposed Angle A Hybrid", "MRR"] == 1.0
    assert ir.loc["Proposed Angle A Hybrid", "nDCG@5"] == 1.0
    assert ir.loc["Proposed Angle A Hybrid", "MRR"] > ir.loc["Lexical TF-IDF", "MRR"]


# 3. Ad-hoc Edge Case Tests

def test_adhoc_boilerplate_does_not_hide_skills():
    """Legal HR boilerplate at the start should be skipped so real skills stay."""
    text = (
        "Equal opportunity employer without regard to race or veteran status.\n"
        "Senior Engineer skilled in PyTorch and Kubernetes."
    )
    compact = preprocessor.extract_compact_profile(text, max_words=15)

    assert "PyTorch" in compact
    assert "Kubernetes" in compact


def test_adhoc_keyword_stuffing_penalized():
    """Repeating 'python' 20 times should score lower than matching all 4 job skills."""
    df = pd.DataFrame({
        "resume_lexical": [
            "python spark airflow aws",
            " ".join(["python"] * 20),
            "sales marketing retail customer",  # 3rd doc ensures valid positive BM25 IDF
        ],
        "jd_lexical": ["python spark airflow aws"] * 3,
    })
    scores = lexical_ats.compute_bm25_scores(df)

    assert scores[0] > scores[1] > scores[2]


# 4. Benchmark Metrics Integrity Check
def test_benchmark_metrics_integrity():
    """Checks final results if generated, or verifies evaluation logic on dummy data."""
    metrics_path = PROJECT_ROOT / "data" / "results" / "benchmark_metrics.csv"

    if metrics_path.exists():
        df = pd.read_csv(metrics_path).set_index("model")
        tfidf_auc = df.loc["Lexical TF-IDF (Unigram+Bigram)", "roc_auc"]
        angle_a_auc = df.loc["Proposed Angle A: Hybrid Neural ATS (Full Pipeline)", "roc_auc"]

        assert angle_a_auc > tfidf_auc
        assert angle_a_auc >= 0.68
    else:
        dummy_df = pd.DataFrame({
            "label_score": [0, 0, 1, 1, 2, 2],
            "is_good_fit": [0, 0, 0, 0, 1, 1],
        })
        result = lexical_ats.evaluate_model(
            dummy_df, np.array([0.1, 0.2, 0.4, 0.5, 0.8, 0.9]), "Dummy Check"
        )
        assert result["roc_auc"] == 1.0