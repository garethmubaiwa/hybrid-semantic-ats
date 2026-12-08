# Hybrid Semantic Resume–Job Matcher (Neural ATS) - Thesis Project

> **A CPU-friendly, two-tier hybrid semantic Applicant Tracking System (ATS) that ranks resumes against job descriptions by combining domain-adapted Transformer embeddings, lexical matching, and Cross-Encoder re-ranking.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Framework: PyTorch & Sentence-Transformers](https://img.shields.io/badge/NLP-Sentence--Transformers-orange.svg)](https://www.sbert.net/)
[![UI: Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Testing: pytest](https://img.shields.io/badge/Tests-pytest-green.svg)](https://docs.pytest.org/)

Modern **Applicant Tracking Systems (ATS)** face a fundamental trade-off between lexical precision and semantic understanding. Traditional keyword-based screening engines powered by **TF-IDF** and **Okapi BM25** overlook qualified candidates whose resumes use synonymous phrasing rather than exact job-description terminology, while zero-shot **Transformer** Bi-Encoders (**Sentence-BERT / `all-MiniLM-L6-v2`**, **`JobBERT-v3`**) suffer from sequence truncation, boilerplate dilution, and uncalibrated cosine similarity scores across heterogeneous job postings.

This repository implements an end-to-end, CPU-efficient **hybrid semantic resume-matching and candidate-ranking pipeline** in Python that solves both failure modes through a two-tier architecture:

* **Tier 1 (Domain-Adapted Bi-Encoder):** Trains an L2-regularized feature interaction head over dual-window SBERT embeddings (full cleaned text + EEO-filtered compact profiles).
* **Tier 2 (Hybrid Stacked Re-Ranker):** Combines domain-adapted semantic, lexical, and pairwise **Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)** signals via 5-fold stratified cross-validation and **Reciprocal Rank Fusion (RRF)**.

Evaluated across **8,000 labeled resume–job pairs** and a **50,000-pair cross-corpus search pool** (LinkedIn job postings × Kaggle resumes), the system delivers reproducible benchmarking, automated `pytest` validation, Docker/CI workflows, and an explainable **Streamlit** interface for human-in-the-loop recruitment triage.

---

## Quick Start

### Prerequisites

- **Python** 3.10 or higher
- **Hardware:** standard CPU, no GPU required. Embeddings and Cross-Encoder scores are cached automatically in `data/embeddings_cache/`.

### Installation

```bash
git clone https://github.com/garethmubaiwa/ats-semantic-matcher.git
cd ats-semantic-matcher
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
# Full pipeline, then launches the web app automatically
python main.py

# Pipeline only, without launching the web app
python main.py --pipeline-only

# Launch just the web app
streamlit run app.py
```

> **Note:** The first run takes ~15–20 minutes on CPU (embedding computation and Cross-Encoder inference over 8,000 pairs). After that, results are served from the disk cache.

### Run the tests

```bash
pytest -v
```

## Known Issues & Limitations

- **Cross-Encoder does not help without labels:** In the unsupervised cross-corpus test (`06b_unpaired_evaluator.py`), the Cross-Encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` does not improve the results of the first stage (Hybrid RRF, which combines BM25 and SBERT). The likely reason is that it was trained on short web search queries, while resumes and job ads are long documents from a different domain.
- **Evaluation favors SBERT:** In `06b_unpaired_evaluator.py`, the "correct" job domains are estimated from SBERT category centroids (average embeddings per category). This gives plain SBERT an advantage on `Cluster_P@5` and `Cluster_MRR`, so these scores should be read with care.
- **English plain text only:** The text cleaning and profile extraction work only for English text without special layout. PDF and DOCX files with multiple columns, and other languages, are not supported yet.
- **Limited accuracy of the labels:** Recruiter labels are subjective, so even a good model cannot match them perfectly. The global binary F1 score (0.4192) and ROC-AUC (0.6815) show this. The system should be used to **shortlist and sort candidates, not to reject them automatically**.
- **Slow first run:** see the note under [Run](#run).

## Future Roadmap

- [ ] **Better re-ranking model (Cross-Encoder):** The second stage currently uses a general-purpose model (`ms-marco-MiniLM-L-6-v2`), which was trained on web search data. Training it further on real resume–job pairs should make the final ranking more accurate.
- [ ] **Better first-stage model (Bi-Encoder):** The first stage currently uses a fixed (frozen) model with a simple linear layer on top. Fine-tuning it with Multiple Negatives Ranking Loss (a method that teaches the model to pull matching resume–job pairs closer together and push non-matching ones apart) should improve candidate retrieval.
- [ ] **Reading PDF and DOCX files directly:** Right now the system needs text as input. Adding parsers (`pymupdf`, `python-docx`) would let users upload real resumes, and the text could be split into sections such as Experience, Skills and Education.
- [ ] **Fairness testing:** Check whether the scores change when sensitive details (name, gender, university) are hidden or swapped. If the scores stay the same, the system is less biased. This also supports the requirements the EU AI Act sets for high-risk systems such as recruitment tools.
- [ ] **Support for other languages:** Test multilingual models such as `paraphrase-multilingual-MiniLM-L12-v2` so the system also works with non-English resumes and job ads.

## Contributing

Contributions, bug reports, and feature ideas are welcome.

### Reporting a bug

Check existing issues first, then include:

- **Stage / file affected:** e.g. `src/02_preprocessor.py`, `src/05_hybrid_reranker.py`, or `app.py`
- **Steps to reproduce:** the exact command, e.g. `python main.py --rebuild --pipeline-only`
- **Expected vs. actual behavior**
- **Logs and environment:** relevant lines from `logs/ats_pipeline.log`, Python version, and OS

### Proposing improvements or new models

1. Open an issue first to confirm the change fits the project's CPU-accessible design.
2. Keep changes modular. Don't mix preprocessing, model training, and evaluation logic in one script.

### Pull request checklist

1. Fork the repo and create a branch (`fix/issue-description` or `feat/feature-name`).
2. Follow the project conventions:
   - Fit vectorizers, scalers, and normalizers **only** on `split == "train"` to prevent data leakage.
   - Use `from logger import get_logger` instead of `print()`.
   - Keep technical tokens (`C++`, `C#`, `.NET`, `Node.js`) and negations (`no`, `not`) intact during lexical cleaning.
3. Add or update tests in `tests/test_pipeline.py` and make sure `pytest -v` passes locally.
