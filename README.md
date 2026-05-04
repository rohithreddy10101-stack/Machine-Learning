# Predicting Movie Profitability from Pre-Release Metadata

> A supervised binary classification project using the TMDB All Movies dataset.
> Submission 2 — Machine Learning assignment.

This repository contains the proposal, code, and outputs for predicting whether a movie will be a financial **hit** (revenue ≥ 2× budget) using only pre-release metadata such as budget, runtime, genre, language, production scale, and release timing.

---

## Project at a glance

| Field | Value |
|---|---|
| **Task** | Binary Classification (Supervised Learning) |
| **Target** | `hit = 1 if revenue ≥ 2 × budget, else 0` |
| **Dataset** | [TMDB All Movies on Kaggle](https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates) |
| **Raw size** | 1,188,481 rows × 28 columns |
| **Modeling subset** | 13,750 rows × 21 engineered features |
| **Class balance** | 56% flop / 44% hit |
| **Best F1-Score** | XGBoost (F1 = 0.641, Acc = 0.700) |
| **Best ROC-AUC** | Random Forest (AUC = 0.761) |
| **Research questions** | 7 |

---

## Repository structure

```
.
├── Proposal.docx            # Word version of the proposal
├── Proposal.pdf             # PDF version of the proposal
├── README.md                # This file
├── requirements.txt         # Python dependencies
├── notebooks/
│   ├── RQ1.ipynb            # Cross-validation vs single hold-out stability
│   ├── RQ2.ipynb            # Permutation importance vs gain-based importance
│   ├── RQ3.ipynb            # Performance by release month (seasonal effects)
│   ├── RQ4.ipynb            # English vs non-English film predictability
│   ├── RQ5.ipynb            # Cast size and production company interaction effects
│   ├── RQ6.ipynb            # Class imbalance handling strategies
│   └── RQ7.ipynb            # Runtime tier analysis (short / standard / long)
├── figures/
│   ├── fig_rq1_cv_stability.pdf              # + .png preview
│   ├── fig_rq2_permutation_importance.pdf
│   ├── fig_rq3_seasonal_effects.pdf
│   ├── fig_rq4_language_analysis.pdf
│   ├── fig_rq5_cast_production_interaction.pdf
│   ├── fig_rq6_imbalance_strategies.pdf
│   └── fig_rq7_runtime_tiers.pdf
└── tables/
    ├── table_rq1_cv_stability.csv
    ├── table_rq2_permutation_importance.csv
    ├── table_rq3_seasonal_effects.csv
    ├── table_rq4_language_analysis.csv
    ├── table_rq5_cast_production_interaction.csv
    ├── table_rq6_imbalance_strategies.csv
    └── table_rq7_runtime_tiers.csv
```

---

## Dataset

**Source:** https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates

The notebooks **auto-detect** whether they are running on Kaggle or locally:

- **On Kaggle:** the dataset is mounted at `/kaggle/input/tmdb-movies-daily-updates/TMDB_all_movies.csv` — no manual download needed. Just attach the dataset to your Kaggle notebook session.
- **Locally:** download `TMDB_all_movies.csv` from the Kaggle link above and place it in the same directory as the notebooks.

---

## How to run

### Option A: Kaggle (recommended)

1. Go to https://www.kaggle.com and create a new notebook.
2. Attach the dataset: `Add Data` → search for "TMDB Movies Dataset Daily Updates" → add to notebook.
3. Upload one of the `RQ*.ipynb` files.
4. Click **Run All**. Outputs (figures and tables) are saved to `/kaggle/working/`.
