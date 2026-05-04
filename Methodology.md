# Methodology: Step-by-step pipeline for each Research Question

This document describes the complete computational pipeline that takes the raw TMDB CSV and produces the final figure (PDF) and table (CSV) for each of the 7 Research Questions.

All seven notebooks share **Steps 1–4** (loading, filtering, target definition, feature engineering). They diverge at **Step 5** based on what each RQ asks.

---

## Shared steps (all notebooks)

### Step 1 — Load raw dataset
```python
df = pd.read_csv("TMDB_all_movies.csv", low_memory=False)
# Shape: (1,188,481, 28)
```

### Step 2 — Filter to modeling subset
```python
m = df[(df["budget"] > 1000) & (df["revenue"] > 1000)].copy()
# Shape: (13,750, 28)
```

### Step 3 — Define binary target
```python
m["hit"] = (m["revenue"] >= 2 * m["budget"]).astype(int)
# Class balance: 56% flop, 44% hit
```

### Step 4 — Engineer 21 features
- `log_budget = log(1 + budget)`
- `log_popularity = log(1 + popularity)`
- `runtime` (raw)
- `release_year`, `release_month` (from `release_date`)
- `num_genres`, `num_production_companies`, `num_cast` (counted)
- `is_english` (binary)
- 12 binary genre indicators (`genre_drama`, `genre_comedy`, …)

---

## RQ1 — Cross-Validation vs Single Hold-Out Stability

### Step 5 — Configure evaluation strategies
- Single hold-out: stratified 80/20 split, `random_state=42`.
- K-fold: Stratified 5-fold CV, `random_state=42`.

### Step 6 — Train 5 classifiers under both strategies
- Each model evaluated under both hold-out and 5-fold CV.
- Report mean ± std for CV metrics.

### Step 7 — Compute metrics
- For each model × strategy: Accuracy, F1, ROC-AUC.
- Save results table → `table_rq1_cv_stability.csv`.

### Step 8 — Visualise
- Side-by-side grouped bar chart comparing hold-out vs CV for each model.
- Error bars show CV standard deviation.
- Save → `fig_rq1_cv_stability.pdf` and `.png`.

---

## RQ2 — Permutation Importance vs Gain-Based Importance

### Step 5 — Train XGBoost (or GBM fallback)
- Same train/test split as RQ1 hold-out.

### Step 6 — Extract both importance types
- Gain-based: `model.feature_importances_`.
- Permutation-based: `sklearn.inspection.permutation_importance` on the test set, 30 repeats.

### Step 7 — Compare rankings
- Rank features by each method.
- Compute rank correlation (Spearman's ρ).
- Save → `table_rq2_permutation_importance.csv`.

### Step 8 — Visualise
- Two horizontal bar charts side by side (gain vs permutation), same feature order on y-axis.
- Highlight features where ranking diverges by more than 3 positions.
- Save → `fig_rq2_permutation_importance.pdf`.

---

## RQ3 — Seasonal Release Effects

### Step 5 — Group films by release month
- Assign each film to its calendar month (1–12).

### Step 6 — Train one global model
- Same XGBoost/GBM as RQ2.

### Step 7 — Evaluate per month on the test set
- Subset the test set by release month and compute per-month metrics.
- Also compute per-month hit rates across the full dataset.
- Save → `table_rq3_seasonal_effects.csv`.

### Step 8 — Visualise (two-panel figure)
- Panel (a): Hit rate per month as a bar chart with a 12-month cycle.
- Panel (b): F1-Score and ROC-AUC per month as line plots.
- Save → `fig_rq3_seasonal_effects.pdf`.

---

## RQ4 — English vs Non-English Film Predictability

### Step 5 — Split by language flag
- `is_english = 1` if `original_language == "en"`, else `0`.

### Step 6 — Train one global model
- Same setup as RQ2/RQ3.

### Step 7 — Evaluate per language group
- Compute per-group hit rates and model performance.
- Also report which features shift most in importance between groups.
- Save → `table_rq4_language_analysis.csv`.

### Step 8 — Visualise (two-panel figure)
- Panel (a): Hit rate and dataset size comparison bar chart.
- Panel (b): Performance metrics (Accuracy, F1, AUC) side-by-side grouped bars.
- Save → `fig_rq4_language_analysis.pdf`.

---

## RQ5 — Cast Size and Production Company Interaction Effects

### Step 5 — Bin `num_cast` and `num_production_companies`
- Cast bins: Small (≤5), Medium (6–15), Large (>15).
- Production bins: Solo (1), Small (2–3), Large (≥4).

### Step 6 — Train one global model
- Same setup as prior RQs.

### Step 7 — Compute per-cell metrics on the test set
- 3×3 interaction grid: hit rate and F1 per (cast_bin × prod_bin) cell.
- Save → `table_rq5_cast_production_interaction.csv`.

### Step 8 — Visualise (heatmap)
- Hit rate heatmap (3×3) with annotated cell values.
- F1 heatmap alongside for comparison.
- Save → `fig_rq5_cast_production_interaction.pdf`.

---

## RQ6 — Class Imbalance Handling Strategies

### Step 5 — Apply four imbalance strategies
- Baseline: no resampling.
- Oversampling: SMOTE on training data.
- Undersampling: random undersampling of majority class.
- Class weights: `scale_pos_weight` (XGBoost) or `class_weight="balanced"`.

### Step 6 — Train XGBoost/GBM under each strategy
- Same train/test split throughout; resampling only applied to training data.

### Step 7 — Compute metrics
- Compare Accuracy, Precision, Recall, F1, ROC-AUC across all four strategies.
- Save → `table_rq6_imbalance_strategies.csv`.

### Step 8 — Visualise
- Grouped bar chart with four strategy groups × five coloured metric bars.
- Save → `fig_rq6_imbalance_strategies.pdf`.

---

## RQ7 — Runtime Tier Analysis

### Step 5 — Assign runtime tiers
- Short (< 80 min), Standard (80–120 min), Long (121–160 min), Epic (> 160 min).

### Step 6 — Train one global model
- Same XGBoost/GBM as prior RQs.

### Step 7 — Evaluate per runtime tier on the test set
- Subset the test set by tier and compute per-tier metrics.
- Save → `table_rq7_runtime_tiers.csv`.

### Step 8 — Visualise (two-panel figure)
- Panel (a): Bar chart of hit rate per tier + line of dataset size (twin axis).
- Panel (b): Grouped bars of F1 and ROC-AUC per tier.
- Save → `fig_rq7_runtime_tiers.pdf`.

---

## Verification

Each notebook also writes a PNG version of its figure for quick preview. The CSV tables are formatted for direct inclusion in a LaTeX or Word report.

All seven notebooks are independent — running RQ4 does not require running RQ1 first. Each notebook is self-contained and reproducible with `random_state=42`.
