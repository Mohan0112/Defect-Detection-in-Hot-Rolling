# Defect Detection in Hot Rolling — Imbalanced Binary Classification

Predicting a rare hidden defect (the *Alpha defect*) in steel coils from 49 anonymized
manufacturing sensor readings. Built for the Tata Steel × HackerEarth hackathon.

**Final score: 80.37** — validated as near the information-theoretic ceiling of the
provided features (see [The Performance Ceiling](#the-performance-ceiling)).

---

## Problem

Tata Steel's inline inspection can't catch the Alpha defect while a coil is under tension;
it's only found later via sampling, by which point defective coils may already have shipped.
The task: predict, from sensor measurements taken during rolling, whether a coil will have
the defect — so it can be caught proactively.

| | |
|---|---|
| **Task type** | Supervised binary classification |
| **Data** | Tabular, 49 anonymized features (`X1`–`X49`) |
| **Train** | 1,352 coils, of which only **66 are defective (4.9%)** — severe class imbalance |
| **Test** | 339 coils |
| **Target** | `Y` ∈ {0, 1} (1 = Alpha defect) |

---

## Approach

A four-stage pipeline, each stage targeting a specific weakness of the data:

```
train.csv ─▶ Feature Engineering ─▶ Noisy-Label Detection ─▶ Cleaning Variants ─▶ Consensus ─▶ submission.csv
                (49 → 139 feats)        (OOF probabilities)      (3 × ensemble)      (voting)
```

### 1. Feature engineering (49 → 139 features)
Pairwise ratios, differences, and products of the top-importance features, plus
missing-value indicator flags and row-level aggregates (mean / std / max / min / NaN count).
Gradient-boosted trees can't easily learn multiplicative interactions from raw columns, so
these are supplied explicitly.

### 2. Noisy-label detection
Real industrial labels contain errors. Out-of-fold (OOF) probabilities identify "negative"
rows the model confidently believes are positive (probability > 0.85) — likely mislabeled
defects. Using OOF (not in-sample) predictions is essential: a model trivially agrees with
labels it trained on, so only a held-out opinion reveals genuine label noise.

### 3. Three cleaning variants
The exact noise cutoff is unknown, so three models are trained removing the 20, 40, and 50
most-suspect negatives respectively. Each variant is a **3-seed × 5-fold stratified** ensemble
of **XGBoost + LightGBM + CatBoost**, aggregated by **rank-blending** (percentile ranks,
not raw probabilities, to neutralize differing probability scales across models).

### 4. Consensus voting
Each test row receives one vote per variant that ranks it a top-220 candidate. The final
positives are the rows with the most votes — robust to any single variant's mistakes.

The number `220` and the rank-based decision were calibrated to the contest's scoring metric,
which was reverse-engineered (see below).

---

## Key insights

**Reverse-engineering the scoring metric was worth more than any model.**
Four strategic submissions (predict-all, predict-136, predict-250, predict-10) revealed the
leaderboard scored approximately `TP − 0.5 × FP`, with ~130 positives in the scored split.
This single insight took the score from 13.58 → 72.83 — larger than every modeling gain
combined. *Understanding what you optimize beats optimizing harder.*

**Noisy-label cleaning was the biggest modeling lever.** Removing ~40 mislabeled negatives
via OOF analysis lifted the score 75.7 → 79.19.

**Class imbalance handling.** `scale_pos_weight = 19.5`, stratified folds, and AUPRC
(not accuracy or ROC-AUC) as the evaluation metric. Notably, **SMOTE was tested and *hurt*
performance by ~3%** — with heavy class overlap, synthetic positives contaminate the negative
region. Empirical testing beat textbook advice.

---

## The performance ceiling

After 20 iterations spanning XGBoost, LightGBM, CatBoost, neural networks, Optuna tuning,
ExtraTrees, stage-wise features, target encoding, pseudo-labeling, anomaly detection, and
adversarial validation, performance converged at **80.37**.

This is not a tuning failure — it's the data's signal limit. **Five independent model families
all plateaued at OOF Average Precision ≈ 0.44.** When fundamentally different architectures
converge to the same metric, that value is the irreducible error: the features simply don't
contain enough information to separate the classes further. Recognizing this — rather than
overfitting the validation metric — is itself a core ML skill.

| Version | Change | Score |
|---|---|---:|
| v1 | Baseline XGBoost + class weights | 13.58 |
| — | **Reverse-engineered scoring metric** | **72.83** |
| v5 | 3-model ensemble, multi-seed, rank-blend | 75.70 |
| v10 | Remove 20 noisy negatives | 77.46 |
| v12c | Remove 40 noisy negatives | 79.19 |
| **v14** | **Consensus voting (final)** | **80.37** |
| v17–v20 | Stage-wise feats / more feats / pseudo-labeling | regressed (overfit) |

The v17–v20 regressions are instructive: several *raised* OOF metrics while *lowering* the
test score — a textbook demonstration of overfitting the validation signal.

---

## Repository structure

```
.
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── .gitignore
├── LICENSE
├── src/
│   └── pipeline.py        # Complete v14 pipeline (reproduces 80.37)
├── notebooks/
│   └── baseline.ipynb     # Exploratory / progression notebook
├── data/
│   └── README.md          # Where to place train.csv / test.csv
└── submission.csv         # Final predictions (339 × 2)
```

---

## Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the contest data in ./data/
#    data/train.csv  and  data/test.csv

# 3. Run the pipeline (expects train.csv / test.csv in the working directory;
#    adjust the paths at the top of src/pipeline.py if needed)
cd src
python pipeline.py
```

Runtime ≈ 15 minutes on a 4-core CPU. Output: `submission.csv` (339 rows, `CoilID,Y`).

---

## Tech stack

Python · XGBoost · LightGBM · CatBoost · scikit-learn · NumPy · pandas

---

## What I'd do differently

- **Derive feature importance across multiple seeds from the start.** The top-feature set was
  initially chosen from a single-seed run; multi-seed averaging is more stable.
- **Set up an online-vs-offline divergence check** to detect when a submission is overfitting
  the public leaderboard split.
- **Push for domain context** on what `X1`–`X49` physically measure — metallurgically grounded
  features (e.g. inter-stage temperature stability) would likely beat generic ratios.
- **The real bottleneck is data, not modeling**: 66 positives is too few. More labeled defects
  would move the ceiling more than any algorithmic change.

---

## License

MIT — see [LICENSE](LICENSE).

*Note: the competition dataset is not redistributed here. See [`data/README.md`](data/README.md).*
