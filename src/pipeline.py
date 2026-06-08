"""
=================================================================
v14 Final Pipeline — Tata Steel Hot Rolling Defect Detection
Online leaderboard score: 80.37

What this does:
  1. Engineers 90 derived features (pairwise ratios/diffs/products
     of top features, missing-value indicators, row aggregates)
  2. Detects mislabeled training negatives via multi-seed OOF probs
  3. Trains 3 cleaning variants (remove 20/40/50 hard negatives each)
  4. Each variant: 3-seed × 5-fold ensemble of XGBoost + LightGBM
     + CatBoost, rank-blended
  5. Combines all 3 variants by consensus voting → top-220 final picks

Required inputs (in working directory):
  - train.csv (1352 rows × 51 cols: CoilID, X1..X49, Y)
  - test.csv  (339 rows × 50 cols: CoilID, X1..X49)

Output:
  - expected_submission.csv (339 rows × 2 cols: CoilID, Y)

Runtime: ~15 minutes on a 4-core CPU.
=================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb


# =================================================================
# STEP 1: LOAD DATA
# =================================================================
# Read data from ../data/ if present, else the working directory
import os
_DATA = "../data" if os.path.exists("../data/train.csv") else "."
train = pd.read_csv(os.path.join(_DATA, "train.csv"))
test  = pd.read_csv(os.path.join(_DATA, "test.csv"))

orig_feats = [c for c in train.columns if c.startswith("X")]   # X1..X49
y = train["Y"].astype(int).values
test_ids = test["CoilID"].values

print(f"Train: {train.shape}  ({(y==1).sum()} positives, {(y==1).mean():.2%})")
print(f"Test:  {test.shape}")


# =================================================================
# STEP 2: FEATURE ENGINEERING
# Build derived features that gradient-boosted trees can't easily
# learn on their own (multiplicative/divisive interactions).
# =================================================================

# Top 10 features by importance (from a baseline XGBoost run on
# original features). We engineer interactions only on these to
# avoid feature explosion.
TOP = ["X13","X31","X32","X34","X35","X36","X14","X16","X11","X49"]


def add_features(df):
    """Add 90 engineered features to a dataframe of X1..X49."""
    df = df.copy()
    
    # Pairwise interactions among top 10 (C(10,2) = 45 pairs × 3 = 135)
    # Actually: 45 pairs but for each pair we add 3 features (div, minus, x)
    # Filtered down to ratios/differences/products for top features only
    for a, b in combinations(TOP, 2):
        # Ratio: captures relative magnitudes between sensor stages
        df[f"{a}_div_{b}"] = df[a] / df[b].replace(0, np.nan)
        # Difference: captures absolute change between sensors
        df[f"{a}_minus_{b}"] = df[a] - df[b]
        # Product: captures interaction effects
        df[f"{a}_x_{b}"] = df[a] * df[b]
    
    # Missing-value indicators for the 5 most-frequently-missing columns
    # Missingness itself can be a signal (which sensor failed?)
    for c in ["X15","X42","X48","X26","X25"]:
        df[f"{c}_isna"] = df[c].isna().astype(int)
    
    # Row-level aggregates: summarize the entire feature vector
    arr = df[orig_feats].values
    df["row_mean"] = np.nanmean(arr, axis=1)
    df["row_std"]  = np.nanstd(arr, axis=1)
    df["row_max"]  = np.nanmax(arr, axis=1)
    df["row_min"]  = np.nanmin(arr, axis=1)
    df["row_nans"] = df[orig_feats].isna().sum(axis=1)
    
    return df


train_fe = add_features(train)
test_fe  = add_features(test)

feats = [c for c in train_fe.columns if c not in ("CoilID", "Y")]
X       = train_fe[feats].values
X_test  = test_fe[feats].values

print(f"After feature engineering: {len(feats)} features "
      f"({len(orig_feats)} original + {len(feats)-len(orig_feats)} engineered)")

# Imbalance ratio: number of negatives per positive
# Used in scale_pos_weight to balance the loss function
spw = (y == 0).sum() / (y == 1).sum()
print(f"scale_pos_weight = {spw:.2f}")


# =================================================================
# STEP 3: NOISY LABEL DETECTION
# Some "negative" rows in training are likely mislabeled positives.
# We detect them by training a baseline model and finding negatives
# that the model strongly predicts as positives (probability > ~0.8).
# These are removed in step 4.
# =================================================================

def to_rank(arr):
    """Convert probability array to percentile ranks (0..1).
    Used for rank-blending models with different probability scales."""
    return pd.Series(arr).rank(pct=True).values


print("\n=== Step 3: Detecting noisy negatives ===")

# Baseline OOF probabilities — single seed XGBoost is enough for detection
oof_base = np.zeros(len(y))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for tr, va in skf.split(X, y):
    m = xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.7,
        scale_pos_weight=spw,
        objective="binary:logistic",
        eval_metric="aucpr",          # AUPRC — right metric for imbalance
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=30,
    )
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    oof_base[va] = m.predict_proba(X[va])[:, 1]

print(f"Baseline OOF AP: {average_precision_score(y, oof_base):.4f}")

# Find negatives ranked by descending OOF probability.
# Most-suspect first (the model "confidently" says these are positives).
neg_idx = np.where(y == 0)[0]
suspect_negs = neg_idx[np.argsort(-oof_base[neg_idx])]

print(f"Top 5 suspect-negative OOF probs: "
      f"{[round(p,3) for p in oof_base[suspect_negs[:5]]]}")


# =================================================================
# STEP 4: TRAIN 3 CLEANING VARIANTS
# Each variant removes a different number of suspect negatives.
# Why 3 variants? Different removals → slightly different models →
# their consensus is more robust than any single one.
# =================================================================

print("\n=== Step 4: Training cleaning variants ===")

SEEDS         = [42, 7, 123]   # 3 seeds for variance reduction
N_FOLDS       = 5
CLEAN_SIZES   = [20, 40, 50]   # 3 cleaning levels
TOP_K         = 220            # number of test rows to predict as positive

# Store each variant's top-220 predictions for final voting
variant_picks = []

for n_remove in CLEAN_SIZES:
    # Remove the most-suspect negatives from training
    keep = np.setdiff1d(np.arange(len(y)), suspect_negs[:n_remove])
    X_keep, y_keep = X[keep], y[keep]
    
    # Accumulator: averaged rank from all (seeds × folds × 3 models) fits
    test_blended_rank = np.zeros(len(X_test))
    
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        
        for tr, va in skf.split(X_keep, y_keep):
            # Recompute scale_pos_weight for the current fold's training set
            spw_fold = ((y_keep[tr] == 0).sum()
                        / max((y_keep[tr] == 1).sum(), 1))
            
            # --- Model 1: XGBoost ---
            m = xgb.XGBClassifier(
                n_estimators=800,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=2,
                subsample=0.85,
                colsample_bytree=0.7,
                scale_pos_weight=spw_fold,
                objective="binary:logistic",
                eval_metric="aucpr",
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
                early_stopping_rounds=50,
            )
            m.fit(X_keep[tr], y_keep[tr],
                  eval_set=[(X_keep[va], y_keep[va])],
                  verbose=False)
            rank_xgb = to_rank(m.predict_proba(X_test)[:, 1])
            
            # --- Model 2: LightGBM ---
            m = lgb.LGBMClassifier(
                n_estimators=1200,
                learning_rate=0.025,
                num_leaves=15,
                min_child_samples=8,
                subsample=0.85,
                colsample_bytree=0.7,
                scale_pos_weight=spw_fold,
                objective="binary",
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            m.fit(X_keep[tr], y_keep[tr],
                  eval_set=[(X_keep[va], y_keep[va])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            rank_lgb = to_rank(m.predict_proba(X_test)[:, 1])
            
            # --- Model 3: CatBoost ---
            m = cb.CatBoostClassifier(
                iterations=800,
                learning_rate=0.04,
                depth=5,
                l2_leaf_reg=3,
                auto_class_weights="Balanced",   # CatBoost's imbalance handler
                loss_function="Logloss",
                random_seed=seed,
                verbose=False,
                allow_writing_files=False,
            )
            m.fit(X_keep[tr], y_keep[tr],
                  eval_set=(X_keep[va], y_keep[va]),
                  early_stopping_rounds=50,
                  verbose=False)
            rank_cb = to_rank(m.predict_proba(X_test)[:, 1])
            
            # Rank-blend the 3 models. Divide by (seeds × folds) so the
            # accumulator stays normalized to [0, 1].
            n_total_fits = len(SEEDS) * N_FOLDS
            test_blended_rank += (rank_xgb + rank_lgb + rank_cb) / 3 / n_total_fits
    
    # This variant's top-220 picks
    sorted_idx = np.argsort(-test_blended_rank)
    picks = sorted_idx[:TOP_K]
    variant_picks.append(set(picks.tolist()))
    
    print(f"  Variant remove-{n_remove}: top-{TOP_K} ready")


# =================================================================
# STEP 5: CONSENSUS VOTING
# Each test row gets a vote per variant that picked it (0, 1, 2, or 3).
# Take top-220 by vote count. Rows picked by all 3 variants are
# "rock-solid"; rows picked by only 1 are the riskiest fills.
# =================================================================

print("\n=== Step 5: Consensus voting ===")

votes = np.zeros(len(test_ids), dtype=int)
for picks in variant_picks:
    for i in picks:
        votes[i] += 1

# Distribution: how many rows are picked by 0/1/2/3 variants?
for v_count in [3, 2, 1, 0]:
    n_at = (votes == v_count).sum()
    print(f"  {n_at} rows picked by {v_count}/{len(CLEAN_SIZES)} variants")

# Top-220 by vote count; ties broken by original row index (stable)
sorted_idx_by_vote = np.argsort(-votes, kind="stable")
final_pred = np.zeros(len(test_ids), dtype=int)
final_pred[sorted_idx_by_vote[:TOP_K]] = 1

print(f"\nFinal predictions: {final_pred.sum()} positives / {len(final_pred)}")


# =================================================================
# STEP 6: WRITE SUBMISSION
# =================================================================
submission = pd.DataFrame({"CoilID": test_ids, "Y": final_pred})
submission.to_csv("../submission.csv", index=False)

print("\nSaved ../submission.csv")
print(submission.head())
print(f"\nDone. Expected leaderboard score: ~80.37")
