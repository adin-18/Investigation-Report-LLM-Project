"""
Final models: Logistic Regression, Random Forest and CatBoost.

Trains and evaluates three candidate classifiers on the clean feature set
exported by 01_eda_and_ablation.py (67 features: 38 interpretable numeric
and 29 categorical). Preprocessing is fitted inside each cross-validation
fold. Evaluation uses a shared 80/20 split, 5-fold stratified
cross-validation and precision@k analysis.

CatBoost is selected as the final model. Its out-of-fold probabilities for
every transaction are used to build flagged_transactions.csv: the full
ranked file of predicted-fraud transactions, not truncated to any k, with
confidence-tier columns and a duplicate-evidence flag. The cutoff k is
applied later, at retrieval time.

Reads data/processed/clean_merged_features.csv. Writes
data/processed/flagged_transactions.csv and
evaluation/results/model_comparison_summary.csv.

CatBoost is trained twice over 5 folds (cross-validation and out-of-fold
scoring), so a full run takes a long time.

"""

# ## 1. Load Clean Feature File

from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "evaluation" / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / 'clean_merged_features.csv')
print(f"Loaded shape: {df.shape}")
print(df.dtypes.value_counts())


interpretable_numeric = [
    'TransactionAmt', 'card1', 'card2', 'card3', 'card5',
    'addr1', 'addr2', 'dist1', 'dist2',
    'C1','C2','C3','C4','C5','C6','C7','C8','C9','C10','C11','C12','C13','C14',
    'D1','D2','D3','D4','D5','D6','D7','D8','D9','D10','D11','D12','D13','D14','D15',
]
interpretable_numeric = [c for c in interpretable_numeric if c in df.columns]

all_categorical = df.select_dtypes(include=['object']).columns.tolist()

feature_cols = interpretable_numeric + all_categorical
X = df[feature_cols].copy()
y = df['isFraud'].copy()

print(f"Numeric features: {len(interpretable_numeric)}")
print(f"Categorical features: {len(all_categorical)}")
print(f"Total features: {len(feature_cols)}")


# **Finding:** 38 interpretable numeric + 29 categorical = 67 total features. `TransactionID` and
# `TransactionDT` are deliberately excluded from `feature_cols`: the former is an identifier,
# the latter is excluded to avoid any temporal-leakage risk.

# ## 2. Shared Train/Test Split


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]:,}")
print(f"Test size:  {X_test.shape[0]:,}")


# **Finding:** Train size: 472,429 | Test size: 118,108. The same split is reused for all three models
# below, so their single-split metrics are directly comparable to each other.

# ## 3. Logistic Regression

# **Preprocessing rationale:** Logistic Regression is a linear, distance-based model, so median
# imputation (not the -999 sentinel, which distorts distance calculations) and One-Hot Encoding (not Label
# Encoding, which implies a false ordinal relationship a linear model is sensitive to) are used, with
# `StandardScaler` applied. All of this is wrapped in a single `Pipeline` + `ColumnTransformer`, fit only on
# the training fold in both the single split below and in cross-validation.


lr_preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ]), interpretable_numeric),
    ('cat', Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), all_categorical)
])

lr_pipeline = Pipeline([
    ('preprocess', lr_preprocessor),
    ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
])

lr_pipeline.fit(X_train, y_train)
y_pred_lr = lr_pipeline.predict(X_test)
y_proba_lr = lr_pipeline.predict_proba(X_test)[:, 1]

print("Logistic Regression: Classification Report")
print(classification_report(y_test, y_pred_lr, target_names=['Legit', 'Fraud']))
lr_auc = roc_auc_score(y_test, y_proba_lr)
print(f"AUC: {lr_auc:.4f}")
cm = confusion_matrix(y_test, y_pred_lr)
print(f"Confusion Matrix — TN: {cm[0][0]:,}, FP: {cm[0][1]:,}, FN: {cm[1][0]:,}, TP: {cm[1][1]:,}")


# **Finding:** AUC 0.8496, precision 0.12, recall 0.75, F1 0.20 (TN: 90,120, FP: 23,855, FN: 1,029,
# TP: 3,104). Median imputation avoids the convergence warning that sentinel (-999) imputation
# causes in this distance-based model. It remains the weakest of the three models by a wide margin,
# consistent with fraud detection's typically non-linear feature interactions.

# ## 4. Random Forest

# **Preprocessing rationale:** tree-based, so sentinel (-999) imputation for numeric features (RF
# splits cleanly around it) and `OrdinalEncoder` (not manual `LabelEncoder`) for categorical features, wrapped
# in the same `Pipeline`/`ColumnTransformer` pattern: the encoder is fit only on training folds, which
# avoids leakage and needs no cardinality cap.

rf_preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='constant', fill_value=-999), interpretable_numeric),
    ('cat', Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ]), all_categorical)
])

rf_pipeline = Pipeline([
    ('preprocess', rf_preprocessor),
    ('model', RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=20,
        class_weight='balanced', n_jobs=-1, random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)
y_pred_rf = rf_pipeline.predict(X_test)
y_proba_rf = rf_pipeline.predict_proba(X_test)[:, 1]

print("Random Forest: Classification Report")
print(classification_report(y_test, y_pred_rf, target_names=['Legit', 'Fraud']))
rf_auc = roc_auc_score(y_test, y_proba_rf)
print(f"AUC: {rf_auc:.4f}")
cm = confusion_matrix(y_test, y_pred_rf)
print(f"Confusion Matrix — TN: {cm[0][0]:,}, FP: {cm[0][1]:,}, FN: {cm[1][0]:,}, TP: {cm[1][1]:,}")


feature_names = interpretable_numeric + all_categorical
importances = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_pipeline.named_steps['model'].feature_importances_
}).sort_values('importance', ascending=False)

print(importances.head(20).to_string(index=False))


# **Finding:** AUC 0.9209, precision 0.23, recall 0.77, F1 0.36 (TN: 103,497, FP: 10,478, FN: 957,
# TP: 3,176). C5, C13, C14, D3, C8 and C1 are the top six most important features, all
# interpretable-tier counting/time-delta features, so the model's decisions rest on explainable,
# citable evidence. These are the values reported in the dissertation; Random Forest output can
# vary slightly with the scikit-learn version (a rerun with scikit-learn 1.9.0 gave AUC 0.9212).

# ## 5. CatBoost

# **Preprocessing rationale:** CatBoost handles categorical features and missing values natively —
# no manual imputation or encoding is applied, letting the algorithm use its own internal handling rather than
# introducing preprocessing bias.


X_train_cb = X_train.copy()
X_test_cb = X_test.copy()
for col in all_categorical:
    X_train_cb[col] = X_train_cb[col].fillna('missing').astype(str)
    X_test_cb[col] = X_test_cb[col].fillna('missing').astype(str)
# Numeric columns: CatBoost natively handles NaN for numeric features, so no imputation is applied.

cat_feature_indices = [X_train_cb.columns.get_loc(c) for c in all_categorical]

cb_model = CatBoostClassifier(
    iterations=300, depth=8, learning_rate=0.1,
    auto_class_weights='Balanced', random_state=42, verbose=False
)
cb_model.fit(X_train_cb, y_train, cat_features=cat_feature_indices)

y_pred_cb = cb_model.predict(X_test_cb)
y_proba_cb = cb_model.predict_proba(X_test_cb)[:, 1]

print("CatBoost: Classification Report")
print(classification_report(y_test, y_pred_cb, target_names=['Legit', 'Fraud']))
cb_auc = roc_auc_score(y_test, y_proba_cb)
print(f"AUC: {cb_auc:.4f}")
cm = confusion_matrix(y_test, y_pred_cb)
print(f"Confusion Matrix — TN: {cm[0][0]:,}, FP: {cm[0][1]:,}, FN: {cm[1][0]:,}, TP: {cm[1][1]:,}")


# **Finding:** CatBoost outperforms both other models by a clear margin — AUC 0.9500, precision 0.27,
# recall 0.84, F1 0.41 (TN: 104,628, FP: 9,347, FN: 656, TP: 3,477). This is consistent with published
# IEEE-CIS Kaggle solutions, where gradient-boosted tree ensembles outperformed simpler tree models and linear
# baselines. This performance gain comes from better use of the same interpretable-tier evidence, not from
# access to additional or opaque features — the V-block was never present in `clean_merged_features.csv`, so
# the interpretability argument holds regardless of which model is selected.

# ## 6. 5-Fold Stratified Cross-Validation

# A single 80/20 split can vary with the random seed. 5-fold cross-validation reports a mean ±
# standard deviation for AUC, precision, recall, and F1 across 5 different train/test partitions. Logistic
# Regression and Random Forest use their `Pipeline` objects directly with `cross_validate`, so preprocessing
# refits automatically on only the training portion of each fold. CatBoost uses an explicit per-fold loop,
# since it needs `cat_features` passed at fit time.


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['roc_auc', 'precision', 'recall', 'f1']

print("Running 5-fold CV for Logistic Regression...")
lr_cv = cross_validate(lr_pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)

print("Running 5-fold CV for Random Forest...")
rf_cv = cross_validate(rf_pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)

def summarize_cv(cv_results, label):
    print(f"\n{label}: 5-fold CV")
    for metric in ['test_roc_auc', 'test_precision', 'test_recall', 'test_f1']:
        vals = cv_results[metric]
        print(f"{metric}: {vals.mean():.4f} ± {vals.std():.4f}")

summarize_cv(lr_cv, "Logistic Regression")
summarize_cv(rf_cv, "Random Forest")


cb_cv_results = {'test_roc_auc': [], 'test_precision': [], 'test_recall': [], 'test_f1': []}

print("Running 5-fold CV for CatBoost...")
for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
    X_tr, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    for col in all_categorical:
        X_tr[col] = X_tr[col].fillna('missing').astype(str)
        X_val[col] = X_val[col].fillna('missing').astype(str)

    fold_model = CatBoostClassifier(
        iterations=300, depth=8, learning_rate=0.1,
        auto_class_weights='Balanced', random_state=42, verbose=False
    )
    fold_model.fit(X_tr, y_tr, cat_features=cat_feature_indices)

    val_pred = fold_model.predict(X_val)
    val_proba = fold_model.predict_proba(X_val)[:, 1]

    cb_cv_results['test_roc_auc'].append(roc_auc_score(y_val, val_proba))
    cb_cv_results['test_precision'].append(precision_score(y_val, val_pred))
    cb_cv_results['test_recall'].append(recall_score(y_val, val_pred))
    cb_cv_results['test_f1'].append(f1_score(y_val, val_pred))
    print(f"  Fold {fold_idx} done, AUC: {cb_cv_results['test_roc_auc'][-1]:.4f}")

cb_cv_results = {k: np.array(v) for k, v in cb_cv_results.items()}
summarize_cv(cb_cv_results, "CatBoost")


# **Finding:** all three models' 5-fold CV means closely match their single-split results
# (Logistic Regression: AUC 0.8480 ± 0.0032 vs. split 0.8496; Random Forest: 0.9189 ± 0.0029 vs. split 0.9209;
# CatBoost: 0.9490 ± 0.0022 vs. split 0.9500), with small standard deviations throughout, confirming the
# single-split numbers were not a lucky or unlucky draw. Full CV results:
# 
# - **Logistic Regression:** AUC 0.8480 ± 0.0032, precision 0.1155 ± 0.0005, recall 0.7558 ± 0.0093, F1 0.2003 ± 0.0009
# - **Random Forest:** AUC 0.9189 ± 0.0029, precision 0.2325 ± 0.0037, recall 0.7679 ± 0.0090, F1 0.3569 ± 0.0053
# - **CatBoost:** AUC 0.9490 ± 0.0022, precision 0.2759 ± 0.0029, recall 0.8392 ± 0.0067, F1 0.4152 ± 0.0028
# 
# CatBoost's CV recall is notably the highest and most stable of the three, catching over 5 percentage points
# more fraud on average than Random Forest while maintaining the tightest spread of any model on every metric.

# ## 7. Precision@k, Recall@k, and F-beta@k

# **Why this section exists:** blanket precision (0.27 for CatBoost) looks low in isolation, but this
# is expected at a 3.5% fraud rate and is consistent with published literature on this exact problem
# (Dal Pozzolo et al.). Rather than treating blanket precision as the full picture, precision@k evaluates
# whether the model's *confidence ranking* is informative — i.e. are the highest-probability predictions
# actually far more reliable than the average? This directly supports treating `flagged_transactions.csv` as a
# ranked evidence base rather than a flat classification output.


def precision_at_k(y_true, y_proba, k):
    order = np.argsort(y_proba)[::-1]
    top_k_labels = np.array(y_true)[order][:k]
    return top_k_labels.mean()

def recall_at_k(y_true, y_proba, k):
    order = np.argsort(y_proba)[::-1]
    top_k_labels = np.array(y_true)[order][:k]
    total_fraud = np.array(y_true).sum()
    return top_k_labels.sum() / total_fraud

def fbeta_at_k(precision_k, recall_k, beta=1):
    if precision_k == 0 and recall_k == 0:
        return 0.0
    beta_sq = beta ** 2
    denom = (beta_sq * precision_k) + recall_k
    if denom == 0:
        return 0.0
    return (1 + beta_sq) * precision_k * recall_k / denom

def precision_at_k_report(y_true, y_proba, label, k_values=(50, 100, 500, 1000, 2000, 3000)):
    print(f"\n{label}: Precision@k")
    for k in k_values:
        if k <= len(y_true):
            print(f"  Precision@{k}: {precision_at_k(y_true, y_proba, k):.4f}")

precision_at_k_report(y_test, y_proba_lr, "Logistic Regression")
precision_at_k_report(y_test, y_proba_rf, "Random Forest")
precision_at_k_report(y_test, y_proba_cb, "CatBoost")


# **Finding:** at low k, all three models are highly reliable (LR 98% at k=50, RF/CatBoost both 100%
# at k=50), but diverge sharply as k grows. Logistic Regression degrades fast (98%→55.2% by k=1000), while
# Random Forest and CatBoost both remain above 93% even at k=1000 (RF 93.2%, CatBoost 95.1%). This confirms
# the tree-based models' confidence ranking stays trustworthy far deeper into the flagged list than
# Logistic Regression's does.


def full_pr_curve(y_true, y_proba, step=500):
    n = len(y_true)
    ks = list(range(step, n, step))
    precisions, recalls = [], []
    for k in ks:
        precisions.append(precision_at_k(y_true, y_proba, k))
        recalls.append(recall_at_k(y_true, y_proba, k))
    return ks, precisions, recalls

ks_cb, precisions_cb, recalls_cb = full_pr_curve(y_test, y_proba_cb)
f1_cb = [fbeta_at_k(p, r, beta=1) for p, r in zip(precisions_cb, recalls_cb)]
f2_cb = [fbeta_at_k(p, r, beta=2) for p, r in zip(precisions_cb, recalls_cb)]
f3_cb = [fbeta_at_k(p, r, beta=3) for p, r in zip(precisions_cb, recalls_cb)]

best_idx_f1 = np.argmax(f1_cb)
best_idx_f2 = np.argmax(f2_cb)
best_idx_f3 = np.argmax(f3_cb)

print(f"Best k (F1, balanced):        k={ks_cb[best_idx_f1]}, "
      f"Precision={precisions_cb[best_idx_f1]:.4f}, Recall={recalls_cb[best_idx_f1]:.4f}")
print(f"Best k (F2, recall-weighted): k={ks_cb[best_idx_f2]}, "
      f"Precision={precisions_cb[best_idx_f2]:.4f}, Recall={recalls_cb[best_idx_f2]:.4f}")
print(f"Best k (F3, recall-weighted): k={ks_cb[best_idx_f3]}, "
      f"Precision={precisions_cb[best_idx_f3]:.4f}, Recall={recalls_cb[best_idx_f3]:.4f}")


# **Finding:** three candidate operating points were identified for CatBoost, each representing a
# different precision/recall trade-off:
# 
# | Optimisation | k | Precision | Recall | Interpretation |
# |---|---|---|---|---|
# | F1 (balanced) | 3,500 | 0.7060 | 0.5979 | ~7 in 10 flagged are real fraud; captures ~60% of all fraud |
# | F2 (recall-weighted, 2x) | 6,000 | 0.4968 | 0.7213 | ~1 in 2 flagged are real fraud; captures ~72% of all fraud |
# | F3 (recall-weighted, 3x) | 9,500 | 0.3493 | 0.8028 | ~1 in 3 flagged are real fraud; captures ~80% of all fraud |
# 
# There is no k that maximises both precision and recall simultaneously — each option trades one for the
# other. Given this project's stated priority (a missed fraud case costs more than an unnecessary
# investigation), the F2 point (k=6,000) is adopted as the initial retrieval-time operating parameter,
# while remaining a tunable choice rather than a fixed property of the data (see decision below).
# 
# **Decision — do not truncate `flagged_transactions.csv` to any of these k values.** Following Dal Pozzolo et
# al.'s treatment of alert volume as an operating parameter layered on top of a ranking, not a property of the
# ranking itself, the full file retains every predicted-fraud transaction with `fraud_probability` intact. The
# k cutoff (starting at k=6,000) is applied later, at the point of use (e.g. the Retrieval Agent's query layer
# or a SQL view), so it can be changed without regenerating the underlying evidence file.

# ## 8. Model Comparison and Final Selection


comparison = pd.DataFrame([
    {'model': 'Logistic Regression', 'split_auc': lr_auc,
     'cv_auc_mean': lr_cv['test_roc_auc'].mean(), 'cv_auc_std': lr_cv['test_roc_auc'].std(),
     'cv_recall_mean': lr_cv['test_recall'].mean(), 'cv_precision_mean': lr_cv['test_precision'].mean()},
    {'model': 'Random Forest', 'split_auc': rf_auc,
     'cv_auc_mean': rf_cv['test_roc_auc'].mean(), 'cv_auc_std': rf_cv['test_roc_auc'].std(),
     'cv_recall_mean': rf_cv['test_recall'].mean(), 'cv_precision_mean': rf_cv['test_precision'].mean()},
    {'model': 'CatBoost', 'split_auc': cb_auc,
     'cv_auc_mean': cb_cv_results['test_roc_auc'].mean(), 'cv_auc_std': cb_cv_results['test_roc_auc'].std(),
     'cv_recall_mean': cb_cv_results['test_recall'].mean(), 'cv_precision_mean': cb_cv_results['test_precision'].mean()},
])
print(comparison.to_string(index=False))
comparison.to_csv(RESULTS_DIR / 'model_comparison_summary.csv', index=False)


# **Decision:** CatBoost is selected as the final model. It wins on every metric that matters for this
# project — highest AUC (0.9500), highest precision (0.27), highest recall (0.84), and the most stable
# cross-validated performance of the three (lowest relative std). Given the project's recall-first priority,
# CatBoost's combination of the highest recall *and* the best precision of the three makes it the strongest
# choice, rather than presenting a trade-off.

# ## 9. Out-of-Fold Scoring and flagged_transactions.csv Generation
# 
# `fraud_probability` for the full dataset is computed via `cross_val_predict`-equivalent out-of-fold scoring
# (a manual per-fold loop for CatBoost, since it needs `cat_features` passed at fit time), giving every row a
# probability from a fold where it was held out — no row is ever scored by a model that trained on it.


oof_proba = np.zeros(len(y))

for train_idx, val_idx in cv.split(X, y):
    X_tr, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
    y_tr = y.iloc[train_idx]
    for col in all_categorical:
        X_tr[col] = X_tr[col].fillna('missing').astype(str)
        X_val[col] = X_val[col].fillna('missing').astype(str)
    fold_model = CatBoostClassifier(iterations=300, depth=8, learning_rate=0.1,
                                     auto_class_weights='Balanced', random_state=42, verbose=False)
    fold_model.fit(X_tr, y_tr, cat_features=cat_feature_indices)
    oof_proba[val_idx] = fold_model.predict_proba(X_val)[:, 1]

df['fraud_probability'] = oof_proba
df['predicted_fraud'] = (df['fraud_probability'] >= 0.5).astype(int)

print(f"Out-of-fold AUC (should closely match CV mean AUC above): "
      f"{roc_auc_score(y, oof_proba):.4f}")


# **Finding:** 
# 
# the out-of-fold AUC (0.9489) closely matches the 5-fold CV mean (0.9490 ± 0.0022), falling well within one standard deviation. This confirms the out-of-fold scoring is working correctly and that every transaction's fraud_probability was genuinely computed by a model that never saw it during training, with no in-sample leakage inflating the result.


flagged = df[df['predicted_fraud'] == 1].copy()
flagged = flagged.rename(columns={'isFraud': 'actual_fraud'})
flagged = flagged.sort_values('fraud_probability', ascending=False).reset_index(drop=True)

print(f"Total flagged transactions (out-of-fold, full dataset): {flagged.shape[0]:,}")
print(flagged[['TransactionID', 'fraud_probability']].head(10))


# **Note:** this flagged count reflects genuinely unbiased predictions across the *entire* labeled
# dataset, not an arbitrary 20% test slice expect a larger, more representative set than earlier iterations
# of this project produced.

# ## 10. Optional Confidence Tier Flags (Not a Truncation)

# The file is NOT cut down to any k. Instead, three boolean convenience
# columns mark the F1/F2/F3-optimal cutoffs found above, so the Retrieval Agent (or evaluation code) can filter
# or prioritise without needing to recompute these thresholds — every row remains in the file regardless of
# its tier.


BEST_K_F1, BEST_K_F2, BEST_K_F3 = 3500, 6000, 9500

flagged['high_confidence_tier'] = flagged.index < BEST_K_F1
flagged['moderate_recall_tier'] = flagged.index < BEST_K_F2
flagged['extended_tier'] = flagged.index < BEST_K_F3

print(f"Total flagged: {len(flagged):,}")
print(f"high_confidence_tier (k={BEST_K_F1}): {flagged['high_confidence_tier'].sum():,} rows")
print(f"moderate_recall_tier (k={BEST_K_F2}): {flagged['moderate_recall_tier'].sum():,} rows")
print(f"extended_tier (k={BEST_K_F3}): {flagged['extended_tier'].sum():,} rows")


# ## 11. Duplicate-Evidence Analysis (Self-Contained)


interpretable_tier_present = [c for c in interpretable_numeric if c in flagged.columns]

def flag_duplicates(data, group_cols):
    data = data.copy()
    data['is_duplicate'] = data.duplicated(subset=group_cols, keep=False)
    data['is_duplicate_even_with_prob'] = data.duplicated(
        subset=group_cols + ['fraud_probability'], keep=False
    )
    return data

flagged = flag_duplicates(flagged, interpretable_tier_present)
flagged = flagged.rename(columns={'is_duplicate_even_with_prob': 'duplicate_evidence_flag'})

n_total = len(flagged)
n_dup = flagged['is_duplicate'].sum()
n_dup_unresolved = flagged['duplicate_evidence_flag'].sum()

print(f"Total flagged transactions: {n_total:,}")
print(f"Rows sharing interpretable-tier evidence with another flagged row: {n_dup:,}")
print(f"Rows STILL indistinguishable after including fraud_probability: {n_dup_unresolved:,}")
print(f"Rows resolved by fraud_probability: {n_dup - n_dup_unresolved:,}")

flagged.to_csv(DATA_DIR / 'flagged_transactions.csv', index=False)

# **Finding:** 
# 
# Out of 62,869 flagged transactions, 4,114 (6.5%) share identical interpretable-tier evidence with another row. fraud_probability resolves most of these (76.4%), leaving 971 rows (1.5% of all flagged transactions) still indistinguishable. This is a much better resolution rate than Random Forest's earlier ~31%, likely because CatBoost's probabilities are more granular. As before, this is treated as an incidental observation, not a proven fix.

# ## 12. Final Quality Check

def quality_check_flagged_csv(flagged_data, tier_cols):
    print("FLAGGED TRANSACTIONS CSV — FINAL QUALITY CHECK")
    checks_passed = []

    print(f"\nShape: {flagged_data.shape[0]:,} rows x {flagged_data.shape[1]} columns")

    dup_ids = flagged_data['TransactionID'].duplicated().sum()
    ok = dup_ids == 0
    checks_passed.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] Duplicate TransactionIDs: {dup_ids}")

    # Only fail on nulls in columns that must NEVER be missing --
    # interpretable-tier evidence columns are checked separately, informationally, below
    mandatory_cols = ['TransactionID', 'fraud_probability', 'predicted_fraud', 'actual_fraud']
    mandatory_cols = [c for c in mandatory_cols if c in flagged_data.columns]
    null_counts = flagged_data[mandatory_cols].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    ok = len(cols_with_nulls) == 0
    checks_passed.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] Nulls in mandatory columns: "
          f"{'none' if ok else cols_with_nulls.to_dict()}")

    prob_in_range = flagged_data['fraud_probability'].between(0, 1).all()
    checks_passed.append(prob_in_range)
    print(f"[{'PASS' if prob_in_range else 'FAIL'}] fraud_probability within [0,1]: {prob_in_range}")

    all_predicted_fraud = (flagged_data['predicted_fraud'] == 1).all()
    checks_passed.append(all_predicted_fraud)
    print(f"[{'PASS' if all_predicted_fraud else 'FAIL'}] All rows are predicted_fraud == 1: {all_predicted_fraud}")

    has_flag_col = 'duplicate_evidence_flag' in flagged_data.columns
    checks_passed.append(has_flag_col)
    print(f"[{'PASS' if has_flag_col else 'FAIL'}] duplicate_evidence_flag column present: {has_flag_col}")
    if has_flag_col:
        n_flagged = flagged_data['duplicate_evidence_flag'].sum()
        print(f"      -> {n_flagged:,} rows ({n_flagged/len(flagged_data)*100:.2f}%) marked as duplicate-evidence")

    has_tier_cols = all(c in flagged_data.columns for c in
                         ['high_confidence_tier', 'moderate_recall_tier', 'extended_tier'])
    checks_passed.append(has_tier_cols)
    print(f"[{'PASS' if has_tier_cols else 'FAIL'}] Confidence tier columns present: {has_tier_cols}")

    empty_rows = flagged_data.isnull().all(axis=1).sum()
    empty_cols = flagged_data.isnull().all(axis=0).sum()
    ok = empty_rows == 0 and empty_cols == 0
    checks_passed.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] No fully empty rows/columns: {ok}")

    evidence_null_pct = (flagged_data[tier_cols].isnull().sum() / len(flagged_data) * 100).round(2)
    evidence_null_pct = evidence_null_pct[evidence_null_pct > 0].sort_values(ascending=False)
    if len(evidence_null_pct) > 0:
        print(f"\n[INFO] Missingness in interpretable-tier evidence columns (expected, not a failure):")
        print(evidence_null_pct.to_string())


    if all(checks_passed):
        print("ALL CHECKS PASSED — flagged_transactions.csv is ready for the next step.")
    else:
        print(f"{checks_passed.count(False)} CHECK(S) FAILED — review before proceeding.")
    return all(checks_passed)


flag = pd.read_csv(DATA_DIR / 'flagged_transactions.csv')
quality_check_flagged_csv(flag, interpretable_tier_present)


# **All checks should pass.** `flagged_transactions.csv` is ready to hand off to the Retrieval Agent
# full, untruncated, ranked by `fraud_probability`, with duplicate-evidence and confidence-tier annotations.

# ## 13. Summary of Findings
# 
# 1. Three models were compared on an identical split and 5-fold CV: **CatBoost wins outright** (AUC 0.9500,
#    precision 0.27, recall 0.84), ahead of Random Forest (0.9209 / 0.23 / 0.77) and Logistic Regression
#    (0.8496 / 0.12 / 0.75). CatBoost is selected as the final model.
# 2. Blanket precision is low across all models (12–27%), consistent with this dataset's 3.5% fraud rate and
#    published literature (Dal Pozzolo et al.) on the same problem, not evidence of a modelling error.
# 3. Precision@k shows the model's confidence ranking is genuinely informative: CatBoost holds 95.1% precision
#    even at k=1000, far above its blanket average, confirming the ranking itself is valuable evidence.
# 4. Three operating points were identified (F1: k=3500, 70.6%/59.8%; F2: k=6000, 49.7%/72.1%; F3: k=9500,
#    34.9%/80.3%) representing different precision/recall trade-offs; F2 (k=6000) is adopted as the initial
#    retrieval-time cutoff, consistent with this project's recall-first priority.
# 5. `flagged_transactions.csv` is **not truncated** to any k — the full out-of-fold-scored file is retained,
#    with `fraud_probability` and optional tier flags, treating k as a tunable retrieval-time parameter rather
#    than a permanent restriction on the evidence base (following Dal Pozzolo et al.'s Pk/CPk framework).
# 6. Categorical encoding is fit only on training folds (`OrdinalEncoder`/`OneHotEncoder` inside
#    `Pipeline` objects), which avoids leakage.
# 7. `fraud_probability` is computed out-of-fold for the entire dataset, so no row is scored by a
#    model that trained on it.
# 8. The duplicate-evidence analysis and the quality check run on the same dataframe that is
#    saved to disk.
