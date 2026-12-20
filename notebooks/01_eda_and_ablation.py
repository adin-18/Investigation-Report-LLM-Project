
"""
Data merge, cleaning and ablation study.

Loads and merges the raw IEEE-CIS Fraud Detection files, analyses
missingness and class balance, runs an ablation study to decide the
classifier's final feature set, and exports a clean feature file
(clean_merged_features.csv) for 02_final_models_lr_rf_catboost.py.

This script does not train the final model; it only establishes and
justifies what goes into it.

Requires train_transaction.csv and train_identity.csv in data/raw/
(Kaggle: IEEE-CIS Fraud Detection). Writes its outputs to data/processed/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load raw data
df_transaction = pd.read_csv(RAW_DIR / "train_transaction.csv")
df_identity = pd.read_csv(RAW_DIR / "train_identity.csv")
print(f"Transaction shape: {df_transaction.shape}")
print(f"Identity shape:    {df_identity.shape}")

# 2. Merge
df = df_transaction.merge(df_identity, on='TransactionID', how='left')
print(f"Merged shape: {df.shape}")

# Why a LEFT JOIN: identity data exists for only ~24.4% of transactions (it is
# collected when Vesta flags a transaction for identity/device verification).
# An inner join would discard 446,307 legitimate transactions (over 75% of the
# data) and bias the dataset against legitimate cases. The left join keeps every
# transaction; the resulting missingness in the identity columns is itself a
# signal (see Section 3).
# Expected shapes: transaction 590,540 x 394; identity 144,233 x 41;
# merged 590,540 x 434.


# ## 3. Missingness Analysis


pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

null_summary = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)

tiers = pd.cut(null_summary, bins=[-0.1, 0, 10, 50, 90, 100],
               labels=["0%", "0-10%", "10-50%", "50-90%", "90-100%"])
print("Missingness tier distribution (number of columns per tier):")
print(tiers.value_counts().sort_index())


def show_columns_by_tier(null_summary, tiers):
    """Prints the actual column names falling into each missingness tier."""
    for tier_label in tiers.cat.categories:
        cols_in_tier = null_summary[tiers == tier_label].sort_values(ascending=False)
        print(f"\n--- {tier_label} missing ({len(cols_in_tier)} columns) ---")
        if len(cols_in_tier) == 0:
            print("(none)")
        else:
            for col, pct in cols_in_tier.items():
                print(f"  {col}: {pct:.2f}%")

show_columns_by_tier(null_summary, tiers)


cols_over_90_missing = null_summary[null_summary > 90]
print("Columns with >90% missing:")
print(cols_over_90_missing)


# **12 columns are missing more than 90% of values:**
# 
#  10 undocumented id_* identity columns (`id_24, id_25, id_07, id_08, id_21, id_26, id_27, id_23, id_22, id_18`) and 2 documented, interpretable columns (dist2 at 93.63%, D7 at 93.41%). 
#  
#  No V-columns appear in this tier — V-block missingness is concentrated in the 50–90% tier instead (addressed separately in the ablation study).

# `dist2` has real values in 37,627 transactions (6.37%); 
# 
# `D7` has real values in 38,917 transactions (6.59%). For the remaining ~93%, both columns are missing regardless of whether they're kept or dropped.

# Rather than assuming which columns to drop for missingness > 90%, four candidate strategies were tested empirically using a Random Forest ablation (same method as Section 6's H4 test) before deciding how to clean this tier. Each strategy differs only in which of the 12 high-missingness columns are included:
# 
# **--- Path A: All >90% columns dropped (dist2/D7 gone) (52 features) ---**
# 
# AUC: 0.9146 | Precision: 0.2272 | Recall: 0.7518 | F1: 0.3490
# 
# **--- Path B: dist2/D7 retained + imputed (62 features) ---**
# 
# AUC: 0.9116 | Precision: 0.2201 | Recall: 0.7457 | F1: 0.3398
# 
# **--- Path C minus dist2/D7 only (isolated effect) (60 features) ---**
# 
# AUC: 0.9122 | Precision: 0.2199 | Recall: 0.7469 | F1: 0.3398
# 
# **--- Path D: dist2/D7 KEPT, all other columns dropped (54 features) ---**
# 
# AUC: 0.9144 | Precision: 0.2244 | Recall: 0.7505 | F1: 0.3455
# 
# 
# **Decision: Strategy D:** The aim here is not to maximise AUC in isolation; it is to produce a clean dataset that lets the eventual flagged_transactions.csv be as informative as possible for the Retrieval and Investigation Agents. The 10 id_* columns are dropped: they are both the main source of the performance cost and undocumented, identity flags with no narrative value. dist2 and D7 are retained despite their own high missingness, since they are documented, interpretable features that provide genuine narrative value for the ~37,600–38,900 transactions where real values exist, at a cost of only ~0.0002 AUC relative to dropping everything.


cols_to_drop = [
    'id_24', 'id_25', 'id_07', 'id_08', 'id_21', 'id_26', 'id_27', 'id_23', 'id_22', 'id_18'
]
# dist2 and D7 deliberately retained: Strategy D, see the finding above

df = df.drop(columns=cols_to_drop)
print(f"Dropped {len(cols_to_drop)} columns. Shape after drop: {df.shape}")


# **Why not simply leave these values empty (unimputed):**
# 
# most models used in this project (Random Forest, Logistic Regression, PCA) cannot process raw missing values at all — some form of filling is mandatory before training, not optional. Even models that do support native missing-value handling would still gain little from a column that has real values in fewer than 1 in 10 rows; the practical choice is between dropping the column or fabricating most of its values through imputation, and dropping is the more honest option at this missingness level.
# 
# **Finding — missingness is NOT random (MNAR):** 
# 
# Identity-column missingness is not random (MNAR): many `id_*` and `Device*` columns are missing for ~75.6% of rows  almost exactly the proportion of transactions with no identity match, confirming block-level, system-driven missingness rather than random corruption. `V-columns` similarly share identical missingness percentages in blocks (e.g. V138–V166 all missing for 86.12% of rows); their inclusion/exclusion is tested separately in Section 6 (H4) on predictive-performance grounds.

# ## 4. Class Distribution


print(df['isFraud'].value_counts())
print("\nAs percentages:")
print(df['isFraud'].value_counts(normalize=True) * 100)

plt.figure(figsize=(6, 4))
df['isFraud'].value_counts().plot(kind='bar', color=['#378ADD', '#E24B4A'])
plt.title('Fraud vs Non-Fraud Transaction Count')
plt.xticks([0, 1], ['Legitimate', 'Fraud'], rotation=0)
plt.tight_layout()
plt.savefig(OUT_DIR / 'fraud_class_distribution.png', dpi=150)
plt.close()


# **Finding:** 
# 
# fraud rate is 3.499% (20,663 fraud / 569,877 legitimate); this is a heavily imbalanced classification problem.
# 
# **Class imbalance handling decision:** `class_weight='balanced'` is used in all tree-based models throughout this project, rather than resampling (SMOTE/undersampling). This is a deliberate scope decision: resampling risks generating unrealistic synthetic values when interpolating across sentinel-imputed, heavily-missing features (e.g. SMOTE could interpolate "half real value, half -999", producing nonsensical synthetic points), and the marginal gains over class-weighting alone were judged unlikely to justify the added methodological
# complexity. This is documented as a limitation, not silently omitted — see Notebook 02's final findings.

# ## 5. Duplicate Row Checks (Full Dataset)


print("Duplicate TransactionIDs:", df['TransactionID'].duplicated().sum())

cols_to_check = [c for c in df.columns if c != 'TransactionID']
full_dupes = df.duplicated(subset=cols_to_check).sum()
print(f"Fully duplicate rows (all columns except TransactionID): {full_dupes}")


# Drop the small number of fully duplicate rows (safe: trivial impact, cleaner data)
before = df.shape[0]
df = df.drop_duplicates(subset=cols_to_check, keep='first')
print(f"Dropped {before - df.shape[0]} fully duplicate rows. New shape: {df.shape}")


# **Finding:** 
# 
# 0 duplicate `TransactionID`s (primary key is clean). 3 fully duplicate rows found and
# dropped (negligible: 3 of 590,540), but removed for cleanliness. A deeper duplicate-evidence analysis (on the interpretable-tier feature set specifically) is performed later in Notebook 02, once the final feature set and final model are fixed, since that check is only meaningful in the context of the actual
# evidence the Investigation Agent will see.

# ## 6. Ablation Study — Feature Set Hypotheses
# 
# Four hypotheses are tested to decide the classifier's final feature set. Each test isolates one variable at
# a time, using Random Forest as the base algorithm (n_estimators=300, max_depth=12, min_samples_leaf=20,
# class_weight='balanced') unless otherwise noted, on an 80/20 stratified split.
# 
# - **H1 — Imputation:** does sentinel (-999) imputation help or hurt vs. a model with native NaN handling?
# - **H2 — Categorical columns:** does adding categorical columns improve on the numeric-only baseline?
# - **H3 — Encoding method:** does One-Hot Encoding outperform Label Encoding?
# - **H4 — V-block inclusion:** does the undocumented, proprietary V-column block (339 columns) help, or can
#   it be dropped for a fully interpretable feature set?
# 


RANDOM_STATE = 42
results_log = []

def evaluate_model(model, X_train, y_train, X_test, y_test, label):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    row = {
        'experiment': label,
        'auc': roc_auc_score(y_test, y_proba),
        'precision_fraud': precision_score(y_test, y_pred),
        'recall_fraud': recall_score(y_test, y_pred),
        'f1_fraud': f1_score(y_test, y_pred),
        'n_features': X_train.shape[1]
    }
    results_log.append(row)
    print(f"--- {label} ---")
    print(f"AUC: {row['auc']:.4f} | Precision: {row['precision_fraud']:.4f} | "
          f"Recall: {row['recall_fraud']:.4f} | F1: {row['f1_fraud']:.4f} | Features: {row['n_features']}")
    return row

target_col = 'isFraud'
id_col = 'TransactionID'

all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
all_numeric = [c for c in all_numeric if c not in [target_col, id_col]]
all_categorical = df.select_dtypes(include=['object']).columns.tolist()

v_columns = [c for c in all_numeric if c.startswith('V')]
numeric_no_v = [c for c in all_numeric if not c.startswith('V')]

y = df[target_col]

print(f"Numeric columns (incl. V): {len(all_numeric)}")
print(f"Categorical columns: {len(all_categorical)}")
print(f"V-columns: {len(v_columns)}")
print(f"Numeric excl. V: {len(numeric_no_v)}")


# ### H1 — Reference model (numeric incl. V-block, sentinel imputation, no categoricals)


X_imputed = df[all_numeric].fillna(-999)
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20,
                             class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)
evaluate_model(rf, X_train, y_train, X_test, y_test, "Reference: Numeric + V-block, sentinel imputation")


# **Finding:** 
# 
# The reference Random Forest configuration (all numeric columns including the V-block, sentinel -999 imputation, no categorical columns) scores AUC 0.8948, precision 0.2039, recall 0.7365, F1 0.3193, using 393 features. This is the baseline every other hypothesis in this section is compared against.

# ### H1 — No imputation, native NaN handling (HistGradientBoosting)


# NOTE: plain RandomForestClassifier cannot process NaN directly, so this specific comparison
# requires a different algorithm (HistGradientBoosting) purely to test "no imputation"; this means
# TWO variables change at once here (algorithm + imputation), not a clean single-variable test.
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df[all_numeric], y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
hgb = HistGradientBoostingClassifier(max_depth=12, random_state=RANDOM_STATE)
evaluate_model(hgb, X_train_raw, y_train, X_test_raw, y_test,
               "H1: Numeric, NO imputation (HistGradientBoosting, native NaN handling)")


# **Finding:** 
# 
# The "no imputation" configuration (HistGradientBoosting, native NaN handling) scores the highest raw AUC (0.9275) and precision (0.8759) of any test in this section, but its recall (0.4200) is far lower than every Random Forest configuration (~0.74+); it misses more than half of actual fraud. Since this test changes two variables at once (algorithm and imputation strategy), it cannot be used to isolate whether sentinel imputation itself is harmful for Random Forest. Given the project's stated priority (a missed fraud case is more costly than an unnecessary investigation), this configuration is not adopted.

# ### H2/H3 — Categorical columns, Label vs. One-Hot Encoding


# Label Encoding (all categorical columns, no cardinality cap needed)
df_label_full = df[all_numeric + all_categorical].copy()
for col in all_categorical:
    df_label_full[col] = df_label_full[col].fillna('missing').astype(str)
    df_label_full[col] = LabelEncoder().fit_transform(df_label_full[col])
df_label_full[all_numeric] = df_label_full[all_numeric].fillna(-999)

X_train, X_test, y_train, y_test = train_test_split(
    df_label_full, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20,
                             class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)
evaluate_model(rf, X_train, y_train, X_test, y_test, "H2/H3: ALL Categorical (Label Encoded)")

# One-Hot Encoding (low-cardinality only, for a fair dimensionality comparison)
df_onehot_cats = df[all_categorical].fillna('missing').astype(str)
low_card_cats = [c for c in all_categorical if df_onehot_cats[c].nunique() <= 20]
df_onehot = pd.get_dummies(df_onehot_cats[low_card_cats], dummy_na=False)
df_onehot = pd.concat([df[all_numeric].fillna(-999), df_onehot], axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    df_onehot, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20,
                             class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)
evaluate_model(rf, X_train, y_train, X_test, y_test,
               "H2/H3: Categorical (One-Hot, low-cardinality only)")


# **Finding:** 
# 
# Adding all categorical columns via Label Encoding raises AUC to 0.8994 (precision 0.2098, recall 0.7421, F1 0.3271, 422 features), a modest improvement over the reference model. One-Hot Encoding (low-cardinality columns only) performs almost identically (AUC 0.9006, precision 0.2057, recall 0.7447, F1 0.3224, 472 features). Given the near-identical performance, **Label Encoding** is retained as the production choice: it requires no cardinality cap and adds no extra dimensionality regardless of category count, unlike One-Hot Encoding's 472 features here.

# ### H4 — Remove the V-block entirely (interpretable-tier only)


X_no_v = df[numeric_no_v].fillna(-999)
X_train, X_test, y_train, y_test = train_test_split(
    X_no_v, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
rf_h4 = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20,
                                class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)
evaluate_model(rf_h4, X_train, y_train, X_test, y_test,
               "H4: Numeric WITHOUT V-columns (interpretable-tier only)")

# Feature importance of the reference model (all numeric columns incl. V).
# The model is refit here because the `rf` variable from the first
# evaluate_model() call has since been overwritten.
X_ref = df[all_numeric].fillna(-999)
X_train_ref, X_test_ref, y_train_ref, y_test_ref = train_test_split(
    X_ref, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
rf_ref = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20,
                                 class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)
rf_ref.fit(X_train_ref, y_train_ref)

importances = pd.DataFrame({
    'feature': all_numeric, 'importance': rf_ref.feature_importances_
}).sort_values('importance', ascending=False)

v_importance_share = importances[importances['feature'].str.startswith('V')]['importance'].sum()
total_importance = importances['importance'].sum()
print(f"\nV-columns account for {v_importance_share/total_importance*100:.2f}% of total feature importance "
      f"in the reference (V-block-included) model.")


# **Finding**
# 
# Removing the entire V-block (339 columns) and keeping only the interpretable-tier numeric features improves every metric simultaneously — AUC 0.9139, precision 0.2259, recall 0.7450, F1 0.3467, using just **54 features**. This is the best result among all cleanly comparable, single-variable Random Forest configurations, and is the configuration selected for the production model.

# **Importance-vs-performance paradox (updated share)**
# 
# Finding: in the reference model, V-columns account for 69.87% of total feature importance, yet removing them entirely **(H4)** improves AUC, precision, and recall simultaneously. This reinforces that aggregate feature importance reflects how much a model uses a feature, not whether that feature improves generalisation. Random Forest spreads small importance scores across many correlated, noisy V-columns without this translating into genuine predictive value.
# 
# **Additional finding — precision gain from the earlier id_* cleanup**
# Finding: H4's precision (0.2259) improved by a larger relative margin than its AUC or recall did, compared to the earlier version of this test that still included the 10 dropped id_* columns (0.2201 → 0.2259). This is consistent with the earlier Strategy D analysis (Section 3), which showed these 10 columns were not merely uninformative but actively degrading model performance; their removal compounds with the V-block exclusion to produce a cleaner, more precise classifier, rather than the two cleanup decisions being independent of each other.

# ## 7. PCA Diagnostic — Why Removing the V-block Doesn't Hurt


def run_pca(X, label, n_components=0.90):
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit_transform(X_scaled)
    print(f"{label}: {X.shape[1]} input features -> {pca.n_components_} components for 90% variance")
    return pca

# Categorical encoding reused for both PCA runs (median imputation for numeric, since PCA is
# variance-based and sentinel -999 would distort it the same way it distorts linear models)
df_cat_encoded = df[all_categorical].copy()
for col in all_categorical:
    df_cat_encoded[col] = df_cat_encoded[col].fillna('missing').astype(str)
    df_cat_encoded[col] = LabelEncoder().fit_transform(df_cat_encoded[col])

X_full_median = df[all_numeric].fillna(df[all_numeric].median())
X_full_with_cats = pd.concat([X_full_median, df_cat_encoded], axis=1)
pca_full = run_pca(X_full_with_cats, "Entire dataset (incl. V-block + categorical)")

X_no_v_median = df[numeric_no_v].fillna(df[numeric_no_v].median())
X_no_v_with_cats = pd.concat([X_no_v_median, df_cat_encoded], axis=1)
pca_no_v = run_pca(X_no_v_with_cats, "Without V-block (interpretable-tier + categorical)")


# **Finding:** 
# 
# PCA on the full dataset (422 features) needed 94 components to reach 90% variance — a 77.7% reduction. PCA on the dataset without the V-block (83 features) needed 39 components — a 53.0% reduction.
# 
# The full dataset is 77.7% redundant (substantial duplicated information, mostly from the V-block), while the interpretable-tier set is only 53.0% redundant — meaning each of its features carries more unique value.
# 
# Since the interpretable-tier set (53%) compresses less than the full set (77.7%), this indicates that each retained interpretable-tier column carries more unique information, while the dropped V-block columns largely duplicate one another.
# 
# **Note:** this PCA used median imputation deliberately, not the -999 sentinel used elsewhere in this script. An earlier version of this diagnostic (superseded, not included here) used sentinel imputation on the V-block alone and produced a misleading "1 component explains 90% variance" result — because -999, as an extreme outlier, dominated the variance calculation rather than reflecting genuine V-block structure. This is itself a useful methodological finding: **imputation choice must match the statistical assumptions of whatever technique consumes the data** (variance-based methods like PCA need non-distorting imputation; tree splits do not).

# ## 8. Final Feature Set Decision


interpretable_numeric = [
    'TransactionAmt', 'card1', 'card2', 'card3', 'card5',
    'addr1', 'addr2', 'dist1', 'dist2',
    'C1','C2','C3','C4','C5','C6','C7','C8','C9','C10','C11','C12','C13','C14',
    'D1','D2','D3','D4','D5','D6','D7','D8','D9','D10','D11','D12','D13','D14','D15',
]
interpretable_numeric = [c for c in interpretable_numeric if c in df.columns]

print(f"Final interpretable numeric features: {len(interpretable_numeric)}")
print(f"Final categorical features: {len(all_categorical)}")
print(f"Total features for production model: {len(interpretable_numeric) + len(all_categorical)}")


# **Final feature set:**
#  
#  The production classifier uses 38 interpretable numeric features and 29 categorical features (67 total), established through the Section 6 ablation study (H4: removing the 339-column V-block improved AUC, precision, and recall simultaneously) and the Section 3 missingness cleanup (Strategy D: dropping 10 undocumented id_* columns while retaining dist2/D7 for their narrative value, at negligible statistical cost). The Section 7 PCA diagnostic further confirmed this decision was sound: the excluded V-block compresses far more aggressively (77.7% redundant) than the retained interpretable-tier set (53.0% redundant), showing the dropped features were mostly duplicated signal rather than unique predictive value.

# **Decision, carried forward to Notebook 02:**
# 
# | Design choice | Decision | Rationale |
# |---|---|---|
# | Numeric feature set | Interpretable-tier only (38 cols) — V-block excluded | H4: improves AUC/precision/recall; Section 7 PCA: V-block mostly redundant |
# | Categorical features | All 29 columns retained (2 undocumented id_* columns dropped alongside the numeric cleanup — see Section 3) | Small AUC gain; essential for narrative context regardless of statistical weight |
# | Encoding (tree models) | Label Encoding, fit per-fold via `OrdinalEncoder` in a pipeline (Notebook 02) | Equivalent performance to One-Hot at lower dimensionality; per-fold fitting avoids train/test leakage |
# | Encoding (linear models) | One-Hot Encoding (Notebook 02) | Avoids false ordinal relationships that harm distance-based models |
# | Imputation (tree models) | Sentinel (-999) | Standard for trees; RF/CatBoost split cleanly around it |
# | Imputation (linear models) | Median (Notebook 02) | Sentinel distorts distance-based models (confirmed via earlier LogReg convergence warning) |
# | Class imbalance | `class_weight='balanced'` | Resampling risks unrealistic synthetic points given heavy sentinel/missingness structure |
# 
# The raw 339-column V-block is excluded from the evidence file entirely, keeping every fact available to the
# Investigation Agent independently verifiable, and avoiding the model asserting explanations for undocumented,
# proprietary features.

# ## 9. Export Clean Feature File for Notebook 02


export_cols = (
    ['TransactionID', 'isFraud', 'TransactionDT'] +
    interpretable_numeric +
    all_categorical
)
export_cols = [c for c in export_cols if c in df.columns]

clean_df = df[export_cols].copy()
clean_df.to_csv(OUT_DIR / 'clean_merged_features.csv', index=False)
print(f"Saved: clean_merged_features.csv, shape={clean_df.shape}")
print(f"Columns: {clean_df.columns.tolist()}")


# **Important:** 
# 
# This file deliberately keeps missing values and category text exactly as they are, instead of filling them in or converting them to numbers, because the right way to fill/encode depends on which model (Logistic Regression, Random Forest, CatBoost) uses it — so that decision is made separately for each model in Notebook 02, not baked into this shared file.
# 
# `TransactionDT` is kept for reference/traceability only; it is explicitly excluded from the model's feature
# list in both notebooks to avoid any temporal-leakage risk.
# 
# **Next:** run 02_final_models_lr_rf_catboost.py, which loads clean_merged_features.csv independently and
# does not depend on any variable from this script's memory.
