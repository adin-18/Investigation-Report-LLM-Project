"""Build historical_cases.csv, the pool of confirmed-fraud cases used for retrieval.

Uses confirmed fraud transactions that are not in flagged_transactions.csv, so a
flagged transaction can never retrieve itself. For each case it writes a readable
narrative, a compact embedding text and a JSON evidence record.

Input:  data/processed/clean_merged_features.csv, flagged_transactions.csv
Output: data/processed/historical_cases.csv
Usage:  python notebooks/historical_cases.py
"""
import pandas as pd
import numpy as np
import random
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

full_df = pd.read_csv(DATA_DIR / "clean_merged_features.csv")
flagged_df = pd.read_csv(DATA_DIR / "flagged_transactions.csv")

print(full_df.shape)
print(flagged_df.shape)


confirmed_fraud = full_df[full_df["isFraud"] == 1]
flagged_ids = set(flagged_df["TransactionID"])

overlap_count = confirmed_fraud["TransactionID"].isin(flagged_ids).sum()
candidate_cases = confirmed_fraud[~confirmed_fraud["TransactionID"].isin(flagged_ids)].copy()

print(f"Confirmed fraud in full dataset: {len(confirmed_fraud)}")
print(f"Overlapping with flagged set (excluded): {overlap_count}")
print(f"Safe candidates for historical_cases:    {len(candidate_cases)}")


NUMERIC_FEATURES = (
    ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
)

CATEGORICAL_FEATURES = (
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
    + ["id_12", "id_15", "id_16", "id_28", "id_29", "id_30", "id_31",
       "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"]
    + ["DeviceType", "DeviceInfo"]
)

EVIDENCE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
print(f"Total evidence columns: {len(EVIDENCE_COLUMNS)}")  # should be 67


# Use the full safe candidate pool: template generation has no per-case cost,
# so there is no reason to subsample and lose retrieval diversity.
N_CASES = len(candidate_cases)  # 3323

sampled_cases = candidate_cases.sample(n=N_CASES, random_state=42).reset_index(drop=True)
print(f"Using all {len(sampled_cases)} candidates for historical_cases.csv")


def build_narrative(row) -> str:
    lead_parts = []

    if pd.notna(row.get("card4")) and pd.notna(row.get("card6")):
        lead_parts.append(f"A {row['card4']} {row['card6']} transaction of ${row['TransactionAmt']:.2f}")
    else:
        lead_parts.append(f"A transaction of ${row['TransactionAmt']:.2f}")

    if pd.notna(row.get("DeviceType")):
        lead_parts.append(f"was made from a {row['DeviceType']} device")
    else:
        lead_parts.append("was recorded")

    lead_sentence = " ".join(lead_parts) + "."

    has_p_email = pd.notna(row.get("P_emaildomain"))
    has_r_email = pd.notna(row.get("R_emaildomain"))
    if has_p_email and has_r_email:
        if row["P_emaildomain"] == row["R_emaildomain"]:
            email_sentence = f" Both the purchaser and recipient used the {row['P_emaildomain']} email domain."
        else:
            email_sentence = (
                f" The purchaser's email domain was {row['P_emaildomain']}, "
                f"and the recipient's was {row['R_emaildomain']}."
            )
    elif has_p_email:
        email_sentence = f" The purchaser's email domain was {row['P_emaildomain']}."
    else:
        email_sentence = ""

    context_bits = []
    if pd.notna(row.get("ProductCD")):
        context_bits.append(f"was associated with product category '{row['ProductCD']}'")
    if pd.notna(row.get("dist1")):
        context_bits.append(f"included a recorded distance measure of {row['dist1']:.1f}")
    if context_bits:
        if len(context_bits) == 1:
            context_sentence = f" The transaction {context_bits[0]}."
        else:
            context_sentence = f" The transaction {context_bits[0]} and {context_bits[1]}."
    else:
        context_sentence = ""

    c_cols = [f"C{i}" for i in range(1, 15)]
    active_c = [c for c in c_cols if pd.notna(row.get(c)) and row[c] > 0]
    if active_c:
        c_sentence = " Multiple transaction activity indicators were present."
    else:
        c_sentence = ""

    d_cols = [f"D{i}" for i in range(1, 16)]
    active_d_vals = [row[d] for d in d_cols if pd.notna(row.get(d))]
    if active_d_vals:
        unique_vals = sorted(set(active_d_vals))
        if len(unique_vals) == 1:
            d_sentence = f" Several time-related indicators shared the same recorded interval of {unique_vals[0]:.0f}."
        else:
            d_sentence = (
                f" Multiple time-related indicators showed recorded intervals "
                f"ranging from {unique_vals[0]:.0f} to {unique_vals[-1]:.0f}."
            )
    else:
        d_sentence = ""

    closing_sentence = " This transaction was confirmed as fraudulent and retained as a historical investigation record."

    narrative = lead_sentence + email_sentence + context_sentence + c_sentence + d_sentence + closing_sentence
    return narrative.strip()


def build_embedding_text(row) -> str:
    """
    Compact fact-string for embedding -- NOT for display. Strips all
    narrative glue ("A confirmed fraudulent transaction involving...") so
    the embedding depends on the actual distinguishing facts (card type,
    device, email domains, product category) rather than shared sentence
    structure. This is stored separately from `narrative`, which remains
    the human/LLM-readable version shown to the Investigation Agent.
    """
    parts = []

    if pd.notna(row.get("TransactionAmt")):
        parts.append(f"amount:{row['TransactionAmt']:.2f}")

    if pd.notna(row.get("card4")):
        parts.append(row["card4"])
    if pd.notna(row.get("card6")):
        parts.append(row["card6"])

    if pd.notna(row.get("DeviceType")):
        parts.append(row["DeviceType"])

    if pd.notna(row.get("ProductCD")):
        parts.append(f"product-{row['ProductCD']}")

    if pd.notna(row.get("P_emaildomain")):
        parts.append(row["P_emaildomain"])
    if pd.notna(row.get("R_emaildomain")) and row.get("R_emaildomain") != row.get("P_emaildomain"):
        parts.append(row["R_emaildomain"])

    if pd.notna(row.get("dist1")):
        parts.append(f"distance-{row['dist1']:.0f}")

    c_cols = [f"C{i}" for i in range(1, 15)]
    active_c = [c for c in c_cols if pd.notna(row.get(c)) and row[c] > 0]
    if active_c:
        parts.append(" ".join(active_c))

    d_cols = [f"D{i}" for i in range(1, 16)]
    active_d_vals = [row[d] for d in d_cols if pd.notna(row.get(d))]
    if active_d_vals:
        unique_vals = sorted(set(active_d_vals))
        parts.append(f"interval-{unique_vals[0]:.0f}-{unique_vals[-1]:.0f}")

    parts.append("confirmed-fraud")

    return " ".join(str(p) for p in parts)


def build_evidence(row) -> str:
    evidence = {}
    for col in EVIDENCE_COLUMNS:
        val = row.get(col)
        if pd.isna(val):
            evidence[col] = None          # explicit null, not a fabricated default
        elif isinstance(val, (np.integer,)):
            evidence[col] = int(val)
        elif isinstance(val, (np.floating,)):
            evidence[col] = float(val)
        else:
            evidence[col] = val
    return json.dumps(evidence)


print(len(EVIDENCE_COLUMNS))
print("TransactionDT" in EVIDENCE_COLUMNS)


for i in range(3):
    print(build_narrative(sampled_cases.iloc[i]))
    print()


historical_cases_df = pd.DataFrame({
       "source_transaction_id": sampled_cases["TransactionID"],
       "narrative": sampled_cases.apply(build_narrative, axis=1),
       "embedding_text": sampled_cases.apply(build_embedding_text, axis=1),
       "evidence": sampled_cases.apply(build_evidence, axis=1),
       "generation_method": "template",
   })

historical_cases_df.head()


overlap_check = historical_cases_df["source_transaction_id"].isin(flagged_ids).sum()
assert overlap_check == 0, f"LEAKAGE DETECTED: {overlap_check} rows overlap with flagged_transactions.csv"
print("Leakage check passed: zero overlap with flagged_transactions.csv")


output_path = DATA_DIR / "historical_cases.csv"
historical_cases_df.to_csv(output_path, index=False)
print(f"Saved {len(historical_cases_df)} rows to {output_path}")


df=pd.read_csv(DATA_DIR / "historical_cases.csv")


df.shape


df.info()

# Row where dist1 is NaN tests the branch we haven't seen exercised yet
no_dist = df[
    df["evidence"].str.contains('"dist1": null')
]
print("Case with missing dist1")
print(no_dist.iloc[0]["narrative"])
print()

# A few random ones for general variety
print("3 random cases")
for idx in random.sample(range(len(df)), 3):
    print(df.loc[idx, "narrative"])
    print()


print(df["narrative"].iloc[0])

