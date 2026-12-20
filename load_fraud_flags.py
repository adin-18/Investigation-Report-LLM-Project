"""
load_fraud_flags.py

Loads data/processed/flagged_transactions.csv into the fraud_flags MySQL table.

"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import os

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "flagged_transactions.csv"

# These map directly to real fraud_flags columns; everything else in the
# CSV goes into the JSON 'evidence' blob.
REAL_COLUMNS = {
    "TransactionID": "transaction_id",
    "actual_fraud": "actual_fraud",
    "predicted_fraud": "predicted_fraud",
    "fraud_probability": "fraud_probability",
    "duplicate_evidence_flag": "duplicate_evidence_flag",
    "high_confidence_tier": "high_confidence_tier",
    "moderate_recall_tier": "moderate_recall_tier",
    "extended_tier": "extended_tier",
}


def get_engine():
    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "3306")
    user = os.environ.get("DB_USER", "root")
    password = os.environ.get("DB_PASSWORD")
    db_name = os.environ.get("DB_NAME", "fraud_investigation")

    if not password:
        raise RuntimeError("DB_PASSWORD not set: check your .env file")

    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}"
    return create_engine(url)


def build_evidence_json(row, evidence_columns) -> str:
    """Same NaN-safe pattern used for historical_cases: explicit nulls,
    never fabricated defaults like -999."""
    evidence = {}
    for col in evidence_columns:
        val = row.get(col)
        if pd.isna(val):
            evidence[col] = None
        elif isinstance(val, (np.integer,)):
            evidence[col] = int(val)
        elif isinstance(val, (np.floating,)):
            evidence[col] = float(val)
        elif isinstance(val, (np.bool_,)):
            evidence[col] = bool(val)
        else:
            evidence[col] = val
    return json.dumps(evidence)


def load_fraud_flags():
    logger.info(f"Reading {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    logger.info(f"Loaded {len(df)} rows from CSV")

    missing = set(REAL_COLUMNS.keys()) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")

    # Explicit 67-feature list (38 numeric + 29 categorical), matching the
    # documented final feature set from Notebook 01/02 exactly, NOT a
    # catch-all "everything else" exclusion. This deliberately drops
    # TransactionDT (a raw timestamp, never part of the approved feature set)
    # even though it's present in the CSV.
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
    evidence_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    missing_evidence_cols = [c for c in evidence_columns if c not in df.columns]
    if missing_evidence_cols:
        raise ValueError(f"CSV is missing expected evidence columns: {missing_evidence_cols}")

    logger.info(f"Evidence columns ({len(evidence_columns)}): should be 67")

    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM fraud_flags"))
        logger.info("Cleared existing fraud_flags rows")

        inserted = 0
        for _, row in df.iterrows():
            evidence_json = build_evidence_json(row, evidence_columns)

            conn.execute(
                text("""
                    INSERT INTO fraud_flags
                        (transaction_id, actual_fraud, predicted_fraud, fraud_probability,
                         duplicate_evidence_flag, high_confidence_tier, moderate_recall_tier,
                         extended_tier, evidence)
                    VALUES
                        (:transaction_id, :actual_fraud, :predicted_fraud, :fraud_probability,
                         :duplicate_evidence_flag, :high_confidence_tier, :moderate_recall_tier,
                         :extended_tier, :evidence)
                """),
                {
                    "transaction_id": int(row["TransactionID"]),
                    "actual_fraud": int(row["actual_fraud"]),
                    "predicted_fraud": int(row["predicted_fraud"]),
                    "fraud_probability": float(row["fraud_probability"]),
                    "duplicate_evidence_flag": bool(row["duplicate_evidence_flag"]),
                    "high_confidence_tier": bool(row["high_confidence_tier"]),
                    "moderate_recall_tier": bool(row["moderate_recall_tier"]),
                    "extended_tier": bool(row["extended_tier"]),
                    "evidence": evidence_json,
                },
            )
            inserted += 1
            if inserted % 5000 == 0:
                logger.info(f"Inserted {inserted}/{len(df)} rows...")

    logger.info(f"Done. Inserted {inserted} rows into fraud_flags.")


if __name__ == "__main__":
    load_fraud_flags()