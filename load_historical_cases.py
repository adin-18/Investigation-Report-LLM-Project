"""
load_historical_cases.py

Loads data/processed/historical_cases.csv into the historical_cases MySQL table.
Now includes embedding_text (added via migration 005)

Run from the project root.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from sqlalchemy import text

from utils.db import get_engine
from utils.logging_config import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "historical_cases.csv"


def load_historical_cases():
    logger.info(f"Reading {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    logger.info(f"Loaded {len(df)} rows from CSV")

    required_cols = {"source_transaction_id", "narrative", "embedding_text", "evidence", "generation_method"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM historical_cases"))
        logger.info("Cleared existing historical_cases rows")

        inserted = 0
        for _, row in df.iterrows():
            conn.execute(
                text("""
                    INSERT INTO historical_cases
                        (source_transaction_id, narrative, embedding_text, evidence, generation_method)
                    VALUES
                        (:source_transaction_id, :narrative, :embedding_text, :evidence, :generation_method)
                """),
                {
                    "source_transaction_id": int(row["source_transaction_id"]),
                    "narrative": row["narrative"],
                    "embedding_text": row["embedding_text"],
                    "evidence": row["evidence"],
                    "generation_method": row["generation_method"],
                },
            )
            inserted += 1
            if inserted % 500 == 0:
                logger.info(f"Inserted {inserted}/{len(df)} rows...")

    logger.info(f"Done. Inserted {inserted} rows into historical_cases.")


if __name__ == "__main__":
    load_historical_cases()