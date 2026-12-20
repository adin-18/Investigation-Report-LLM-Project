"""
evaluation/load_ragas_results_to_mysql.py

Loads the RAGAS scores from evaluation/results/ragas_evaluation.csv into
the ragas_evaluation_results MySQL table (apply migration 006 first).

Each row replaces any existing row for the same transaction_id and
pipeline_type, so the loader can be re-run safely without creating
duplicates.

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sqlalchemy import text

from utils.db import get_engine
from utils.logging_config import get_logger

logger = get_logger(__name__)

CSV_PATH = Path(__file__).resolve().parent / "results" / "ragas_evaluation.csv"


def load_csv_to_mysql():
    if not CSV_PATH.exists():
        logger.error(f"CSV not found at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    logger.info(f"Loaded {len(df)} rows from {CSV_PATH.name}")

    engine = get_engine()
    inserted, updated = 0, 0

    with engine.begin() as conn:
        for _, row in df.iterrows():
            existing = conn.execute(
                text("""
                    SELECT 1 FROM ragas_evaluation_results
                    WHERE transaction_id = :tid AND pipeline_type = :ptype
                """),
                {"tid": int(row["transaction_id"]), "ptype": row["pipeline_type"]},
            ).fetchone()

            conn.execute(
                text("""
                    DELETE FROM ragas_evaluation_results
                    WHERE transaction_id = :tid AND pipeline_type = :ptype
                """),
                {"tid": int(row["transaction_id"]), "ptype": row["pipeline_type"]},
            )

            conn.execute(
                text("""
                    INSERT INTO ragas_evaluation_results
                        (transaction_id, pipeline_type, faithfulness,
                         answer_relevancy, llm_context_precision_without_reference, attempts)
                    VALUES
                        (:tid, :ptype, :faith, :rel, :prec, :attempts)
                """),
                {
                    "tid": int(row["transaction_id"]),
                    "ptype": row["pipeline_type"],
                    "faith": None if pd.isna(row["faithfulness"]) else float(row["faithfulness"]),
                    "rel": None if pd.isna(row["answer_relevancy"]) else float(row["answer_relevancy"]),
                    "prec": None if pd.isna(row["llm_context_precision_without_reference"]) else float(row["llm_context_precision_without_reference"]),
                    "attempts": int(row["attempts"]),
                },
            )

            if existing:
                updated += 1
            else:
                inserted += 1

    logger.info(f"Done: {inserted} new rows inserted, {updated} existing rows refreshed.")


if __name__ == "__main__":
    load_csv_to_mysql()