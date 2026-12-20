"""
run_pipeline.py
Pipeline orchestrator.

Runs the agentic pipeline (Retrieval, Investigation Pass 1, Validator,
Investigation Pass 2) alongside the single-prompt Baseline for each chosen
transaction. Retrieval is called once per transaction and its result is
given to both systems, so any quality difference cannot come from different
retrieved evidence. Both reports are written to investigation_log.

Transactions to process are chosen in one of three ways:
    --transaction-id 3260871[,3336129,...]   explicit ID(s)
    --n 20 --order probability|random        a count-based sample
    --recent-hours 24 / --recent-days 3      a simulated recency window
        (anchored to the latest TransactionDT in the dataset, not a real
        timestamp; see get_transactions_to_process())

By default a transaction that already has a report for a pipeline type is
skipped; pass --force to overwrite it.

Run examples:
    python run_pipeline.py --transaction-id 3260871
    python run_pipeline.py --n 20 --order probability
    python run_pipeline.py --n 5 --order random --force
    python run_pipeline.py --recent-hours 24
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlalchemy import text

from utils.db import get_engine
from utils.logging_config import get_logger
from agents.retrieval_agent import retrieve_similar_cases
from agents.investigation_agent import (
    run_investigation_pass1,
    run_investigation_pass2,
    build_user_prompt,
    build_pass2_prompt,
    compose_final_output,
    MODEL_NAME,
)
from agents.validator_agent import validate_claims, get_validated_claim_strings
from agents.baseline_agent import run_baseline_investigation, build_baseline_prompt

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Transaction selection
# ---------------------------------------------------------------------------

def get_transactions_to_process(args) -> list:
    """
    Returns a list of (transaction_id, fraud_probability, evidence) rows
    per the requested selection mode.

    IMPORTANT CAVEAT on --recent-hours/--recent-days:
    TransactionDT in this dataset is an undocumented relative time delta,
    not a real timestamp: there is no genuine "now". This mode is a
    simulation, anchored to the maximum TransactionDT value present in the
    dataset, included for demonstration purposes only. It does not
    represent real-time or live processing.
    """
    engine = get_engine()

    if args.transaction_id:
        ids = [int(x.strip()) for x in args.transaction_id.split(",")]
        placeholders = ", ".join(str(i) for i in ids)
        query = f"""
            SELECT transaction_id, fraud_probability, evidence
            FROM fraud_flags
            WHERE transaction_id IN ({placeholders})
        """
        with engine.connect() as conn:
            rows = conn.execute(text(query)).fetchall()
        return rows

    if args.recent_hours or args.recent_days:
        window_seconds = (args.recent_hours or 0) * 3600 + (args.recent_days or 0) * 86400
        with engine.connect() as conn:
            max_dt = conn.execute(text(
                "SELECT MAX(CAST(JSON_EXTRACT(evidence, '$.TransactionDT') AS UNSIGNED)) FROM fraud_flags"
            )).scalar()
            rows = conn.execute(text("""
                SELECT transaction_id, fraud_probability, evidence
                FROM fraud_flags
                WHERE CAST(JSON_EXTRACT(evidence, '$.TransactionDT') AS UNSIGNED) >= :cutoff
                ORDER BY fraud_probability DESC
            """), {"cutoff": max_dt - window_seconds}).fetchall()
        logger.info(
            f"Simulated recency window: {len(rows)} transactions within "
            f"{window_seconds}s of the dataset's max TransactionDT (NOT real time)."
        )
        return rows

    n = args.n or 20
    order_clause = "ORDER BY fraud_probability DESC" if args.order == "probability" else "ORDER BY RAND()"
    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT transaction_id, fraud_probability, evidence
            FROM fraud_flags
            {order_clause}
            LIMIT {n}
        """)).fetchall()
    return rows


# ---------------------------------------------------------------------------
# Logging to investigation_log
# ---------------------------------------------------------------------------

def already_logged(transaction_id, pipeline_type) -> bool:
    engine = get_engine()
    with engine.connect() as conn:
        count = conn.execute(text("""
            SELECT COUNT(*) FROM investigation_log
            WHERE transaction_id = :tid AND pipeline_type = :ptype
        """), {"tid": transaction_id, "ptype": pipeline_type}).scalar()
    return count > 0


def log_investigation(transaction_id, pipeline_type, retrieved_case_ids, prompt_text, report_text, latency_ms):
    engine = get_engine()
    with engine.begin() as conn:
        # Delete any existing row for this transaction_id+pipeline_type first --
        # without this, --force (which skips the already_logged() check) would
        # INSERT a second row alongside the old one rather than genuinely
        # overwriting it, leaving stale duplicate rows in investigation_log.
        conn.execute(text("""
            DELETE FROM investigation_log
            WHERE transaction_id = :tid AND pipeline_type = :ptype
        """), {"tid": transaction_id, "ptype": pipeline_type})

        conn.execute(text("""
            INSERT INTO investigation_log
                (transaction_id, pipeline_type, retrieved_case_ids, prompt_text, report_text, model_name, latency_ms)
            VALUES
                (:tid, :ptype, :case_ids, :prompt, :report, :model, :latency)
        """), {
            "tid": transaction_id,
            "ptype": pipeline_type,
            "case_ids": json.dumps(retrieved_case_ids),
            "prompt": prompt_text,
            "report": report_text,
            "model": MODEL_NAME,
            "latency": latency_ms,
        })


# ---------------------------------------------------------------------------
# Per-transaction processing
# ---------------------------------------------------------------------------

def process_transaction(transaction_id, fraud_probability, evidence_json, force=False):
    logger.info(f"=== Processing transaction_id={transaction_id} ===")

    # Shared retrieval: called once and used by both systems
    retrieval_start = time.perf_counter()
    retrieved = retrieve_similar_cases(evidence_json, top_k=5)
    retrieval_latency = time.perf_counter() - retrieval_start
    retrieved_narratives = [c["narrative"] for c in retrieved]
    retrieved_case_ids = [c["case_id"] for c in retrieved]

    # --- Agentic pipeline ---
    if force or not already_logged(transaction_id, "agentic"):
        agentic_start = time.perf_counter()

        pass1_output, _ = run_investigation_pass1(
            transaction_id, fraud_probability, evidence_json, retrieved_cases=retrieved_narratives
        )
        result = validate_claims(pass1_output, evidence_json)
        validated_claims = get_validated_claim_strings(result)
        final_report = run_investigation_pass2(transaction_id, validated_claims)
        final_output = compose_final_output(
            final_report, retrieved_narratives, result, fraud_probability=fraud_probability
        )

        agentic_latency_ms = int((time.perf_counter() - agentic_start + retrieval_latency) * 1000)

        # Log ALL THREE prompts the agentic pipeline actually sent (Pass 1,
        # Validator Stage 2, Pass 2), not just Pass 2's, logging only
        # Pass 2's prompt previously made the agentic pipeline's token/cost
        # estimate look smaller than the baseline's despite taking ~3.5x
        # longer, since 2 of its 3 LLM calls were never counted.
        pass1_prompt = build_user_prompt(transaction_id, fraud_probability,
                                          json.loads(evidence_json), retrieved_narratives)
        stage2_claims_block = "\n".join(f"- {c}" for c in validated_claims)
        pass2_prompt = build_pass2_prompt(transaction_id, validated_claims)
        combined_prompt_text = (
            f"[PASS 1 PROMPT]\n{pass1_prompt}\n\n"
            f"[VALIDATOR STAGE 2 INPUT]\n{stage2_claims_block}\n\n"
            f"[PASS 2 PROMPT]\n{pass2_prompt}"
        )

        log_investigation(
            transaction_id, "agentic", retrieved_case_ids,
            combined_prompt_text,
            final_output, agentic_latency_ms,
        )
        logger.info(
            f"Agentic pipeline logged for transaction_id={transaction_id} "
            f"({agentic_latency_ms}ms, verdict={result['summary']['verdict']})"
        )
        
        print(f"AGENTIC REPORT: transaction_id={transaction_id}")
        print(final_output)
    else:
        logger.info(f"Agentic result already logged for transaction_id={transaction_id}, skipping (use --force to overwrite)")

    # --- Baseline, reusing the SAME retrieved evidence ---
    if force or not already_logged(transaction_id, "baseline"):
        baseline_result = run_baseline_investigation(
            transaction_id, fraud_probability, evidence_json, retrieved_cases=retrieved_narratives
        )
        baseline_latency_ms = int((baseline_result["latency_seconds"] + retrieval_latency) * 1000)

        log_investigation(
            transaction_id, "baseline", retrieved_case_ids,
            build_baseline_prompt(transaction_id, fraud_probability, json.loads(evidence_json), retrieved_narratives),
            baseline_result["report"], baseline_latency_ms,
        )
        logger.info(f"Baseline logged for transaction_id={transaction_id} ({baseline_latency_ms}ms)")
        
        print(f"BASELINE REPORT: transaction_id={transaction_id}")
        print(baseline_result["report"])
    else:
        logger.info(f"Baseline result already logged for transaction_id={transaction_id}, skipping (use --force to overwrite)")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run the fraud investigation pipeline (agentic + baseline).")
    parser.add_argument("--transaction-id", type=str, help="Comma-separated transaction ID(s)")
    parser.add_argument("--n", type=int, help="Number of transactions to sample")
    parser.add_argument("--order", choices=["probability", "random"], default="probability", help="Sample ordering (with --n)")
    parser.add_argument("--recent-hours", type=int, help="Simulated recency window in hours (see caveat in docstring)")
    parser.add_argument("--recent-days", type=int, help="Simulated recency window in days (see caveat in docstring)")
    parser.add_argument("--force", action="store_true", help="Reprocess even if already logged")
    args = parser.parse_args()

    transactions = get_transactions_to_process(args)
    logger.info(f"Processing {len(transactions)} transaction(s)...")

    for row in transactions:
        transaction_id, fraud_probability, evidence_json = row
        process_transaction(transaction_id, fraud_probability, evidence_json, force=args.force)

    logger.info("Pipeline run complete.")


if __name__ == "__main__":
    main()