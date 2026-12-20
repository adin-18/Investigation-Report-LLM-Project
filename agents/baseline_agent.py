"""
Baseline Agent.

A single-prompt comparator for the three-agent pipeline. It receives the
same flagged-transaction evidence and the same retrieved historical cases
as the agentic pipeline, and asks the same language model to write a short
investigation report in one step, with no separate summary, validation or
rewrite stages.

Comparing its reports with the agentic pipeline's isolates the effect of
splitting the work into specialised agents and verifying claims.

"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import ollama
from sqlalchemy import text

from utils.db import get_engine
from utils.logging_config import get_logger
from agents.investigation_agent import format_evidence, MODEL_NAME
from agents.retrieval_agent import retrieve_narratives_only

logger = get_logger(__name__)


def build_baseline_prompt(transaction_id, fraud_probability, evidence: dict, retrieved_cases: list) -> str:
    evidence_block = format_evidence(evidence)

    if retrieved_cases:
        case_lines = "\n".join(f"- {c}" for c in retrieved_cases)
        cases_block = f"\n\nSimilar historical fraud cases:\n{case_lines}"
    else:
        cases_block = "\n\n(No similar historical cases were retrieved.)"

    return f"""You are reviewing a transaction flagged for potential fraud.

Transaction ID: {transaction_id}
Model fraud probability: {fraud_probability}

Evidence:
{evidence_block}{cases_block}

Write a short fraud investigation report (3-4 sentences) summarizing this
transaction and explaining why it may be worth investigating, using the
evidence and similar cases above."""


def run_baseline_investigation(transaction_id, fraud_probability, evidence_json, retrieved_cases: list = None) -> dict:
    """
    Generate a baseline report for one flagged transaction.

    Returns a dictionary with:
        "report":               the report text
        "latency_seconds":      time taken for this call
        "retrieved_case_count": number of retrieved cases given to the model

    If retrieved_cases is not supplied, the function retrieves them itself,
    so the baseline and the agentic pipeline can query the same index with
    the same inputs.
    """
    start = time.perf_counter()

    evidence = json.loads(evidence_json)

    if retrieved_cases is None:
        retrieved_cases = retrieve_narratives_only(evidence_json)

    prompt = build_baseline_prompt(transaction_id, fraud_probability, evidence, retrieved_cases)

    logger.info(f"Sending baseline prompt for transaction_id={transaction_id} to {MODEL_NAME}...")
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2, "top_p": 0.9},
    )

    report_text = response["message"]["content"].strip()
    latency_seconds = time.perf_counter() - start

    logger.info(
        f"Baseline report generated for transaction_id={transaction_id} "
        f"({len(report_text)} chars, {latency_seconds:.2f}s)"
    )

    return {
        "report": report_text,
        "latency_seconds": round(latency_seconds, 3),
        "retrieved_case_count": len(retrieved_cases),
    }


def fetch_one_flagged_transaction():
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT transaction_id, fraud_probability, evidence
            FROM fraud_flags
            ORDER BY fraud_probability DESC
            LIMIT 1
        """)).fetchone()
    return row


if __name__ == "__main__":
    transaction_id, fraud_probability, evidence_json = fetch_one_flagged_transaction()

    result = run_baseline_investigation(transaction_id, fraud_probability, evidence_json)

    print("BASELINE REPORT:")
    print(result["report"])
    print(f"Retrieved cases used: {result['retrieved_case_count']}")
    print(f"Latency: {result['latency_seconds']}s")