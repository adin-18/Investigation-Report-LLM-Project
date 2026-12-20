"""
evaluation/ragas_evaluation.py

RAGAS evaluation of the stored investigation reports.

Scores every report in investigation_log (agentic and baseline) with three
reference-free RAGAS metrics: faithfulness, answer relevancy and context
precision. The context for each report is the transaction's own evidence
plus the retrieved historical cases, identical for both pipelines. The
judge model is Llama 3.1 8B via Ollama, with all-MiniLM-L6-v2 embeddings.

Results are appended to evaluation/results/ragas_evaluation.csv after each
report, so the run can be stopped and resumed; already-scored reports are
skipped and failed ones are retried up to a set limit.

Requires ragas 0.2.x (see requirements.txt).

Run as follows:
    python evaluation/ragas_evaluation.py                 # score all remaining
    python evaluation/ragas_evaluation.py --limit 5       # score at most 5 this run
    python evaluation/ragas_evaluation.py --summary-only  # print means and medians only
"""
import sys
import json
import csv
import statistics
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Workaround: ragas 0.2.15 imports ChatVertexAI at load time even though it
# is never used here, and some langchain_community versions lack that module.
# A harmless stand-in is registered before ragas is imported.
_fake_vertexai_module = types.ModuleType("langchain_community.chat_models.vertexai")


class _DummyChatVertexAI:
    pass

_fake_vertexai_module.ChatVertexAI = _DummyChatVertexAI
sys.modules["langchain_community.chat_models.vertexai"] = _fake_vertexai_module
# end workaround 

import pandas as pd
from sqlalchemy import text

from utils.db import get_engine
from utils.logging_config import get_logger

logger = get_logger(__name__)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
MODEL_NAME = "llama3.1:8b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

import re


def strip_composed_wrapper(report_text: str) -> str:
    """
    compose_final_output() (agents/investigation_agent.py) wraps Pass 2's
    actual narrative with Python-composed framing (the "flagged for
    investigation" opening sentence, the retrieved-case-count sentence)
    and an "[Internal QA]" footer (validation counts, verdict label).
    None of this is LLM-generated narrative: it's metadata Python added
    around it, and feeding it to RAGAS's Faithfulness metric caused every
    agentic report to return NaN (confirmed via raw CSV inspection: nan for
    all agentic rows, real values for all baseline rows, which have no such
    wrapper). RAGAS should only ever see the actual generated narrative.
    """
    text = report_text

    # Strip the opening "flagged for investigation" framing sentence, if present
    text = re.sub(
        r"^This transaction was flagged for investigation by the fraud-detection model.*?not a determination of guilt\.\s*",
        "", text, flags=re.DOTALL,
    )

    # Strip everything from the "[Internal QA...]" footer onward
    text = re.split(r"\[Internal QA", text)[0]

    # Strip the "N similar historical fraud case(s) were retrieved..." sentence
    text = re.sub(
        r"\n*\d+ similar historical fraud case\(s\) were retrieved.*?this investigation\.\s*",
        "", text, flags=re.DOTALL,
    )

    return text.strip()


def fetch_evaluation_rows():
    """
    One row per (transaction, pipeline_type). Context now includes BOTH
    the transaction's own evidence summary (the same evidence block the
    Investigation Agent's Pass 1 prompt was built from see
    agents.investigation_agent.format_evidence()) and the retrieved
    historical case narratives.

    Faithfulness previously checked claims only against the retrieved
    cases. But agentic reports legitimately draw on BOTH sources e.g.
    "Transaction ID: 3373868 was for an amount of $97.00" is a fact about
    THIS transaction, never expected to appear in a different historical
    case's narrative. Scoring against retrieved-context-only penalised
    entirely correct, transaction-specific claims as "unfaithful" (see
    transaction 3373868, faithfulness=0.0 despite 4/4 Validator-verified
    claims). Adding the transaction's own evidence into the context
    closes that scope gap.

    Both pipeline_types share the same retrieved_case_ids and the same
    underlying transaction evidence per transaction, so
    context is still identical between agentic and baseline for the same
    transaction this change doesn't affect that guarantee.
    """
    from agents.investigation_agent import format_evidence

    engine = get_engine()
    with engine.connect() as conn:
        log_rows = conn.execute(text("""
            SELECT il.transaction_id, il.pipeline_type, il.retrieved_case_ids,
                   il.report_text, ff.evidence
            FROM investigation_log il
            JOIN fraud_flags ff ON ff.transaction_id = il.transaction_id
            ORDER BY il.transaction_id, il.pipeline_type
        """)).fetchall()

        case_rows = conn.execute(text("""
            SELECT source_transaction_id, narrative FROM historical_cases
        """)).fetchall()
    narrative_lookup = {row.source_transaction_id: row.narrative for row in case_rows}

    eval_rows = []
    for row in log_rows:
        case_ids = json.loads(row.retrieved_case_ids)
        contexts = []

        # The transaction's own evidence, formatted exactly as Pass 1 saw
        # it a legitimate source for the report's claims, and must be
        # included or RAGAS penalises correct, transaction-specific facts
        # as unfaithful (see docstring above).
        own_evidence = json.loads(row.evidence) if isinstance(row.evidence, str) else row.evidence
        evidence_text = format_evidence(own_evidence)
        if evidence_text.strip():
            contexts.append(evidence_text)

        for cid in case_ids:
            cid_int = int(cid) if str(cid).isdigit() else cid
            narrative = narrative_lookup.get(cid_int)
            if narrative:
                contexts.append(narrative)

        raw_report = row.report_text
        cleaned_report = strip_composed_wrapper(raw_report) if row.pipeline_type == "agentic" else raw_report

        eval_rows.append({
            "transaction_id": row.transaction_id,
            "pipeline_type": row.pipeline_type,
            "question": f"Investigate transaction {row.transaction_id} for indicators of fraud.",
            "contexts": contexts,
            "answer": cleaned_report,
        })
    return eval_rows


MAX_RETRY_ATTEMPTS = 2  # after this many failed attempts, stop retrying and log it as a known limitation


def load_already_scored():
    """
    Returns a set of (transaction_id, pipeline_type) that should be SKIPPED
    this run, either because they're completely scored (all metrics
    non-null), or because they've already failed MAX_RETRY_ATTEMPTS times
    and are being treated as a documented limitation rather than retried
    forever. A row with a NaN metric that hasn't hit the retry cap yet is
    NOT included here, so it gets retried.
    """
    csv_path = RESULTS_DIR / "ragas_evaluation.csv"
    if not csv_path.exists():
        return set()
    migrate_csv_schema()
    df = _safe_read_csv(csv_path)
    metric_cols = [c for c in df.columns if c not in ("transaction_id", "pipeline_type", "attempts")]

    skip_set = set()
    for _, row in df.iterrows():
        key = (row["transaction_id"], row["pipeline_type"])
        is_complete = not row[metric_cols].isna().any()
        attempts = row.get("attempts", 1)
        if is_complete:
            skip_set.add(key)
        elif attempts >= MAX_RETRY_ATTEMPTS:
            skip_set.add(key)
            print(f"  NOTE: transaction_id={row['transaction_id']} ({row['pipeline_type']}) "
                  f"failed {attempts} times, giving up, treating as a documented limitation "
                  f"rather than retrying further.")
    return skip_set


def _safe_read_csv(csv_path):
    """
    Reads the results CSV defensively if a previous run was interrupted
    mid-write and left a malformed row behind (different column count than
    the rest of the file), skip that one bad row with a warning instead of
    letting the entire file become unreadable, which happened once already
    during development.
    """
    try:
        return pd.read_csv(csv_path)
    except pd.errors.ParserError as e:
        print(f"  WARNING: malformed row(s) found in {csv_path.name}, skipping them: {e}")
        return pd.read_csv(csv_path, engine="python", on_bad_lines="warn")


def migrate_csv_schema():
    """
    One-time fix: if the results CSV was written before the 'attempts'
    column existed, its existing rows have fewer fields than new rows will.
    This backfills 'attempts'=1 (they succeeded or failed on a single past
    attempt, before retry-tracking existed) for any row missing it, and
    rewrites the file with a consistent schema before any further
    read/append happens.
    """
    csv_path = RESULTS_DIR / "ragas_evaluation.csv"
    if not csv_path.exists():
        return
    df = _safe_read_csv(csv_path)
    if "attempts" not in df.columns:
        df["attempts"] = 1
    df.to_csv(csv_path, index=False)


def append_result_to_csv(result_row: dict):
    """
    Appends one row immediately, so progress is never lost even if the
    script is stopped or crashes mid-run. If a stale row already exists for
    this transaction_id+pipeline_type, its attempt count is carried
    forward and incremented, then the old row is removed before the new
    one is added so a successful retry replaces the old failed row
    rather than duplicating it, and MAX_RETRY_ATTEMPTS can be enforced
    across separate script runs.
    """
    csv_path = RESULTS_DIR / "ragas_evaluation.csv"
    RESULTS_DIR.mkdir(exist_ok=True)
    migrate_csv_schema()

    previous_attempts = 0
    if csv_path.exists():
        df = _safe_read_csv(csv_path)
        mask = (df["transaction_id"] == result_row["transaction_id"]) & \
               (df["pipeline_type"] == result_row["pipeline_type"])
        if mask.any():
            previous_attempts = int(df.loc[mask, "attempts"].iloc[0]) if "attempts" in df.columns else 1
            df = df[~mask]
            df.to_csv(csv_path, index=False)

    result_row["attempts"] = previous_attempts + 1

    file_exists = csv_path.exists()
    fieldnames = list(result_row.keys())
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result_row)


def run_ragas_evaluation(eval_rows, limit=None):
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import faithfulness, answer_relevancy, LLMContextPrecisionWithoutReference
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig
    from langchain_ollama import ChatOllama
    from langchain_huggingface import HuggingFaceEmbeddings
    from datasets import Dataset

    logger.info(f"Configuring RAGAS with judge model {MODEL_NAME} and embeddings {EMBEDDING_MODEL}...")
    judge_llm = LangchainLLMWrapper(ChatOllama(model=MODEL_NAME, temperature=0.0))
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=f"sentence-transformers/{EMBEDDING_MODEL}"))

    # RAGAS defaults to running many jobs concurrently, assuming a cloud API
    # that can handle real parallelism. A local Ollama instance processes
    # one request at a time regardless of how many are submitted at once 
    # observed directly (successful HTTP 200s spaced ~20s apart), meaning
    # most concurrently-submitted jobs were queuing behind Ollama and
    # hitting RAGAS's own per-job timeout before ever being processed.
    run_config = RunConfig(timeout=900, max_workers=1)

    context_precision_metric = LLMContextPrecisionWithoutReference(llm=judge_llm)

    already_scored = load_already_scored()
    logger.info(f"{len(already_scored)} reports already scored in a previous run will be skipped.")

    remaining = [
        r for r in eval_rows
        if (r["transaction_id"], r["pipeline_type"]) not in already_scored
    ]
    if limit is not None:
        remaining = remaining[:limit]

    if not remaining:
        logger.info("Nothing left to score all reports already have results.")
        return

    logger.info(f"Scoring {len(remaining)} report(s) this run "
                f"({'no limit, full remaining set' if limit is None else f'limit={limit}'}).")

    known_id_cols = {"transaction_id", "pipeline_type", "user_input", "question",
                      "retrieved_contexts", "contexts", "response", "answer"}

    for i, row in enumerate(remaining, 1):
        logger.info(f"[{i}/{len(remaining)}] Scoring transaction_id={row['transaction_id']} "
                    f"({row['pipeline_type']})...")

        dataset = Dataset.from_list([{
            "question": row["question"],
            "contexts": row["contexts"],
            "answer": row["answer"],
        }])

        result = ragas_evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision_metric],
            llm=judge_llm,
            embeddings=embeddings,
            run_config=run_config,
        )

        result_df = result.to_pandas()
        metric_cols = [c for c in result_df.columns if c not in known_id_cols]
        first_row = result_df.iloc[0]

        result_row = {"transaction_id": row["transaction_id"], "pipeline_type": row["pipeline_type"]}
        for metric in metric_cols:
            result_row[metric] = first_row.get(metric)

        append_result_to_csv(result_row)
        logger.info(f"  Saved: {result_row}")

    logger.info(
        "This run's batch is complete. If reports remain unscored, "
        "just re-run this same script again already-scored reports "
        "are skipped automatically."
    )


def print_summary():
    """Reads the accumulated results CSV and prints mean/median per metric,
    per pipeline_type can be re-run any time, independent of scoring."""
    csv_path = RESULTS_DIR / "ragas_evaluation.csv"
    if not csv_path.exists():
        print("No results yet run the scoring step first.")
        return

    df = _safe_read_csv(csv_path)
    
    print("RAGAS RESULTS")

    metric_cols = [c for c in df.columns if c not in ("transaction_id", "pipeline_type", "attempts")]

    for pipeline_type in ["agentic", "baseline"]:
        subset = df[df["pipeline_type"] == pipeline_type]
        if subset.empty:
            continue
        print(f"\n {pipeline_type.upper()} (n={len(subset)}) ")
        for metric in metric_cols:
            values = subset[metric].dropna().tolist()
            if values:
                print(f"  {metric}: mean={round(statistics.mean(values), 3)}, "
                      f"median={round(statistics.median(values), 3)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAGAS evaluation, resumable and batchable.")
    parser.add_argument("--limit", type=int, default=None,
                         help="Score at most this many NEW reports this run (default: all remaining).")
    parser.add_argument("--summary-only", action="store_true",
                         help="Just print/refresh the summary from existing results, without scoring more.")
    args = parser.parse_args()

    if args.summary_only:
        print_summary()
    else:
        eval_rows = fetch_evaluation_rows()
        logger.info(f"Loaded {len(eval_rows)} evaluation rows (both pipeline_types).")
        run_ragas_evaluation(eval_rows, limit=args.limit)
        print_summary()