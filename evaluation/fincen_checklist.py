"""
evaluation/fincen_checklist.py

FinCEN-informed completeness checklist.

Scores each stored investigation report (agentic and baseline) on whether
its narrative covers who, what, where, why and how, then compares the two
pipelines with a paired Wilcoxon signed-rank test and a bootstrap
confidence interval. The checks are keyword based and adapted to the
IEEE-CIS data, so this is a structural completeness screen, not a
compliance check. "When" is excluded because the dataset has no real
timestamp.

Reads report_text from investigation_log; no language model is called.
Writes evaluation/results/fincen_checklist.csv.

"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sqlalchemy import text as sql_text  # renamed from `text` to avoid
                                          # shadowing by local variables
                                          # named `text` in this module

from utils.db import get_engine
from utils.logging_config import get_logger

logger = get_logger(__name__)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_CSV = RESULTS_DIR / "fincen_checklist.csv"

ELEMENTS = ["who", "what", "where", "why", "how"]

# Concept-oriented screening patterns (bug-fixed, see module docstring)

WHO_PATTERNS = [
    r"\bpurchaser\b", r"\brecipient\b", r"\bcardholder\b", r"\bcustomer\b",
    r"\baccount holder\b", r"\bsubject\b",
]

WHAT_PATTERNS = [
    r"\btransaction\b", r"\bpurchase\b", r"\bpayment\b", r"\bamount\b",
    r"\bproduct\b", r"\bproduct category\b",
]

WHERE_PATTERNS = [
    r"\blocation\b", r"\baddress\b", r"\baddr1\b", r"\baddr2\b",
    r"\bcountry\b", r"\bjurisdiction\b", r"\bonline transaction\b", r"\bonline purchase\b",
]

# Language indicating an actual explanatory relationship. "associated
# with" deliberately excluded see module docstring, Bug 1.
WHY_REASON_PATTERNS = [
    r"\bbecause\b", r"\bdue to\b", r"\braises concern\b", r"\braises suspicions?\b",
    r"\bsuggests?\b", r"\bindicates?\b", r"\bconsistent with\b", r"\binconsistent with\b",
    r"\bmay indicate\b", r"\bmay suggest\b", r"\bpotential pattern\b",
    r"\bpattern of\b", r"\bunusual\b", r"\bsuspicious\b",
]

# Substantive evidence terms only. "transaction" and "amount"
# deliberately excluded  see module docstring, Bug 2.
WHY_EVIDENCE_PATTERNS = [
    r"\bproduct\b", r"\bcard\b", r"\bdevice\b", r"\bemail\b", r"\baddress\b",
    r"\bactivity indicator\b", r"\bhistorical\b", r"\bprevious\b",
    r"\bconfirmed fraudulent\b", r"\bfraudulent cases\b", r"\bsimilar cases\b",
]

# Method / modus operandi.
HOW_PATTERNS = [
    r"\bused\b.{0,80}\bdevice\b", r"\bused\b.{0,80}\bcard\b",
    r"\busing\b.{0,80}\bdevice\b", r"\busing\b.{0,80}\bcard\b",
    r"\bpattern of\b", r"\bpattern involving\b", r"\brepeated\b.{0,80}\bactivity\b",
    r"\bshares?\b.{0,80}\bpattern\b", r"\bassociated with\b.{0,80}\bprevious\b",
    r"\bconsistent with\b.{0,80}\bhistorical\b", r"\bsame\b.{0,80}\bdevice\b",
    r"\bsame\b.{0,80}\bemail\b", r"\bsame\b.{0,80}\bcard\b",
]

# Cleaning and matching

def clean_report(report_text: str, pipeline_type: str) -> str:
    """
    For agentic reports only: strips the Python-composed opening framing
    sentence, the "[Internal QA...]" footer, and the retrieved-case-count
    sentence that compose_final_output() always appends, regardless of
    what the LLM actually wrote. Without this, "why" and "how" would be
    scored partly on Python's fixed template text, not the model's own
    writing. Baseline reports have no such wrapper and are unchanged.
    """
    if pipeline_type != "agentic":
        return report_text.strip()

    cleaned = report_text
    cleaned = re.sub(
        r"^This transaction was flagged for investigation by the fraud-detection model"
        r".*?not a determination of guilt\.\s*",
        "", cleaned, flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.split(r"\[Internal QA", cleaned, maxsplit=1)[0]
    cleaned = re.sub(
        r"\n*\d+ similar historical fraud case\(s\) were retrieved.*?this investigation\.\s*",
        "", cleaned, flags=re.DOTALL | re.IGNORECASE,
    )
    return cleaned.strip()


def contains_any(text_block: str, patterns: list[str]) -> bool:
    return any(re.search(p, text_block, re.IGNORECASE) for p in patterns)


def sentence_split(text_block: str) -> list[str]:
    """Lightweight sentence splitter, sufficient for this heuristic assessment."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text_block) if s.strip()]


def why_screen(text_block: str) -> bool:
    """
    A sentence must contain BOTH a reason phrase AND a substantive
    evidence reference to count as satisfying "why" stating a fact
    alone, or a probability/percentage alone, is not sufficient.
    """
    for sentence in sentence_split(text_block):
        if contains_any(sentence, WHY_REASON_PATTERNS) and contains_any(sentence, WHY_EVIDENCE_PATTERNS):
            return True
    return False


def score_report(text_block: str) -> dict:
    result = {
        "who": contains_any(text_block, WHO_PATTERNS),
        "what": contains_any(text_block, WHAT_PATTERNS),
        "where": contains_any(text_block, WHERE_PATTERNS),
        "why": why_screen(text_block),
        "how": contains_any(text_block, HOW_PATTERNS),
    }
    result["total"] = sum(int(result[e]) for e in ELEMENTS)
    return result

# Data loading

def fetch_stored_reports():
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(sql_text("""
            SELECT transaction_id, pipeline_type, report_text
            FROM investigation_log
            ORDER BY transaction_id, pipeline_type
        """)).fetchall()
    return rows


def run_checklist() -> list[dict]:
    reports = fetch_stored_reports()
    logger.info(f"Scoring {len(reports)} stored report(s) against the FinCEN-informed checklist.")

    rows = []
    for r in reports:
        cleaned = clean_report(r.report_text, r.pipeline_type)
        scores = score_report(cleaned)
        rows.append({
            "transaction_id": r.transaction_id,
            "pipeline_type": r.pipeline_type,
            **{e: scores[e] for e in ELEMENTS},
            "fincen_total": scores["total"],
        })
    return rows

# Paired statistical comparison (on total elements present, 0-5)

def run_wilcoxon_on_total(rows: list[dict]):
    df = pd.DataFrame(rows)
    wide = df.pivot(index="transaction_id", columns="pipeline_type", values="fincen_total")
    wide = wide.dropna(subset=["agentic", "baseline"])
    if len(wide) < 2:
        return None

    agentic, baseline = wide["agentic"].to_numpy(), wide["baseline"].to_numpy()
    diff = agentic - baseline

    # Wilcoxon requires at least one non-zero difference; guard against
    # the degenerate all-tied case rather than letting scipy raise.
    if not (diff != 0).any():
        return {"n": len(diff), "agentic_mean": agentic.mean(), "baseline_mean": baseline.mean(),
                "mean_diff": 0.0, "p_value": float("nan"), "wilcoxon_stat": float("nan"),
                "ci_low": 0.0, "ci_high": 0.0, "wins_agentic": 0, "wins_baseline": 0}

    stat, p_value = wilcoxon(agentic, baseline)

    rng = np.random.default_rng(42)
    n_boot = 10_000
    boot_means = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)])
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n": len(diff), "agentic_mean": agentic.mean(), "baseline_mean": baseline.mean(),
        "mean_diff": diff.mean(), "wilcoxon_stat": stat, "p_value": p_value,
        "ci_low": ci_low, "ci_high": ci_high,
        "wins_agentic": int((diff > 0).sum()), "wins_baseline": int((diff < 0).sum()),
    }


# Output

def save_and_print(rows: list[dict]):
    RESULTS_DIR.mkdir(exist_ok=True)
    fieldnames = ["transaction_id", "pipeline_type"] + ELEMENTS + ["fincen_total"]
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Saved {len(rows)} rows to {RESULTS_CSV}")

    
    print("FINCEN-INFORMED STRUCTURAL COMPLETENESS ASSESSMENT")
    print("(concept-oriented checklist; see module docstring)")
    print("Elements scored: who, what, where, why, how; 'when' excluded (no genuine timestamp)")

    df = pd.DataFrame(rows)
    for pipeline_type in ["agentic", "baseline"]:
        subset = df[df["pipeline_type"] == pipeline_type]
        print(f"\n--- {pipeline_type.upper()} (n={len(subset)}) ---")
        for e in ELEMENTS:
            count = int(subset[e].sum())
            total = len(subset)
            print(f"  {e:<8}: {count}/{total} ({count/total*100:.0f}%)")
        print(f"  mean total: {subset['fincen_total'].mean():.2f} / {len(ELEMENTS)}")

    result = run_wilcoxon_on_total(rows)
    if result:
        
        print("Wilcoxon signed-rank test on total elements present (agentic vs. baseline)")
        print(f"  N pairs: {result['n']}")
        print(f"  Agentic mean:  {result['agentic_mean']:.3f}")
        print(f"  Baseline mean: {result['baseline_mean']:.3f}")
        print(f"  Mean diff:     {result['mean_diff']:.3f}")
        print(f"  Wilcoxon p:    {result['p_value']:.6f}")
        print(f"  Bootstrap 95% CI: [{result['ci_low']:.3f}, {result['ci_high']:.3f}]")
        print(f"  Wins, agentic: {result['wins_agentic']}, baseline: {result['wins_baseline']}")



if __name__ == "__main__":
    rows = run_checklist()
    save_and_print(rows)