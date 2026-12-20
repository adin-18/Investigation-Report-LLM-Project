"""
Flask web application for browsing investigation reports.

Reads reports already stored in investigation_log and displays them. It
does not run the pipeline or call any language model, so run
run_pipeline.py first for the transactions you want to browse.

Routes:
    /                        Case index: every transaction with a logged
                             report, sortable by fraud probability and
                             searchable by transaction ID.
    /case/<transaction_id>   The agentic and baseline reports for one
                             transaction, side by side.
    /case/random             Redirects to a random case, handy for demos.

"""

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, render_template, abort, redirect, url_for
from sqlalchemy import text

from utils.db import get_engine

app = Flask(__name__)


def strip_markdown(report_text: str) -> str:
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", report_text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


app.jinja_env.filters["strip_markdown"] = strip_markdown


def fetch_case_index():
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT
                ff.transaction_id,
                ff.fraud_probability,
                MAX(CASE WHEN il.pipeline_type = 'agentic' THEN 1 ELSE 0 END) AS has_agentic,
                MAX(CASE WHEN il.pipeline_type = 'baseline' THEN 1 ELSE 0 END) AS has_baseline
            FROM fraud_flags ff
            JOIN investigation_log il ON il.transaction_id = ff.transaction_id
            GROUP BY ff.transaction_id, ff.fraud_probability
            ORDER BY ff.fraud_probability DESC
        """)).fetchall()
    return rows


def fetch_case(transaction_id):
    engine = get_engine()
    with engine.connect() as conn:
        ff_row = conn.execute(text("""
            SELECT transaction_id, fraud_probability, evidence
            FROM fraud_flags WHERE transaction_id = :tid
        """), {"tid": transaction_id}).fetchone()

        if ff_row is None:
            return None

        log_rows = conn.execute(text("""
            SELECT pipeline_type, report_text, latency_ms, retrieved_case_ids, created_at
            FROM investigation_log
            WHERE transaction_id = :tid
            ORDER BY pipeline_type
        """), {"tid": transaction_id}).fetchall()

    evidence = json.loads(ff_row.evidence) if isinstance(ff_row.evidence, str) else ff_row.evidence
    reports = {row.pipeline_type: row for row in log_rows}

    return {
        "transaction_id": ff_row.transaction_id,
        "fraud_probability": ff_row.fraud_probability,
        "evidence": evidence,
        "reports": reports,
    }


@app.route("/")
def case_index():
    cases = fetch_case_index()
    return render_template("index.html", cases=cases)


@app.route("/case/<int:transaction_id>")
def case_file(transaction_id):
    case = fetch_case(transaction_id)
    if case is None:
        abort(404)
    return render_template("case.html", case=case)


@app.route("/case/random")
def random_case():
    cases = fetch_case_index()
    if not cases:
        abort(404)
    pick = random.choice(cases)
    return redirect(url_for("case_file", transaction_id=pick.transaction_id))


@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


if __name__ == "__main__":
    app.run(debug=True)