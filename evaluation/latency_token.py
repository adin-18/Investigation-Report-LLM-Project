"""
Latency and token analysis.

Compares the agentic and baseline pipelines on time per report and token
usage. Latency comes from investigation_log.latency_ms. Input and output
tokens are counted with the Llama 3.1 tokenizer on prompt_text and
report_text. Prints the per-pipeline means and writes
evaluation/results/latency_token_summary.csv.

The Llama 3.1 tokenizer is gated on Hugging Face: accept the model licence
and log in (huggingface-cli login) before running.

"""
import sys
import csv
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text
from transformers import AutoTokenizer

from utils.db import get_engine

RESULTS_DIR = Path(__file__).resolve().parent / "results"
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")


def count_tokens(text_value: str) -> int:
    return len(tokenizer.encode(text_value or "", add_special_tokens=False))


def analyze():
    with get_engine().connect() as conn:
        rows = conn.execute(text("""
            SELECT pipeline_type, prompt_text, report_text, latency_ms
            FROM investigation_log
        """)).fetchall()

    summary = {}
    for pipeline_type in ["agentic", "baseline"]:
        records = [r for r in rows if r.pipeline_type == pipeline_type]
        latencies = [r.latency_ms / 60000 for r in records]
        input_tokens = [count_tokens(r.prompt_text) for r in records]
        output_tokens = [count_tokens(r.report_text) for r in records]
        summary[pipeline_type] = {
            "n": len(records),
            "latency_mean_min": round(statistics.mean(latencies), 1),
            "latency_min_min": round(min(latencies), 1),
            "latency_max_min": round(max(latencies), 1),
            "input_tokens_mean": round(statistics.mean(input_tokens)),
            "output_tokens_mean": round(statistics.mean(output_tokens)),
            "total_tokens_mean": round(statistics.mean(input_tokens) + statistics.mean(output_tokens)),
        }
        print(pipeline_type, summary[pipeline_type])

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "latency_token_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pipeline_type"] + list(summary["agentic"].keys()))
        writer.writeheader()
        for pipeline_type, stats in summary.items():
            writer.writerow({"pipeline_type": pipeline_type, **stats})


if __name__ == "__main__":
    analyze()