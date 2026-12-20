"""
evaluation/wilcoxon_faithfulness.py
Statistical comparison of RAGAS faithfulness, agentic vs baseline.

Runs a paired Wilcoxon signed-rank test on the 20 paired transactions and
reports the mean difference with a bootstrap 95% confidence interval
(10,000 resamples, fixed seed), Cohen's d and the win counts. A
non-parametric test is used because faithfulness scores are bounded and
not assumed to be normally distributed.

Reads evaluation/results/ragas_evaluation.csv, so RAGAS scoring must be
complete for all 40 reports first. No database or model is needed.

"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CSV_PATH = Path(__file__).resolve().parent / "results" / "ragas_evaluation.csv"
N_BOOTSTRAP = 10_000
RANDOM_SEED = 42  # fixed for reproducibility rerunning this script gives identical CI bounds


def load_paired_faithfulness(csv_path: Path) -> pd.DataFrame:
    """
    Pivots the long-format RAGAS results CSV (one row per transaction x
    pipeline_type) into a wide, paired format (one row per transaction,
    agentic + baseline faithfulness as separate columns). Drops any
    transaction missing either pipeline_type's score, and reports how
    many were dropped Wilcoxon requires complete pairs.
    """
    df = pd.read_csv(csv_path)
    wide = df.pivot(index="transaction_id", columns="pipeline_type", values="faithfulness")

    n_total = len(wide)
    wide = wide.dropna(subset=["agentic", "baseline"])
    n_complete = len(wide)
    if n_complete < n_total:
        print(f"WARNING: dropped {n_total - n_complete} transaction(s) with an incomplete pair "
              f"(missing agentic or baseline Faithfulness) -- check these separately before "
              f"treating this as your full sample.")

    return wide


def bootstrap_ci_on_mean_diff(diff: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(diff, size=n, replace=True)
        boot_means[i] = sample.mean()
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return ci_low, ci_high


def cohens_d_paired(diff: np.ndarray) -> float:
    return diff.mean() / diff.std(ddof=1)


def main():
    wide = load_paired_faithfulness(CSV_PATH)
    agentic = wide["agentic"].to_numpy()
    baseline = wide["baseline"].to_numpy()
    diff = agentic - baseline
    n = len(diff)

    stat, p_value = wilcoxon(agentic, baseline)
    ci_low, ci_high = bootstrap_ci_on_mean_diff(diff)
    d = cohens_d_paired(diff)

    n_agentic_wins = int((diff > 0).sum())
    n_baseline_wins = int((diff < 0).sum())
    n_ties = int((diff == 0).sum())

    print("WILCOXON SIGNED-RANK TEST ON RAGAS FAITHFULNESS")
    print("(agentic vs. baseline, paired by transaction_id)")
    print(f"N pairs:                    {n}")
    print(f"Agentic Faithfulness mean:  {agentic.mean():.4f}")
    print(f"Baseline Faithfulness mean: {baseline.mean():.4f}")
    print(f"Mean difference (A - B):    {diff.mean():.4f}")
    print(f"Cohen's d (paired):         {d:.3f}")
    print(f"Wilcoxon statistic:         {stat:.4f}")
    print(f"Wilcoxon p-value:           {p_value:.6f}")
    print(f"Bootstrap 95% CI on diff:   [{ci_low:.4f}, {ci_high:.4f}]  ({N_BOOTSTRAP} resamples, seed={RANDOM_SEED})")
    print(f"Wins, agentic: {n_agentic_wins}, baseline: {n_baseline_wins}, ties: {n_ties}")

    if p_value < 0.05:
        print("Result: statistically significant at alpha=0.05.")
    else:
        print("Result: NOT statistically significant at alpha=0.05.")


if __name__ == "__main__":
    main()