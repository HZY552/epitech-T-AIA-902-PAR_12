"""Regenerate the training-time and reward-histogram figures from saved data.

These two plots are derived purely from artifacts already on disk, so they can
be refreshed without retraining anything:

    python -m src.benchmarking.plot_from_results [--output results]

Inputs:
    results/summary.json   -> wall-clock training time per agent
    results/raw_eval.json  -> per-episode evaluation rewards per agent

Outputs:
    results/training_time.png
    results/reward_histograms.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.benchmarking.visualizer import plot_reward_histograms, plot_training_time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    output_dir = Path(args.output)

    summary_path = output_dir / "summary.json"
    raw_path = output_dir / "raw_eval.json"

    if not summary_path.exists():
        print(f"[error] {summary_path} not found — run the benchmark first.", file=sys.stderr)
        return 1
    if not raw_path.exists():
        print(f"[error] {raw_path} not found — run the benchmark first.", file=sys.stderr)
        return 1

    summary_rows = json.loads(summary_path.read_text())
    train_times = {row["algorithm"]: row["wallclock_train_s"] for row in summary_rows}
    plot_training_time(train_times, str(output_dir / "training_time.png"))
    print(f"[saved] {output_dir / 'training_time.png'}")

    raw = json.loads(raw_path.read_text())
    eval_rewards = {name: payload["rewards"] for name, payload in raw.items()}
    plot_reward_histograms(eval_rewards, str(output_dir / "reward_histograms.png"))
    print(f"[saved] {output_dir / 'reward_histograms.png'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
