"""Grid-search Q-Learning over learning_rate x discount_factor.

Usage:
    python -m src.benchmarking.grid_search [--episodes 2000]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.agents import QLearningAgent
from src.environment import TaxiEnvironment
from src.training import Trainer


ALPHAS = [0.05, 0.1, 0.3, 0.5]
GAMMAS = [0.9, 0.95, 0.99]


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def _train_eval(alpha: float, gamma: float, episodes: int, max_steps: int, seed: int) -> dict:
    _set_seed(seed)
    env = TaxiEnvironment()
    agent = QLearningAgent(
        env.state_size,
        env.action_size,
        learning_rate=alpha,
        discount_factor=gamma,
    )
    env.close()

    trainer = Trainer(agent, max_steps_per_episode=max_steps, gamma=gamma)
    t0 = time.time()
    trainer.train(episodes, verbose=False)
    train_wall = time.time() - t0

    agent.epsilon = 0.0
    eval_results = trainer.evaluate(100, verbose=False)
    rewards = np.array(eval_results["rewards"])
    steps = np.array(eval_results["steps"])
    return {
        "alpha": alpha,
        "gamma": gamma,
        "mean_reward": float(rewards.mean()),
        "mean_steps": float(steps.mean()),
        "success_rate": float((rewards > 0).mean()),
        "train_wall_s": round(train_wall, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    rewards_grid = np.zeros((len(ALPHAS), len(GAMMAS)))
    steps_grid = np.zeros((len(ALPHAS), len(GAMMAS)))
    success_grid = np.zeros((len(ALPHAS), len(GAMMAS)))
    rows = []

    print(f"Q-Learning grid: alphas={ALPHAS} gammas={GAMMAS} episodes={args.episodes}\n")
    for i, alpha in enumerate(ALPHAS):
        for j, gamma in enumerate(GAMMAS):
            r = _train_eval(alpha, gamma, args.episodes, args.max_steps, args.seed)
            rewards_grid[i, j] = r["mean_reward"]
            steps_grid[i, j] = r["mean_steps"]
            success_grid[i, j] = r["success_rate"]
            rows.append(r)
            print(f"  alpha={alpha:>4}  gamma={gamma:>4}  "
                  f"-> reward={r['mean_reward']:>7.2f}  steps={r['mean_steps']:>6.2f}  "
                  f"success={r['success_rate'] * 100:>5.1f}%")

    out_json = output_dir / "grid_alpha_gamma.json"
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n[saved] {out_json}")

    sns.set_theme(style="white", context="talk")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, grid, title, fmt in zip(
        axes,
        [rewards_grid, steps_grid, success_grid * 100],
        ["Récompense moyenne", "Étapes moyennes", "Taux de réussite (%)"],
        [".2f", ".1f", ".1f"],
    ):
        sns.heatmap(
            grid,
            annot=True,
            fmt=fmt,
            cmap="viridis",
            xticklabels=GAMMAS,
            yticklabels=ALPHAS,
            ax=ax,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title)
        ax.set_xlabel("gamma")
        ax.set_ylabel("alpha")

    fig.suptitle(f"Grid search Q-Learning ({args.episodes} épisodes d'entraînement)", y=1.02)
    fig.tight_layout()
    out_png = output_dir / "grid_alpha_gamma.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_png}")


if __name__ == "__main__":
    main()
