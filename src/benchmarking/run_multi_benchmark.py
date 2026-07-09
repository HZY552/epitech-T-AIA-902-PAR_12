"""Train and evaluate Q-Learning on the bonus 2-passenger Taxi environment.

Usage:
    python -m src.benchmarking.run_multi_benchmark [--episodes 30000]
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

from src.agents import QLearningAgent, RandomAgent
from src.benchmarking.metrics import compute_metrics, smooth_curve
from src.environment.taxi_multi_env import TaxiMultiEnv
from src.training import Trainer


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def _evaluate(agent, episodes: int, max_steps: int, reward_mode: str) -> dict:
    saved_eps = getattr(agent, "epsilon", None)
    if saved_eps is not None:
        agent.epsilon = 0.0
    trainer = Trainer(agent, max_steps_per_episode=max_steps, env_class=TaxiMultiEnv,
                      reward_mode=reward_mode)
    results = trainer.evaluate(episodes, verbose=False, reward_mode="default")
    if saved_eps is not None:
        agent.epsilon = saved_eps
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30_000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    train_curves = {}

    print(f"\nState size: {TaxiMultiEnv.state_size}, action size: {TaxiMultiEnv.action_size}")

    # Random baseline (no training).
    _set_seed(args.seed)
    rand = RandomAgent(TaxiMultiEnv.state_size, TaxiMultiEnv.action_size, seed=args.seed)
    print("\n[Random] evaluating baseline ...")
    rand_eval = _evaluate(rand, args.eval_episodes, args.max_steps, reward_mode="default")
    rand_metrics = compute_metrics(
        algorithm="Random (multi)",
        rewards=rand_eval["rewards"],
        steps=rand_eval["steps"],
        times=rand_eval["times"],
        max_steps=args.max_steps,
    )
    summary["Random"] = {**rand_metrics.to_dict(), "wallclock_train_s": 0.0}
    print(f"  -> reward={rand_metrics.mean_reward:.2f} steps={rand_metrics.mean_steps:.2f} "
          f"success={rand_metrics.success_rate * 100:.1f}%")

    for reward_mode in ("default", "shaped"):
        _set_seed(args.seed)
        print(f"\n[Q-Learning {reward_mode}] training {args.episodes} episodes on TaxiMultiEnv ...")
        agent = QLearningAgent(
            TaxiMultiEnv.state_size,
            TaxiMultiEnv.action_size,
            learning_rate=0.3,
            discount_factor=0.99,
            epsilon=1.0,
            epsilon_decay=0.9995,    # slower decay: bigger state space
            epsilon_min=0.05,
        )
        trainer = Trainer(
            agent,
            max_steps_per_episode=args.max_steps,
            reward_mode=reward_mode,
            gamma=agent.gamma,
            env_class=TaxiMultiEnv,
        )
        t0 = time.time()
        train = trainer.train(args.episodes, verbose=False)
        wall = time.time() - t0
        train_curves[f"Q-Learning ({reward_mode})"] = train["rewards"]

        eval_results = _evaluate(agent, args.eval_episodes, args.max_steps, reward_mode)
        m = compute_metrics(
            algorithm=f"Q-Learning {reward_mode} (multi)",
            rewards=eval_results["rewards"],
            steps=eval_results["steps"],
            times=eval_results["times"],
            max_steps=args.max_steps,
        )
        summary[f"Q-Learning ({reward_mode})"] = {
            **m.to_dict(), "wallclock_train_s": round(wall, 2),
        }
        print(f"  -> reward={m.mean_reward:.2f} steps={m.mean_steps:.2f} "
              f"success={m.success_rate * 100:.1f}% wall={wall:.1f}s")

    out_json = output_dir / "multi_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[saved] {out_json}")

    # Convergence plot
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (name, rewards) in enumerate(train_curves.items()):
        smoothed = smooth_curve(rewards, window=200)
        x = np.arange(len(smoothed)) + (len(rewards) - len(smoothed))
        ax.plot(x, smoothed, label=name, linewidth=2)
    ax.set_xlabel("Épisode d'entraînement")
    ax.set_ylabel("Récompense moyenne (fenêtre = 200)")
    ax.set_title(f"Convergence Q-Learning — env 2 passagers ({TaxiMultiEnv.state_size} états)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_png = output_dir / "multi_convergence.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"[saved] {out_png}")


if __name__ == "__main__":
    main()
