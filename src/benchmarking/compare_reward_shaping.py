"""Compare training Q-Learning with default vs Manhattan-shaped rewards.

Usage:
    python -m src.benchmarking.compare_reward_shaping [--episodes 2000]

Both runs are evaluated under the *native* reward function so the comparison
is fair (potential-based shaping does not change the optimal policy, only the
sample efficiency).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from src.agents import QLearningAgent
from src.benchmarking.metrics import compute_metrics
from src.benchmarking.visualizer import plot_convergence
from src.environment import TaxiEnvironment
from src.training import Trainer


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def _run(reward_mode: str, episodes: int, max_steps: int) -> dict:
    env = TaxiEnvironment()
    agent = QLearningAgent(env.state_size, env.action_size)
    env.close()
    trainer = Trainer(
        agent,
        max_steps_per_episode=max_steps,
        reward_mode=reward_mode,
        gamma=agent.gamma,
    )
    t0 = time.time()
    train = trainer.train(episodes, verbose=False)
    train_wall = time.time() - t0

    saved_eps = agent.epsilon
    agent.epsilon = 0.0
    eval_results = trainer.evaluate(100, verbose=False, reward_mode="default")
    agent.epsilon = saved_eps

    metrics = compute_metrics(
        algorithm=f"Q-Learning ({reward_mode})",
        rewards=eval_results["rewards"],
        steps=eval_results["steps"],
        times=eval_results["times"],
        max_steps=max_steps,
    )
    return {
        "metrics": metrics.to_dict(),
        "train_wall_s": round(train_wall, 2),
        "train_rewards": train["rewards"],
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

    summary = {}
    train_curves = {}
    for mode in ("default", "shaped"):
        _set_seed(args.seed)
        print(f"\n[{mode}] training Q-Learning for {args.episodes} episodes ...")
        result = _run(mode, args.episodes, args.max_steps)
        summary[mode] = result["metrics"]
        summary[mode]["train_wall_s"] = result["train_wall_s"]
        train_curves[f"Q-Learning ({mode})"] = result["train_rewards"]
        m = result["metrics"]
        print(f"  -> mean_reward={m['mean_reward']:.2f} mean_steps={m['mean_steps']:.2f} "
              f"success={m['success_rate'] * 100:.1f}% wall={result['train_wall_s']}s")

    out_json = output_dir / "reward_shaping_comparison.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[saved] {out_json}")

    plot_convergence(train_curves, str(output_dir / "reward_shaping_convergence.png"))
    print(f"[saved] {output_dir / 'reward_shaping_convergence.png'}")


if __name__ == "__main__":
    main()
