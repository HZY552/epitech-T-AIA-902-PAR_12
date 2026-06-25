"""Run all agents back-to-back, collect metrics, save CSV + figures.

Usage:
    python -m src.benchmarking.run_benchmark \
        [--train-episodes 5000] [--eval-episodes 100] [--output results/]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents import (
    BaseAgent,
    DQNAgent,
    MonteCarloAgent,
    QLearningAgent,
    RandomAgent,
    SARSAAgent,
)
from src.benchmarking.metrics import compute_metrics
from src.benchmarking.visualizer import (
    plot_convergence,
    plot_eval_comparison,
    plot_hparam_sweep,
    plot_qtable_heatmap,
    plot_reward_distribution,
)
from src.environment import TaxiEnvironment
from src.training import Trainer


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _build_agents(state_size: int, action_size: int) -> dict[str, BaseAgent]:
    return {
        "Random": RandomAgent(state_size, action_size, seed=42),
        "Q-Learning": QLearningAgent(state_size, action_size),
        "SARSA": SARSAAgent(state_size, action_size),
        "Monte Carlo": MonteCarloAgent(state_size, action_size),
        "DQN": DQNAgent(state_size, action_size, device="cuda"),
    }


def _train_and_eval(
    agent: BaseAgent,
    train_episodes: int,
    eval_episodes: int,
    max_steps: int,
) -> dict:
    trainer = Trainer(agent, max_steps_per_episode=max_steps)

    if train_episodes > 0 and not isinstance(agent, RandomAgent):
        train_results = trainer.train(train_episodes, verbose=True)
    else:
        train_results = {"rewards": [], "steps": [], "times": []}

    saved_epsilon = getattr(agent, "epsilon", None)
    if saved_epsilon is not None:
        agent.epsilon = 0.0

    eval_results = trainer.evaluate(eval_episodes, verbose=True)

    if saved_epsilon is not None:
        agent.epsilon = saved_epsilon

    return {"train": train_results, "eval": eval_results}


def _epsilon_decay_sweep(
    state_size: int,
    action_size: int,
    decays: list[float],
    train_episodes: int,
    max_steps: int,
) -> dict[float, list[float]]:
    print("\n" + "=" * 60)
    print(f"  Sensitivity sweep: epsilon_decay over {decays}")
    print("=" * 60)
    sweep = {}
    for decay in decays:
        print(f"\n[sweep] epsilon_decay={decay}")
        agent = QLearningAgent(state_size, action_size, epsilon_decay=decay)
        trainer = Trainer(agent, max_steps_per_episode=max_steps)
        results = trainer.train(train_episodes, verbose=False)
        sweep[decay] = results["rewards"]
    return sweep


def main():
    parser = argparse.ArgumentParser(description="Full benchmark across all agents.")
    parser.add_argument("--train-episodes", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--output", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-sweep", action="store_true", help="Skip the hyperparameter sweep")
    args = parser.parse_args()

    _set_seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = TaxiEnvironment()
    state_size = env.state_size
    action_size = env.action_size
    env.close()
    print(f"\nState size: {state_size} | Action size: {action_size}")

    agents = _build_agents(state_size, action_size)

    train_curves: dict[str, list[float]] = {}
    eval_rewards: dict[str, list[float]] = {}
    eval_steps: dict[str, list[int]] = {}
    metrics_per_agent = []
    summary_rows: list[dict] = []

    for name, agent in agents.items():
        print("\n" + "=" * 60)
        print(f"  {name}")
        print("=" * 60)
        t0 = time.time()
        results = _train_and_eval(
            agent,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            max_steps=args.max_steps,
        )
        wall = time.time() - t0
        train_curves[name] = results["train"]["rewards"]
        eval_rewards[name] = results["eval"]["rewards"]
        eval_steps[name] = results["eval"]["steps"]

        eval_metrics = compute_metrics(
            algorithm=name,
            rewards=results["eval"]["rewards"],
            steps=results["eval"]["steps"],
            times=results["eval"]["times"],
            max_steps=args.max_steps,
        )
        metrics_per_agent.append(eval_metrics)

        row = eval_metrics.to_dict()
        row["wallclock_train_s"] = round(wall, 2)
        summary_rows.append(row)
        print(f"\n  -> mean_reward={eval_metrics.mean_reward:.2f}  "
              f"mean_steps={eval_metrics.mean_steps:.2f}  "
              f"success={eval_metrics.success_rate * 100:.1f}%  "
              f"wall={wall:.1f}s")

    df = pd.DataFrame(summary_rows)
    csv_path = output_dir / "summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[saved] summary: {csv_path}")

    json_path = output_dir / "summary.json"
    with open(json_path, "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"[saved] summary: {json_path}")

    # Persist raw per-episode eval data for later reanalysis without retraining.
    raw_path = output_dir / "raw_eval.json"
    with open(raw_path, "w") as f:
        json.dump(
            {
                name: {"rewards": eval_rewards[name], "steps": eval_steps.get(name, [])}
                for name in eval_rewards
            },
            f,
        )
    print(f"[saved] raw eval rewards + steps: {raw_path}")

    # Persist raw training curves for convergence visualisation.
    curves_path = output_dir / "train_curves.json"
    with open(curves_path, "w") as f:
        json.dump(dict(train_curves), f)
    print(f"[saved] training curves: {curves_path}")

    # Persist training curves as tidy CSV (episode, algorithm, reward).
    curves_records = [
        {"episode": ep, "algorithm": name, "reward": r}
        for name, rewards in train_curves.items()
        for ep, r in enumerate(rewards)
    ]
    if curves_records:
        pd.DataFrame(curves_records).to_csv(output_dir / "train_curves.csv", index=False)
        print(f"[saved] training curves CSV: {output_dir / 'train_curves.csv'}")

    learning_curves = {n: r for n, r in train_curves.items() if r}
    plot_convergence(learning_curves, str(output_dir / "convergence.png"))
    print("[saved] convergence plot")

    plot_eval_comparison(metrics_per_agent, str(output_dir / "eval_comparison.png"))
    print("[saved] eval comparison plot")

    plot_reward_distribution(eval_rewards, str(output_dir / "reward_distribution.png"))
    print("[saved] reward distribution plot")

    for name, agent in agents.items():
        if hasattr(agent, "q_table"):
            plot_qtable_heatmap(
                agent.q_table,
                str(output_dir / f"qtable_{name.lower().replace(' ', '_')}.png"),
                title=f"Q-table — {name}",
            )
            print(f"[saved] Q-table heatmap for {name}")

    if not args.no_sweep:
        decays = [0.99, 0.995, 0.999]
        sweep = _epsilon_decay_sweep(
            state_size, action_size, decays,
            train_episodes=args.train_episodes, max_steps=args.max_steps,
        )
        plot_hparam_sweep(sweep, "epsilon_decay", str(output_dir / "sweep_epsilon_decay.png"))
        print(f"[saved] sweep plot: {output_dir / 'sweep_epsilon_decay.png'}")

    print("\n" + "=" * 60)
    print("  Benchmark complete")
    print("=" * 60)
    print(df.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
