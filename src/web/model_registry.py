"""Registry for saved RL models.

Scans the models/ directory, loads agent weights, and evaluates models.
"""

from __future__ import annotations

import os
import time
import pickle
from datetime import datetime
from typing import Any

import numpy as np

from src.agents.base_agent import BaseAgent
from src.agents.random_agent import RandomAgent
from src.agents.q_learning import QLearningAgent
from src.agents.sarsa import SARSAAgent
from src.agents.monte_carlo import MonteCarloAgent
from src.agents.dqn import DQNAgent
from src.environment.taxi_env import TaxiEnvironment


# Algorithm key -> agent class
_ALGO_MAP: dict[str, type[BaseAgent]] = {
    "random": RandomAgent,
    "q-learning": QLearningAgent,
    "sarsa": SARSAAgent,
    "monte-carlo": MonteCarloAgent,
    "dqn": DQNAgent,
}


# Only these files are treated as saved models; anything else in the
# directory (e.g. the .gitkeep placeholder) is ignored by list_models().
_MODEL_EXTENSIONS = (".pkl", ".pt", ".npy", ".npz")


# Default models directory
DEFAULT_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
)


def _compute_summary(rewards: list[float], steps: list[int], times: list[float]) -> dict:
    rewards_arr = np.array(rewards)
    steps_arr = np.array(steps, dtype=float)
    times_arr = np.array(times, dtype=float)
    return {
        "mean_reward": float(rewards_arr.mean()) if len(rewards) else 0.0,
        "median_reward": float(np.median(rewards_arr)) if len(rewards) else 0.0,
        "std_reward": float(rewards_arr.std()) if len(rewards) else 0.0,
        "mean_steps": float(steps_arr.mean()) if len(steps) else 0.0,
        "mean_time_ms": float(times_arr.mean() * 1000) if len(times) else 0.0,
        "success_rate": float((rewards_arr > 0).mean()) if len(rewards) else 0.0,
        "total_time_s": float(times_arr.sum()) if len(times) else 0.0,
        "episodes_completed": len(rewards),
    }


class ModelRegistry:
    """Manages saved models in a directory."""

    def __init__(self, models_dir: str | None = None) -> None:
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        os.makedirs(self.models_dir, exist_ok=True)

    def list_models(self) -> list[dict]:
        """List all model files in the models directory."""
        models = []
        if not os.path.exists(self.models_dir):
            return models

        for filename in sorted(os.listdir(self.models_dir)):
            # Skip hidden/placeholder files (.gitkeep, .DS_Store, ...) and any
            # file that isn't a recognized model artifact.
            if filename.startswith("."):
                continue
            if not filename.lower().endswith(_MODEL_EXTENSIONS):
                continue

            filepath = os.path.join(self.models_dir, filename)
            if not os.path.isfile(filepath):
                continue

            stat = os.stat(filepath)
            algo = self.infer_algorithm(filename)

            models.append({
                "filename": filename,
                "algorithm": algo or "unknown",
                "path": filepath,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            })

        return models

    def infer_algorithm(self, filename: str) -> str | None:
        """Guess algorithm from filename pattern."""
        name = filename.lower()
        if "random" in name:
            return "random"
        if "q-learning" in name or "qlearning" in name:
            return "q-learning"
        if "sarsa" in name:
            return "sarsa"
        if "monte" in name or "mc" in name:
            return "monte-carlo"
        if "dqn" in name:
            return "dqn"
        return None

    def save_model(self, agent: BaseAgent, algorithm: str) -> str:
        """Save an agent's model to the models directory.

        Returns the file path.
        """
        ext = "pt" if algorithm == "dqn" else "pkl"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{algorithm}_{timestamp}.{ext}"
        filepath = os.path.join(self.models_dir, filename)
        agent.save(filepath)
        return filepath

    def load_model(self, path: str, algorithm: str) -> BaseAgent:
        """Load a saved model into a fresh agent instance."""
        if algorithm not in _ALGO_MAP:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        # Create environment to get state/action sizes
        env = TaxiEnvironment()
        state_size = env.state_size
        action_size = env.action_size
        env.close()

        # Create fresh agent with default params
        agent_cls = _ALGO_MAP[algorithm]
        if algorithm == "random":
            agent = agent_cls(state_size, action_size)
        elif algorithm == "dqn":
            agent = agent_cls(state_size, action_size, device="cpu")
        else:
            agent = agent_cls(state_size, action_size)

        # Load saved weights
        agent.load(path)

        # Set epsilon to 0 for evaluation
        if hasattr(agent, "epsilon"):
            agent.epsilon = 0.0

        return agent

    def evaluate_model(
        self,
        path: str,
        algorithm: str,
        n_episodes: int = 100,
    ) -> dict:
        """Load a model and evaluate it for n_episodes.

        Returns {rewards: list, steps: list, times: list, summary: dict}.
        """
        agent = self.load_model(path, algorithm)

        env = TaxiEnvironment(reward_mode="default")
        rewards: list[float] = []
        steps_list: list[int] = []
        times: list[float] = []

        for _ in range(n_episodes):
            state, _ = env.reset()
            total_reward = 0.0
            step = 0
            t0 = time.time()

            for step in range(500):
                action = agent.act(state)
                next_state, reward, done, truncated, _ = env.step(action)
                total_reward += reward
                state = next_state
                if done or truncated:
                    break

            elapsed = time.time() - t0
            rewards.append(total_reward)
            steps_list.append(step + 1)
            times.append(elapsed)

        env.close()

        return {
            "rewards": rewards,
            "steps": steps_list,
            "times": times,
            "summary": _compute_summary(rewards, steps_list, times),
        }


# Module-level convenience functions using default models dir
_default_registry = None


def _get_registry() -> ModelRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = ModelRegistry()
    return _default_registry


def list_models() -> list[dict]:
    return _get_registry().list_models()


def load_model(path: str, algorithm: str) -> BaseAgent:
    return _get_registry().load_model(path, algorithm)


def save_model(agent: BaseAgent, algorithm: str) -> str:
    return _get_registry().save_model(agent, algorithm)


def evaluate_model(path: str, algorithm: str, n_episodes: int = 100) -> dict:
    return _get_registry().evaluate_model(path, algorithm, n_episodes)
