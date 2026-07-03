"""Background-thread training service with SSE streaming.

Runs RL training in a daemon thread. Per-episode results are pushed to a
queue.Queue. The get_progress() generator reads from that queue and yields
SSE-formatted strings for the browser.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from typing import Generator

import numpy as np

from src.agents.base_agent import BaseAgent
from src.agents.random_agent import RandomAgent
from src.agents.q_learning import QLearningAgent
from src.agents.sarsa import SARSAAgent
from src.agents.monte_carlo import MonteCarloAgent
from src.agents.dqn import DQNAgent
from src.environment.taxi_env import TaxiEnvironment


# Algorithm key -> agent class
ALGORITHM_MAP: dict[str, type[BaseAgent]] = {
    "random": RandomAgent,
    "q-learning": QLearningAgent,
    "sarsa": SARSAAgent,
    "monte-carlo": MonteCarloAgent,
    "dqn": DQNAgent,
}

# Default device: auto-detect CUDA
try:
    import torch
    _DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    _DEFAULT_DEVICE = "cpu"


def _build_agent(config: dict, state_size: int, action_size: int) -> BaseAgent:
    """Create an agent from the config dict."""
    algo = config["algorithm"]

    if algo == "random":
        return RandomAgent(state_size, action_size)

    if algo in ("q-learning", "sarsa", "monte-carlo"):
        return ALGORITHM_MAP[algo](
            state_size,
            action_size,
            learning_rate=config["learning_rate"],
            discount_factor=config["gamma"],
            epsilon=config["epsilon"],
            epsilon_decay=config["epsilon_decay"],
            epsilon_min=config["epsilon_min"],
        )

    if algo == "dqn":
        device = config.get("device", _DEFAULT_DEVICE)
        if device == "auto":
            device = _DEFAULT_DEVICE
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        return DQNAgent(
            state_size,
            action_size,
            learning_rate=config["dqn_learning_rate"],
            discount_factor=config["gamma"],
            epsilon=config["epsilon"],
            epsilon_decay=config["epsilon_decay"],
            epsilon_min=config["epsilon_min"],
            hidden_dim=config["dqn_hidden_dim"],
            batch_size=config["dqn_batch_size"],
            buffer_size=config["dqn_buffer_size"],
            min_buffer=config["dqn_min_buffer"],
            target_update=config["dqn_target_update"],
            train_freq=config["dqn_train_freq"],
            device=device,
        )

    raise ValueError(f"Unknown algorithm: {algo}")


def _build_env(config: dict) -> TaxiEnvironment:
    return TaxiEnvironment(
        reward_mode=config.get("reward_mode", "default"),
        gamma=config["gamma"],
    )


def _device_label(agent: BaseAgent) -> str:
    """Human-readable compute device for the given agent (for UI display)."""
    dev = getattr(agent, "device", None)
    if dev is not None and getattr(dev, "type", None) == "cuda":
        try:
            return f"GPU · {torch.cuda.get_device_name(0)}"
        except Exception:
            return "GPU (CUDA)"
    return "CPU"


def _compute_summary(
    rewards: list[float],
    steps: list[int],
    total_time_s: float,
    stopped: bool,
) -> dict:
    rewards_arr = np.array(rewards)
    steps_arr = np.array(steps, dtype=float)
    return {
        "mean_reward": float(rewards_arr.mean()) if len(rewards) else 0.0,
        "mean_steps": float(steps_arr.mean()) if len(steps) else 0.0,
        "success_rate": float((rewards_arr > 0).mean()) if len(rewards) else 0.0,
        "total_time_s": total_time_s,
        "episodes_completed": len(rewards),
        "stopped": stopped,
    }


class TrainingService:
    """Manages a single training run in a background thread."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue | None = None
        self._stop_flag: threading.Event = threading.Event()
        self._run_id: str | None = None
        self._summary: dict | None = None
        self._lock = threading.Lock()
        self._last_agent: BaseAgent | None = None
        self._last_algorithm: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_agent(self) -> BaseAgent | None:
        """Return the most recently trained agent, if any."""
        return self._last_agent

    @property
    def last_algorithm(self) -> str | None:
        """Return the algorithm key of the most recent training run."""
        return self._last_algorithm

    def start_training(self, config: dict) -> str:
        """Start a new training run. Returns run_id.

        Raises RuntimeError if a run is already active.
        """
        with self._lock:
            if self.is_running:
                raise RuntimeError("A training run is already active")

            self._stop_flag.clear()
            self._queue = queue.Queue()
            self._summary = None
            self._run_id = str(uuid.uuid4())[:8]

            self._thread = threading.Thread(
                target=self._train_loop,
                args=(config, self._run_id),
                daemon=True,
            )
            self._thread.start()
            return self._run_id

    def stop_training(self) -> None:
        """Signal the training thread to stop at the next episode boundary."""
        self._stop_flag.set()

    def get_progress(self, run_id: str) -> Generator[str, None, None]:
        """SSE generator -- yields 'data: {json}\\n\\n' strings.

        Terminates when a 'done' or 'stopped' event is yielded.
        """
        q = self._queue
        if q is None:
            return

        while True:
            try:
                event = q.get(timeout=120)
            except queue.Empty:
                break

            yield f"data: {json.dumps(event)}\n\n"

            if event.get("type") in ("done", "stopped"):
                break

    def get_summary(self, run_id: str) -> dict | None:
        """Return the final summary dict if training is done."""
        if self._summary is not None:
            return self._summary
        if self.is_running:
            return None
        return self._summary

    def _train_loop(self, config: dict, run_id: str) -> None:
        """Run training in a background thread."""
        q = self._queue
        assert q is not None

        env = _build_env(config)
        agent = _build_agent(config, env.state_size, env.action_size)
        self._last_agent = agent
        self._last_algorithm = config["algorithm"]

        device_label = _device_label(agent)
        q.put({"type": "start", "device": device_label})

        n_episodes = config["n_episodes"]
        max_steps = config["max_steps"]
        stopped = False

        rewards: list[float] = []
        steps_list: list[int] = []
        start_time = time.time()

        for ep in range(n_episodes):
            if self._stop_flag.is_set():
                stopped = True
                break

            state, _ = env.reset()
            total_reward = 0.0
            step = 0

            for step in range(max_steps):
                action = agent.act(state)
                next_state, reward, done, truncated, _ = env.step(action)
                agent.learn(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                if done or truncated:
                    break

            rewards.append(total_reward)
            steps_list.append(step + 1)

            epsilon = getattr(agent, "epsilon", 0.0)
            if isinstance(epsilon, float):
                epsilon = round(epsilon, 4)

            q.put({
                "type": "episode",
                "episode": ep,
                "reward": round(total_reward, 2),
                "steps": step + 1,
                "epsilon": epsilon,
            })

        total_time = time.time() - start_time
        summary = _compute_summary(rewards, steps_list, total_time, stopped)
        summary["device"] = device_label
        self._summary = summary

        if stopped:
            q.put({"type": "stopped", "summary": summary})
        else:
            q.put({"type": "done", "summary": summary})

        env.close()
