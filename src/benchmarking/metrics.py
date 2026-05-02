from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class AgentMetrics:
    algorithm: str
    n_episodes: int
    mean_reward: float
    median_reward: float
    std_reward: float
    mean_steps: float
    median_steps: float
    std_steps: float
    mean_time_ms: float
    success_rate: float
    total_time_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    algorithm: str,
    rewards: list[float],
    steps: list[int],
    times: list[float],
    max_steps: int,
) -> AgentMetrics:
    """Aggregate per-episode results into summary metrics.

    Success is defined as an episode whose total reward is strictly positive,
    which on Taxi-v3 only occurs when the +20 dropoff bonus offsets the
    -1/step movement cost (i.e. the passenger was correctly delivered).
    """
    rewards_a = np.asarray(rewards, dtype=np.float64)
    steps_a = np.asarray(steps, dtype=np.int64)
    times_a = np.asarray(times, dtype=np.float64)
    success = (rewards_a > 0).mean()

    return AgentMetrics(
        algorithm=algorithm,
        n_episodes=len(rewards),
        mean_reward=float(rewards_a.mean()),
        median_reward=float(np.median(rewards_a)),
        std_reward=float(rewards_a.std()),
        mean_steps=float(steps_a.mean()),
        median_steps=float(np.median(steps_a)),
        std_steps=float(steps_a.std()),
        mean_time_ms=float(times_a.mean() * 1000),
        success_rate=float(success),
        total_time_s=float(times_a.sum()),
    )


def smooth_curve(values: list[float], window: int = 100) -> np.ndarray:
    """Rolling mean for convergence plots."""
    if len(values) < window:
        window = max(1, len(values) // 10)
    arr = np.asarray(values, dtype=np.float64)
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def cumulative_mean(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    idx = np.arange(1, len(arr) + 1)
    return np.cumsum(arr) / idx
