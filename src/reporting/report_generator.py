"""Interactive HTML report generation for a single train+eval run."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from src.benchmarking.metrics import AgentMetrics, compute_metrics
from src.utils.config import Config

_MODULE_DIR = Path(__file__).resolve().parent
_VENDOR_CHARTJS = _MODULE_DIR / "vendor" / "chart.umd.min.js"

MAX_POINTS = 2000
SMOOTHING_CHOICES = [10, 50, 100, 200]


def _slugify(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return slug or "run"


def _series_payload(values: list, max_points: int = MAX_POINTS) -> dict:
    """Embed a per-episode series as {x: episode numbers, y: values, total: N}.

    Series longer than max_points are stride-sampled so reports stay light;
    x keeps the original episode numbers (1-based).
    """
    n = len(values)
    if n <= max_points:
        return {"x": list(range(1, n + 1)), "y": [float(v) for v in values], "total": n}
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return {
        "x": [int(i) + 1 for i in idx],
        "y": [float(values[i]) for i in idx],
        "total": n,
    }


def _histogram(values: list, bins: int = 20) -> dict:
    """Server-side histogram for the eval reward distribution chart."""
    if not values:
        return {"labels": [], "counts": []}
    counts, edges = np.histogram(np.asarray(values, dtype=np.float64), bins=bins)
    labels = [f"{edges[i]:.0f} à {edges[i + 1]:.0f}" for i in range(len(counts))]
    return {"labels": labels, "counts": [int(c) for c in counts]}


def _smoothing_options(n_episodes: int) -> dict:
    """Offered smoothing windows (<= n) and default (largest <= n/5, else smallest)."""
    options = [w for w in SMOOTHING_CHOICES if w <= n_episodes] or [1]
    eligible = [w for w in options if w <= n_episodes / 5]
    return {"options": options, "default": eligible[-1] if eligible else options[0]}


def _metrics_or_none(label: str, results: dict, max_steps: int) -> AgentMetrics | None:
    if not results.get("rewards"):
        return None
    return compute_metrics(label, results["rewards"], results["steps"], results["times"], max_steps)


def _metrics_rows(train_m: AgentMetrics | None, eval_m: AgentMetrics | None) -> list[dict]:
    """Pre-formatted Train | Eval table rows ('—' when a phase has no data)."""
    specs = [
        ("Épisodes", lambda m: f"{m.n_episodes}"),
        ("Récompense moyenne", lambda m: f"{m.mean_reward:.2f}"),
        ("Récompense médiane", lambda m: f"{m.median_reward:.2f}"),
        ("Écart-type des récompenses", lambda m: f"{m.std_reward:.2f}"),
        ("Steps moyens", lambda m: f"{m.mean_steps:.2f}"),
        ("Steps médians", lambda m: f"{m.median_steps:.1f}"),
        ("Taux de réussite", lambda m: f"{m.success_rate * 100:.1f} %"),
        ("Temps moyen / épisode", lambda m: f"{m.mean_time_ms:.2f} ms"),
        ("Temps total", lambda m: f"{m.total_time_s:.2f} s"),
    ]
    return [
        {
            "label": label,
            "train": fn(train_m) if train_m else "—",
            "eval": fn(eval_m) if eval_m else "—",
        }
        for label, fn in specs
    ]


def _hyperparam_rows(config: Config) -> list[dict]:
    rows = [
        ("Mode", config.mode),
        ("Algorithme", config.algorithm),
        ("Épisodes d'entraînement", config.train_episodes),
        ("Épisodes de test", config.test_episodes),
        ("Max steps / épisode", config.max_steps_per_episode),
        ("Reward mode", config.reward_mode),
    ]
    if config.time_budget is not None:
        rows.append(("Budget temps (s)", config.time_budget))
    if config.algorithm == "dqn":
        rows += [
            ("Learning rate (Adam)", config.dqn_learning_rate),
            ("Gamma", config.discount_factor),
            ("Epsilon initial", config.epsilon),
            ("Epsilon decay", config.epsilon_decay),
            ("Epsilon min", config.epsilon_min),
            ("Hidden dim", config.dqn_hidden_dim),
            ("Batch size", config.dqn_batch_size),
            ("Buffer size", config.dqn_buffer_size),
            ("Min buffer", config.dqn_min_buffer),
            ("Target update", config.dqn_target_update),
            ("Train freq", config.dqn_train_freq),
            ("Device", config.device),
        ]
    elif config.algorithm != "random":
        rows += [
            ("Learning rate (alpha)", config.learning_rate),
            ("Gamma", config.discount_factor),
            ("Epsilon initial", config.epsilon),
            ("Epsilon decay", config.epsilon_decay),
            ("Epsilon min", config.epsilon_min),
        ]
    return [{"label": label, "value": str(value)} for label, value in rows]


def _repro_command(config: Config) -> str:
    """Rebuild the CLI command that reproduces this run (only real flags)."""
    parts = [
        "python -m src.main",
        f"--mode {config.mode}",
        f"--algorithm {config.algorithm}",
        f"--train-episodes {config.train_episodes}",
        f"--test-episodes {config.test_episodes}",
    ]
    if config.algorithm == "dqn":
        parts += [
            f"--dqn-lr {config.dqn_learning_rate}",
            f"--gamma {config.discount_factor}",
            f"--epsilon {config.epsilon}",
            f"--epsilon-decay {config.epsilon_decay}",
            f"--epsilon-min {config.epsilon_min}",
            f"--hidden-dim {config.dqn_hidden_dim}",
            f"--batch-size {config.dqn_batch_size}",
            f"--device {config.device}",
        ]
    elif config.algorithm != "random":
        parts += [
            f"--lr {config.learning_rate}",
            f"--gamma {config.discount_factor}",
            f"--epsilon {config.epsilon}",
            f"--epsilon-decay {config.epsilon_decay}",
            f"--epsilon-min {config.epsilon_min}",
        ]
    if config.reward_mode != "default":
        parts.append(f"--reward-mode {config.reward_mode}")
    if config.time_budget is not None:
        parts.append(f"--time-budget {config.time_budget}")
    parts.append("--report")
    return " ".join(parts)
