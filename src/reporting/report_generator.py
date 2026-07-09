"""Interactive HTML report generation for a single train+eval run."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.benchmarking.metrics import AgentMetrics, compute_metrics
from src.reporting.annex import load_annex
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
    """Server-side histogram for the eval reward distribution chart.

    Integer-valued series with a small span get one bin per integer value
    (exact discrete distribution); everything else falls back to `bins`
    equal-width bins with unambiguous 1-decimal labels.
    """
    if not values:
        return {"labels": [], "counts": []}
    arr = np.asarray(values, dtype=np.float64)
    span = float(arr.max() - arr.min())
    if bool(np.all(arr == np.round(arr))) and span <= bins:
        edges = np.arange(arr.min() - 0.5, arr.max() + 1.5)
        counts, edges = np.histogram(arr, bins=edges)
        labels = [f"{int(round((edges[i] + edges[i + 1]) / 2))}" for i in range(len(counts))]
    else:
        counts, edges = np.histogram(arr, bins=bins)
        labels = [f"{edges[i]:.1f} à {edges[i + 1]:.1f}" for i in range(len(counts))]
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


def _kpi_tiles(train_m: AgentMetrics | None, eval_m: AgentMetrics | None) -> list[dict]:
    def fmt(m, f):
        return f(m) if m else "—"

    return [
        {"label": "Récompense moyenne (éval)", "value": fmt(eval_m, lambda m: f"{m.mean_reward:+.2f}")},
        {"label": "Steps moyens (éval)", "value": fmt(eval_m, lambda m: f"{m.mean_steps:.1f}")},
        {"label": "Taux de réussite", "value": fmt(eval_m, lambda m: f"{m.success_rate * 100:.0f} %")},
        {"label": "Temps d'entraînement", "value": fmt(train_m, lambda m: f"{m.total_time_s:.1f} s")},
    ]


def _bench_rows(summary: list) -> list[dict]:
    return [
        {
            "algo": r.get("algorithm", "?"),
            "reward": f"{r.get('mean_reward', 0):.2f}",
            "median": f"{r.get('median_reward', 0):.2f}",
            "steps": f"{r.get('mean_steps', 0):.2f}",
            "success": f"{r.get('success_rate', 0) * 100:.0f} %",
            "wall": f"{r.get('wallclock_train_s', 0):.2f} s",
        }
        for r in summary
    ]


def _bench_chart(summary: list) -> dict:
    return {
        "labels": [r.get("algorithm", "?") for r in summary],
        "reward": [round(float(r.get("mean_reward", 0)), 2) for r in summary],
        "steps": [round(float(r.get("mean_steps", 0)), 2) for r in summary],
        "success": [round(float(r.get("success_rate", 0)) * 100, 1) for r in summary],
    }


def _grid_rows(grid: list) -> list[dict]:
    return [
        {
            "alpha": str(g["alpha"]) if g.get("alpha") is not None else "—",
            "gamma": str(g["gamma"]) if g.get("gamma") is not None else "—",
            "reward": f"{g.get('mean_reward', 0):.2f}",
            "steps": f"{g.get('mean_steps', 0):.2f}",
            "success": f"{g.get('success_rate', 0) * 100:.0f} %",
        }
        for g in grid
    ]


def _dict_rows(data: dict) -> list[dict]:
    return [
        {
            "name": m.get("algorithm", key),
            "reward": f"{m.get('mean_reward', 0):.2f}",
            "median": f"{m.get('median_reward', 0):.2f}",
            "steps": f"{m.get('mean_steps', 0):.2f}",
            "success": f"{m.get('success_rate', 0) * 100:.0f} %",
        }
        for key, m in data.items()
    ]


def generate_report(
    algo_label: str,
    config: Config,
    train_results: dict,
    eval_results: dict,
    output_dir: str = "results/reports",
    results_dir: str = "results",
) -> Path:
    """Render a self-contained interactive HTML report for one train+eval run.

    train_results / eval_results are the {"rewards", "steps", "times"} dicts
    returned by Trainer.train() / Trainer.evaluate(). Benchmark artifacts found
    in results_dir are embedded as an annex. Returns the report path.
    """
    chartjs_source = _VENDOR_CHARTJS.read_text(encoding="utf-8")
    stamp = time.localtime()

    train_metrics = _metrics_or_none(algo_label, train_results, config.max_steps_per_episode)
    eval_metrics = _metrics_or_none(algo_label, eval_results, config.max_steps_per_episode)

    annex_raw = load_annex(results_dir)
    annex = None
    if annex_raw:
        annex = {
            "bench_rows": _bench_rows(annex_raw["summary"]) if annex_raw["summary"] else None,
            "convergence_png": annex_raw["convergence_png"],
            "distribution_png": annex_raw["distribution_png"],
            "sweep_png": annex_raw["sweep_png"],
            "grid_rows": _grid_rows(annex_raw["grid"]) if annex_raw["grid"] else None,
            "grid_png": annex_raw["grid_png"],
            "shaping_rows": _dict_rows(annex_raw["shaping"]) if annex_raw["shaping"] else None,
            "shaping_png": annex_raw["shaping_png"],
            "multi_rows": _dict_rows(annex_raw["multi"]) if annex_raw["multi"] else None,
            "multi_png": annex_raw["multi_png"],
            "qtables": annex_raw["qtables"] or None,
        }

    data = {
        "train": {
            "rewards": _series_payload(train_results.get("rewards", [])),
            "steps": _series_payload(train_results.get("steps", [])),
        },
        "evalHist": _histogram(eval_results.get("rewards", [])),
        "smoothing": _smoothing_options(len(train_results.get("rewards", []))),
        "annexBench": _bench_chart(annex_raw["summary"]) if annex_raw and annex_raw["summary"] else None,
    }

    env = Environment(
        loader=FileSystemLoader(_MODULE_DIR / "templates"),
        autoescape=select_autoescape(["html"]),
    )
    html = env.get_template("report.html").render(
        algo_label=algo_label,
        config=config,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S", stamp),
        kpi_tiles=_kpi_tiles(train_metrics, eval_metrics),
        hyperparam_rows=_hyperparam_rows(config),
        metrics_rows=_metrics_rows(train_metrics, eval_metrics),
        repro_command=_repro_command(config),
        data=data,
        annex=annex,
        chartjs_source=chartjs_source,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{_slugify(config.algorithm)}_{time.strftime('%Y%m%d-%H%M%S', stamp)}.html"
    path = out_dir / filename
    path.write_text(html, encoding="utf-8")
    return path
