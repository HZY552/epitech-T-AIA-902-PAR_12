"""Generate all benchmark visualizations from results data and export to figures/.

Reads pre-computed JSON result files (no retraining needed) and produces
high-resolution PNG + PDF figures suitable for inclusion in the final report.

Usage:
    python -m src.benchmarking.generate_figures \\
        [--results results/] [--output figures/] [--no-pdf] [--dashboard]
        [--update-report report/RAPPORT.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── Styling ────────────────────────────────────────────────────────────────────

sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
PALETTE = sns.color_palette("colorblind")
DPI = 300


def _save(fig: plt.Figure, out_dir: Path, name: str, no_pdf: bool) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (["png"] if no_pdf else ["png", "pdf"]):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def _rotate_xlabels(ax: plt.Axes, degrees: int = 20) -> None:
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(degrees)
        lbl.set_ha("right")


def _bar_labels(ax: plt.Axes, bars, values: list[float], fmt: str = "{:.1f}") -> None:
    span = max(values) - min(values) if len(values) > 1 else abs(values[0])
    offset = span * 0.02 if span else 0.5
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            fmt.format(v),
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )


# ── Figure 1: Algorithm comparison ────────────────────────────────────────────

def fig_algo_comparison(summary: list[dict], out_dir: Path, no_pdf: bool) -> list[Path]:
    """4-panel grouped bar chart: reward, success rate, steps, training time."""
    names = [d["algorithm"] for d in summary]
    rewards = [d["mean_reward"] for d in summary]
    success = [d["success_rate"] * 100 for d in summary]
    steps = [d["mean_steps"] for d in summary]
    train_s = [d["wallclock_train_s"] for d in summary]
    colors = PALETTE[:len(names)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(
        "Comparaison des algorithmes — Taxi-v3 (5000 épisodes d'entraînement)",
        fontsize=14, fontweight="bold",
    )

    # Reward
    ax = axes[0, 0]
    bars = ax.bar(names, rewards, color=colors)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_title("Récompense moyenne (évaluation)", fontsize=11)
    ax.set_ylabel("Reward moyen")
    _bar_labels(ax, bars, rewards, "{:+.1f}")
    _rotate_xlabels(ax)

    # Success rate
    ax = axes[0, 1]
    bars = ax.bar(names, success, color=colors)
    ax.set_title("Taux de réussite (%)", fontsize=11)
    ax.set_ylabel("Réussite (%)")
    ax.set_ylim(0, 115)
    _bar_labels(ax, bars, success, "{:.0f}%")
    _rotate_xlabels(ax)

    # Steps
    ax = axes[1, 0]
    bars = ax.bar(names, steps, color=colors)
    ax.set_title("Nombre d'étapes moyen (évaluation)", fontsize=11)
    ax.set_ylabel("Steps moyens")
    _bar_labels(ax, bars, steps)
    _rotate_xlabels(ax)

    # Training time (log scale)
    ax = axes[1, 1]
    bars = ax.bar(names, train_s, color=colors)
    ax.set_yscale("log")
    ax.set_title("Temps d'entraînement wall-clock (log)", fontsize=11)
    ax.set_ylabel("Secondes (log)")
    for bar, v in zip(bars, train_s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.5,
            f"{v:.1f}s",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )
    _rotate_xlabels(ax)

    fig.tight_layout()
    return _save(fig, out_dir, "fig1_algo_comparison", no_pdf)


# ── Figure 2: Reward distribution ─────────────────────────────────────────────

def fig_reward_distribution(raw_eval: dict, out_dir: Path, no_pdf: bool) -> list[Path]:
    """Violin + strip overlay of per-episode evaluation rewards."""
    records = [
        {"Algorithme": algo, "Récompense": r}
        for algo, data in raw_eval.items()
        for r in data["rewards"]
    ]
    df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(13, 7))
    sns.violinplot(
        data=df, x="Algorithme", y="Récompense", hue="Algorithme",
        palette="colorblind", inner=None, ax=ax, alpha=0.55, legend=False,
    )
    sns.stripplot(
        data=df, x="Algorithme", y="Récompense", hue="Algorithme",
        palette="colorblind", ax=ax, size=3.5, jitter=True, alpha=0.45, legend=False,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_title(
        "Distribution des récompenses par épisode d'évaluation",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("")
    ax.set_ylabel("Récompense par épisode")
    _rotate_xlabels(ax, 15)
    fig.tight_layout()
    return _save(fig, out_dir, "fig2_reward_distribution", no_pdf)


# ── Figure 3: Steps distribution ──────────────────────────────────────────────

def fig_steps_distribution(summary: list[dict], out_dir: Path, no_pdf: bool) -> list[Path]:
    """Bar chart of mean steps with std error bars per algorithm."""
    names = [d["algorithm"] for d in summary]
    means = [d["mean_steps"] for d in summary]
    stds = [d["std_steps"] for d in summary]
    medians = [d["median_steps"] for d in summary]
    colors = PALETTE[:len(names)]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        "Distribution du nombre d'étapes par épisode d'évaluation",
        fontsize=13, fontweight="bold",
    )

    # Mean ± std
    ax = axes[0]
    bars = ax.bar(names, means, color=colors, yerr=stds, capsize=6, error_kw={"linewidth": 1.5})
    ax.set_title("Moyenne ± écart-type", fontsize=11)
    ax.set_ylabel("Steps")
    for bar, m in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2, m + max(stds) * 0.15,
            f"{m:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
        )
    _rotate_xlabels(ax)

    # Mean vs Median comparison
    ax = axes[1]
    x = np.arange(len(names))
    w = 0.35
    bars_mean = ax.bar(x - w / 2, means, w, label="Moyenne", color=[(*c, 0.8) for c in colors])
    bars_med = ax.bar(x + w / 2, medians, w, label="Médiane", color=[(*c, 0.5) for c in colors],
                      edgecolor=[c for c in colors], linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("Moyenne vs Médiane (asymétrie Monte Carlo)", fontsize=11)
    ax.set_ylabel("Steps")
    ax.legend()
    _rotate_xlabels(ax)

    fig.tight_layout()
    return _save(fig, out_dir, "fig3_steps_distribution", no_pdf)


# ── Figure 4: Hyperparameter heatmaps ─────────────────────────────────────────

def fig_hparam_heatmaps(grid_data: list[dict], out_dir: Path, no_pdf: bool) -> list[Path]:
    """3 heatmaps (reward, success rate, steps) over alpha × gamma grid."""
    df = pd.DataFrame(grid_data)

    def _pivot(col: str) -> pd.DataFrame:
        return df.pivot(index="alpha", columns="gamma", values=col)

    panels = [
        (_pivot("mean_reward"), "Récompense moyenne", "RdYlGn", "{:.1f}"),
        (_pivot("success_rate").mul(100), "Taux de réussite (%)", "Blues", "{:.0f}%"),
        (_pivot("mean_steps"), "Étapes moyennes", "RdYlGn_r", "{:.0f}"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    fig.suptitle(
        "Impact des hyperparamètres (α × γ) — Q-Learning, 2000 épisodes d'entraînement",
        fontsize=13, fontweight="bold",
    )

    for ax, (data, title, cmap, fmt) in zip(axes, panels):
        sns.heatmap(
            data, ax=ax, cmap=cmap, annot=True, fmt=".1f",
            linewidths=0.5, cbar_kws={"shrink": 0.85},
            annot_kws={"size": 11, "weight": "bold"},
        )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Facteur de remise (γ)", fontsize=10)
        ax.set_ylabel("Taux d'apprentissage (α)", fontsize=10)

    fig.tight_layout()
    return _save(fig, out_dir, "fig4_hparam_heatmaps", no_pdf)


# ── Figure 5: Reward shaping comparison ───────────────────────────────────────

def fig_reward_shaping(shaping: dict, out_dir: Path, no_pdf: bool) -> list[Path]:
    """4-panel bar chart comparing default vs shaped reward metrics."""
    d_def = shaping["default"]
    d_sha = shaping["shaped"]

    labels = ["Défaut", "Shaping\nManhattan"]
    panels = [
        ("Récompense moyenne", [d_def["mean_reward"], d_sha["mean_reward"]], "{:+.1f}", True),
        ("Taux de réussite (%)", [d_def["success_rate"] * 100, d_sha["success_rate"] * 100], "{:.0f}%", True),
        ("Étapes moyennes", [d_def["mean_steps"], d_sha["mean_steps"]], "{:.1f}", False),
        ("Écart-type récompense", [d_def["std_reward"], d_sha["std_reward"]], "{:.1f}", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Impact du reward shaping (Manhattan) — Q-Learning, 2000 épisodes",
        fontsize=13, fontweight="bold",
    )

    for ax, (title, values, fmt, higher_better) in zip(axes.flat, panels):
        bar_colors = [PALETTE[0], PALETTE[1]]
        bars = ax.bar(labels, values, color=bar_colors, width=0.45)
        best_idx = (np.argmax if higher_better else np.argmin)(values)
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(2.5)
        ax.set_title(title, fontsize=11)
        span = abs(max(values) - min(values)) or abs(values[0]) or 1
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + span * 0.04,
                fmt.format(v),
                ha="center", va="bottom", fontsize=11, fontweight="bold",
            )
        if min(values) < 0:
            ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _save(fig, out_dir, "fig5_reward_shaping", no_pdf)


# ── Figure 6: Training efficiency scatter ─────────────────────────────────────

def fig_training_efficiency(summary: list[dict], out_dir: Path, no_pdf: bool) -> list[Path]:
    """Bubble chart: training time (log) vs mean reward; bubble size = success rate."""
    fig, ax = plt.subplots(figsize=(12, 7))

    for i, d in enumerate(summary):
        name = d["algorithm"]
        x = d["wallclock_train_s"]
        y = d["mean_reward"]
        sr = d["success_rate"]
        color = PALETTE[i % len(PALETTE)]
        ax.scatter(
            x, y,
            s=max(sr * 1200, 120),
            color=color, alpha=0.75,
            edgecolors="white", linewidth=1.5,
            zorder=3,
        )
        ax.annotate(
            name, (x, y),
            textcoords="offset points", xytext=(10, 5),
            fontsize=10, color=color, fontweight="bold",
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("Temps d'entraînement wall-clock — secondes (échelle log)", fontsize=11)
    ax.set_ylabel("Récompense moyenne (évaluation)", fontsize=11)
    ax.set_title(
        "Efficacité d'entraînement : temps vs performance\n"
        "(aire des bulles proportionnelle au taux de réussite)",
        fontsize=12, fontweight="bold",
    )

    for sr_val, lbl in [(0.0, "0 %"), (0.5, "50 %"), (1.0, "100 %")]:
        ax.scatter([], [], s=max(sr_val * 1200, 120), color="gray",
                   alpha=0.65, label=lbl, edgecolors="white")
    ax.legend(title="Taux de réussite", loc="lower right", fontsize=9)

    fig.tight_layout()
    return _save(fig, out_dir, "fig6_training_efficiency", no_pdf)


# ── Figure comparison_heatmap: Algorithms × metrics heatmap ──────────────────

# Metrics displayed: (column, label, higher_is_better, format_string)
_HEATMAP_METRICS = [
    ("mean_reward",       "Reward\nmoyen",      True,  "{:+.1f}"),
    ("success_rate",      "Taux de\nréussite",  True,  "{:.0%}"),
    ("mean_steps",        "Steps\nmoyens",      False, "{:.1f}"),
    ("std_reward",        "Écart-type\nreward", False, "{:.1f}"),
    ("wallclock_train_s", "Temps\nentraîn. (s)", False, "{:.1f}"),
]


def fig_comparison_heatmap(summary: list[dict], out_dir: Path, no_pdf: bool) -> list[Path]:
    """Heatmap algorithms × metrics with normalised colouring and raw value annotations.

    Each metric is normalised to [0, 1] where 1 = best performer.  Lower-is-better
    metrics are inverted before normalisation so the RdYlGn colormap is consistent:
    green = good, red = bad.  Raw (un-normalised) values are printed in each cell.
    Exports to figures/comparison_heatmap.png.
    """
    df = pd.DataFrame(summary).set_index("algorithm")

    norm_matrix = pd.DataFrame(index=df.index)
    annot_matrix = pd.DataFrame(index=df.index)

    for col, label, higher_better, fmt in _HEATMAP_METRICS:
        if col not in df.columns:
            continue
        raw = df[col].astype(float)
        lo, hi = raw.min(), raw.max()
        if hi == lo:
            normalised = pd.Series(1.0, index=raw.index)
        elif higher_better:
            normalised = (raw - lo) / (hi - lo)
        else:
            normalised = (hi - raw) / (hi - lo)
        norm_matrix[label] = normalised
        annot_matrix[label] = raw.map(fmt.format)

    fig, ax = plt.subplots(figsize=(max(10, len(norm_matrix.columns) * 2), max(5, len(norm_matrix) * 1.2)))

    sns.heatmap(
        norm_matrix,
        ax=ax,
        cmap="RdYlGn",
        vmin=0, vmax=1,
        annot=annot_matrix,
        fmt="",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Score normalisé (1 = meilleur)", "shrink": 0.8},
        annot_kws={"size": 11, "weight": "bold"},
    )

    ax.set_title(
        "Comparaison des algorithmes — métriques agrégées\n"
        "(vert = meilleur, rouge = moins bon)",
        fontsize=13, fontweight="bold", pad=14,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10, rotation=0)

    fig.tight_layout()
    return _save(fig, out_dir, "comparison_heatmap", no_pdf)


# ── Figure steps_distribution: Steps histogram per algorithm ──────────────────

def fig_steps_hist(raw_eval: dict, out_dir: Path, no_pdf: bool) -> list[Path]:
    """Overlaid normalised histograms of per-episode step counts.

    One histogram per algorithm, bins chosen via Sturges' rule on the combined
    dataset (capped to the 0-1000 range).  Each histogram is normalised to
    density so distributions are comparable regardless of episode counts.
    A vertical dashed line marks the mean of each algorithm.
    Exports to figures/steps_distribution.png.
    """
    algo_steps = {
        algo: np.array(data.get("steps", []), dtype=float)
        for algo, data in raw_eval.items()
        if data.get("steps")
    }
    if not algo_steps:
        print("  fig_steps_hist — SKIPPED (no steps data in raw_eval.json)")
        return []

    all_steps = np.concatenate(list(algo_steps.values()))
    n_bins = max(int(np.ceil(np.log2(len(all_steps)) + 1)), 10)
    bins = np.linspace(0, 1000, n_bins + 1)

    fig, ax = plt.subplots(figsize=(13, 7))

    for i, (name, steps) in enumerate(algo_steps.items()):
        color = PALETTE[i % len(PALETTE)]
        clipped = np.clip(steps, 0, 1000)
        ax.hist(
            clipped,
            bins=bins,
            density=True,
            alpha=0.45,
            color=color,
            label=name,
            edgecolor="white",
            linewidth=0.4,
        )
        mean_val = float(np.mean(clipped))
        ax.axvline(
            mean_val,
            color=color,
            linewidth=1.8,
            linestyle="--",
            alpha=0.9,
        )
        ax.text(
            mean_val + 8,
            0.97 - i * 0.07,
            f"μ={mean_val:.0f}",
            color=color,
            fontsize=8,
            fontweight="bold",
            va="top",
            transform=ax.get_xaxis_transform(),
        )

    ax.set_xlim(0, 1000)
    ax.set_xlabel("Nombre de steps par épisode", fontsize=11)
    ax.set_ylabel("Densité", fontsize=11)
    ax.set_title(
        "Distribution des steps par épisode d'évaluation",
        fontsize=13, fontweight="bold",
    )
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    return _save(fig, out_dir, "steps_distribution", no_pdf)


# ── Figure reward_curve: Reward vs Episodes learning curves ───────────────────

def fig_reward_curve(
    train_curves: dict[str, list[float]],
    out_dir: Path,
    no_pdf: bool,
    window: int = 10,
    palette: list | None = None,
    style: str = "whitegrid",
) -> list[Path]:
    """Smoothed reward-vs-episode learning curves, one line per algorithm.

    Loads per-episode training rewards and applies a rolling mean (window=10 by
    default).  Shaded bands show ±0.5 σ.  Best-reward episode is annotated for
    each curve.  Exports to figures/reward_curve.png (+ PDF unless no_pdf).
    """
    active = {k: v for k, v in train_curves.items() if v}
    if not active:
        print("  fig_reward_curve — SKIPPED (no training curves)")
        return []

    colors = palette or sns.color_palette("colorblind", n_colors=len(active))
    sns.set_style(style)

    fig, ax = plt.subplots(figsize=(14, 7))

    for i, (name, rewards) in enumerate(active.items()):
        arr = np.array(rewards, dtype=float)
        color = colors[i % len(colors)]
        smoothed = pd.Series(arr).rolling(window, min_periods=1).mean().values
        std = pd.Series(arr).rolling(window, min_periods=1).std().fillna(0).values
        x = np.arange(len(smoothed))

        ax.plot(x, smoothed, label=name, color=color, linewidth=2)
        ax.fill_between(x, smoothed - 0.5 * std, smoothed + 0.5 * std,
                        alpha=0.15, color=color)

        best_ep = int(np.argmax(smoothed))
        best_val = smoothed[best_ep]
        ax.annotate(
            f"{best_val:.1f}",
            xy=(best_ep, best_val),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8,
            color=color,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
        )

    ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.4)
    ax.set_xlabel("Épisode d'entraînement", fontsize=11)
    ax.set_ylabel(f"Récompense (moyenne glissante, fenêtre={window})", fontsize=11)
    ax.set_title(
        "Courbes d'apprentissage — reward vs épisodes",
        fontsize=13, fontweight="bold",
    )
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
    return _save(fig, out_dir, "reward_curve", no_pdf)


# ── Figure 7: Convergence curves ──────────────────────────────────────────────

def fig_convergence(train_curves: dict[str, list[float]], out_dir: Path, no_pdf: bool,
                    window: int = 100) -> list[Path]:
    """Smoothed reward-vs-episode curves with ±0.5σ shaded bands."""
    fig, ax = plt.subplots(figsize=(13, 7))

    for i, (name, rewards) in enumerate(train_curves.items()):
        if not rewards:
            continue
        arr = np.array(rewards, dtype=float)
        color = PALETTE[i % len(PALETTE)]
        if len(arr) >= window:
            smoothed = pd.Series(arr).rolling(window, min_periods=1).mean().values
            std = pd.Series(arr).rolling(window, min_periods=1).std().fillna(0).values
            x = np.arange(len(smoothed))
            ax.plot(x, smoothed, label=name, color=color, linewidth=2)
            ax.fill_between(x, smoothed - 0.5 * std, smoothed + 0.5 * std,
                            alpha=0.15, color=color)
        else:
            ax.plot(arr, label=name, color=color, linewidth=2, alpha=0.7)

    ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.4)
    ax.set_xlabel(f"Épisode d'entraînement", fontsize=11)
    ax.set_ylabel(f"Récompense moyenne (fenêtre glissante = {window})", fontsize=11)
    ax.set_title("Courbes de convergence par algorithme", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out_dir, "fig7_convergence", no_pdf)


# ── Console dashboard ──────────────────────────────────────────────────────────

_C = {
    "reset": "\033[0m", "bold": "\033[1m",
    "green": "\033[92m", "red": "\033[91m",
    "yellow": "\033[93m", "cyan": "\033[96m",
    "white": "\033[97m", "gray": "\033[90m", "gold": "\033[33m",
}


def _col(text: str, *keys: str) -> str:
    return "".join(_C[k] for k in keys) + str(text) + _C["reset"]


def print_dashboard(summary: list[dict], shaping: dict | None, grid: list | None) -> None:
    W = 80
    print()
    print(_col("─" * W, "cyan"))
    print(_col("  DASHBOARD — Taxi-v3 Benchmark", "bold", "white"))
    print(_col("─" * W, "cyan"))
    print()

    best_r = max(d["mean_reward"] for d in summary)
    header = f"  {'Algorithme':<18} {'Reward':>9} {'Steps':>8} {'Réussite':>10} {'Train':>10}"
    print(_col(header, "bold", "gray"))
    print(_col("  " + "─" * (W - 2), "gray"))

    for d in summary:
        name = d["algorithm"]
        r = d["mean_reward"]
        st = d["mean_steps"]
        sr = d["success_rate"] * 100
        tr = d["wallclock_train_s"]
        is_best = abs(r - best_r) < 0.01

        r_str = _col(f"{r:>+9.2f}", "green" if r > 0 else "red")
        sr_str = _col(f"{sr:>9.1f}%", "green" if sr == 100 else ("yellow" if sr > 0 else "red"))
        name_str = _col(f"{'★ ' if is_best else '  '}{name:<16}", "gold" if is_best else "white")
        print(f"  {name_str} {r_str}  {st:>8.1f}  {sr_str}  {tr:>8.1f}s")

    if shaping:
        print()
        print(_col("  Reward Shaping — Q-Learning (2000 épisodes)", "bold", "white"))
        print(_col("  " + "─" * (W - 2), "gray"))
        dd, ds = shaping["default"], shaping["shaped"]
        dr = ds["mean_reward"] - dd["mean_reward"]
        dsr = (ds["success_rate"] - dd["success_rate"]) * 100
        dst = ds["mean_steps"] - dd["mean_steps"]
        print(f"  {'':18} {'Défaut':>9} {'Shapé':>9} {'Δ':>9}")
        print(f"  {'Reward moy.':18} {dd['mean_reward']:>+9.2f} {ds['mean_reward']:>+9.2f} {_col(f'{dr:>+9.2f}', 'green' if dr > 0 else 'red')}")
        print(f"  {'Réussite':18} {dd['success_rate']*100:>8.1f}% {ds['success_rate']*100:>8.1f}% {_col(f'{dsr:>+8.1f}%', 'green' if dsr > 0 else 'red')}")
        print(f"  {'Steps moy.':18} {dd['mean_steps']:>9.2f} {ds['mean_steps']:>9.2f} {_col(f'{dst:>+9.2f}', 'green' if dst < 0 else 'red')}")

    if grid:
        df = pd.DataFrame(grid)
        best = df.loc[df["mean_reward"].idxmax()]
        print()
        print(_col("  Grid Search — Meilleurs hyperparamètres (Q-Learning, 2000 épisodes)", "bold", "white"))
        print(_col("  " + "─" * (W - 2), "gray"))
        reward_str = _col(f"{best['mean_reward']:+.2f}", "green")
        success_str = _col(f"{best['success_rate']*100:.0f}%", "green")
        print(f"  α={best['alpha']}  γ={best['gamma']}  →  reward={reward_str}  réussite={success_str}")

    print()
    print(_col("─" * W, "cyan"))
    print()


# ── Report integration ─────────────────────────────────────────────────────────

FIGURES_SECTION = """
## 11. Annexe — Figures de benchmark haute résolution

Les figures suivantes sont générées automatiquement par `src/benchmarking/generate_figures.py`
à partir des données JSON de `results/` et exportées dans `figures/` (PNG 300 DPI + PDF).

| Fichier | Description |
| ------- | ----------- |
| `figures/fig1_algo_comparison.png` | Comparaison multi-métriques des 5 algorithmes (reward, réussite, steps, temps d'entraînement) |
| `figures/fig2_reward_distribution.png` | Distribution des récompenses d'évaluation — violin + strip plot par algorithme |
| `figures/fig3_steps_distribution.png` | Distribution du nombre d'étapes — moyenne ± écart-type et comparaison moyenne/médiane |
| `figures/fig4_hparam_heatmaps.png` | Heatmaps de la grille (α × γ) : reward, taux de réussite, steps |
| `figures/fig5_reward_shaping.png` | Impact du reward shaping Manhattan — comparaison 4 métriques |
| `figures/fig6_training_efficiency.png` | Bubble chart : temps d'entraînement vs performance (aire ∝ réussite) |
| `figures/fig7_convergence.png` | Courbes de convergence reward vs épisode avec bandes ±0,5σ |

**Reproductibilité** :

```bash
# Générer toutes les figures (depuis les JSON existants, sans réentraîner)
python -m src.benchmarking.generate_figures --output figures/

# Afficher le dashboard console
python -m src.benchmarking.generate_figures --dashboard

# Régénérer les données de convergence (nécessite un benchmark complet)
python -m src.benchmarking.run_benchmark --train-episodes 5000 --eval-episodes 100
```
"""


def update_report(report_path: Path, figures_section: str) -> None:
    text = report_path.read_text(encoding="utf-8")
    marker = "## 11. Annexe — Figures"
    if marker in text:
        # Replace existing section
        idx = text.index(marker)
        text = text[:idx] + figures_section.lstrip("\n")
    else:
        text = text.rstrip() + "\n" + figures_section
    report_path.write_text(text, encoding="utf-8")
    print(f"[updated] {report_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Generate benchmark figures → figures/")
    parser.add_argument("--results", default="results", help="Results directory (default: results/)")
    parser.add_argument("--output", default="figures", help="Output directory (default: figures/)")
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF export")
    parser.add_argument("--dashboard", action="store_true", help="Print ANSI console dashboard")
    parser.add_argument("--update-report", metavar="REPORT", help="Append figures section to given .md file")
    args = parser.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.output)

    # ── Load data ──────────────────────────────────────────────────────────────
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        print(f"ERROR: {summary_path} not found. Run run_benchmark.py first.", file=sys.stderr)
        return 1

    with open(summary_path) as f:
        summary: list[dict] = json.load(f)

    raw_eval: dict = {}
    raw_eval_path = results_dir / "raw_eval.json"
    if raw_eval_path.exists():
        with open(raw_eval_path) as f:
            raw_eval = json.load(f)

    grid_data: list[dict] | None = None
    grid_path = results_dir / "grid_alpha_gamma.json"
    if grid_path.exists():
        with open(grid_path) as f:
            grid_data = json.load(f)

    shaping: dict | None = None
    shaping_path = results_dir / "reward_shaping_comparison.json"
    if shaping_path.exists():
        with open(shaping_path) as f:
            shaping = json.load(f)

    train_curves: dict[str, list[float]] | None = None
    curves_path = results_dir / "train_curves.json"
    if curves_path.exists():
        with open(curves_path) as f:
            train_curves = json.load(f)

    # ── Generate figures ───────────────────────────────────────────────────────
    total_saved: list[Path] = []
    fmt_ext = "PNG" + ("" if args.no_pdf else " + PDF")
    print(f"\nGenerating figures ({fmt_ext}, {DPI} DPI) → {out_dir}/")
    print("=" * 60)

    def _report(label: str, paths: list[Path]) -> None:
        for p in paths:
            print(f"  {label:<50} {p}")
        total_saved.extend(paths)

    print("1/10  Algorithm comparison")
    _report("fig1_algo_comparison", fig_algo_comparison(summary, out_dir, args.no_pdf))

    print("2/10  Comparison heatmap")
    _report("comparison_heatmap", fig_comparison_heatmap(summary, out_dir, args.no_pdf))

    if raw_eval:
        print("3/10  Reward distribution")
        _report("fig2_reward_distribution", fig_reward_distribution(raw_eval, out_dir, args.no_pdf))
        print("4/10  Steps histogram")
        _report("steps_distribution", fig_steps_hist(raw_eval, out_dir, args.no_pdf))
    else:
        print("3/10  Reward distribution — SKIPPED (raw_eval.json not found)")
        print("4/10  Steps histogram — SKIPPED (raw_eval.json not found)")

    print("5/10  Steps distribution (bar)")
    _report("fig3_steps_distribution", fig_steps_distribution(summary, out_dir, args.no_pdf))

    if grid_data:
        print("6/10  Hyperparameter heatmaps")
        _report("fig4_hparam_heatmaps", fig_hparam_heatmaps(grid_data, out_dir, args.no_pdf))
    else:
        print("6/10  Hyperparameter heatmaps — SKIPPED (grid_alpha_gamma.json not found)")

    if shaping:
        print("7/10  Reward shaping comparison")
        _report("fig5_reward_shaping", fig_reward_shaping(shaping, out_dir, args.no_pdf))
    else:
        print("7/10  Reward shaping — SKIPPED (reward_shaping_comparison.json not found)")

    print("8/10  Training efficiency scatter")
    _report("fig6_training_efficiency", fig_training_efficiency(summary, out_dir, args.no_pdf))

    if train_curves:
        print("9/10  Convergence curves")
        active = {n: r for n, r in train_curves.items() if r}
        _report("fig7_convergence", fig_convergence(active, out_dir, args.no_pdf))
        print("10/10  Reward curve (learning curves, window=10)")
        _report("reward_curve", fig_reward_curve(active, out_dir, args.no_pdf))
    else:
        print("9/10  Convergence curves — SKIPPED (train_curves.json not found; re-run run_benchmark.py)")
        print("10/10  Reward curve — SKIPPED (train_curves.json not found; re-run run_benchmark.py)")

    n_png = sum(1 for p in total_saved if p.suffix == ".png")
    n_pdf = sum(1 for p in total_saved if p.suffix == ".pdf")
    print(f"\n{'─'*60}")
    print(f"  Done: {n_png} PNG" + (f" + {n_pdf} PDF" if n_pdf else "") + f" files in {out_dir}/")
    print(f"{'─'*60}")

    if args.dashboard:
        print_dashboard(summary, shaping, grid_data)

    if args.update_report:
        report_path = Path(args.update_report)
        if not report_path.exists():
            print(f"WARNING: {report_path} not found, skipping report update.", file=sys.stderr)
        else:
            update_report(report_path, FIGURES_SECTION)

    return 0


if __name__ == "__main__":
    sys.exit(main())
