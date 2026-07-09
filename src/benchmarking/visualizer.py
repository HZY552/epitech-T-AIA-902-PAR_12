from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .metrics import AgentMetrics, smooth_curve

sns.set_theme(style="whitegrid", context="talk")
PALETTE = sns.color_palette("colorblind")


def plot_convergence(
    train_rewards: dict[str, list[float]],
    output_path: str,
    window: int = 100,
):
    """One smoothed reward curve per algorithm."""
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (name, rewards) in enumerate(train_rewards.items()):
        smoothed = smooth_curve(rewards, window=window)
        x = np.arange(len(smoothed)) + (len(rewards) - len(smoothed))
        ax.plot(x, smoothed, label=name, color=PALETTE[i % len(PALETTE)], linewidth=2)
    ax.set_xlabel("Episode d'entraînement")
    ax.set_ylabel(f"Récompense moyenne (fenêtre glissante = {window})")
    ax.set_title("Courbe de convergence par algorithme")
    ax.legend(loc="lower right")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_eval_comparison(metrics_list: list[AgentMetrics], output_path: str):
    """Bar chart comparing eval reward, steps, and success rate."""
    names = [m.algorithm for m in metrics_list]
    rewards = [m.mean_reward for m in metrics_list]
    steps = [m.mean_steps for m in metrics_list]
    success = [m.success_rate * 100 for m in metrics_list]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    axes[0].bar(names, rewards, color=PALETTE[: len(names)])
    axes[0].set_title("Récompense moyenne (évaluation)")
    axes[0].set_ylabel("Reward")
    axes[0].axhline(0, color="black", linewidth=0.6)

    axes[1].bar(names, steps, color=PALETTE[: len(names)])
    axes[1].set_title("Étapes moyennes par épisode")
    axes[1].set_ylabel("Steps")

    axes[2].bar(names, success, color=PALETTE[: len(names)])
    axes[2].set_title("Taux de réussite (%)")
    axes[2].set_ylabel("Success rate")
    axes[2].set_ylim(0, 105)

    for ax in axes:
        for label in ax.get_xticklabels():
            label.set_rotation(20)
            label.set_ha("right")

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_reward_distribution(
    eval_rewards: dict[str, list[float]],
    output_path: str,
):
    """Box plot of per-episode evaluation rewards."""
    names = list(eval_rewards.keys())
    data = [eval_rewards[n] for n in names]

    fig, ax = plt.subplots(figsize=(11, 6))
    bp = ax.boxplot(data, labels=names, patch_artist=True, showmeans=True)
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Récompense par épisode")
    ax.set_title("Distribution des récompenses (évaluation)")
    for label in ax.get_xticklabels():
        label.set_rotation(20)
        label.set_ha("right")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_qtable_heatmap(q_table: np.ndarray, output_path: str, title: str = "Q-table"):
    """Heatmap of state-action values for tabular agents (500 x 6)."""
    fig, ax = plt.subplots(figsize=(7, 14))
    sns.heatmap(
        q_table,
        cmap="viridis",
        cbar_kws={"label": "Q(s, a)"},
        xticklabels=["South", "North", "East", "West", "Pickup", "Dropoff"],
        yticklabels=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Action")
    ax.set_ylabel("État (0..499)")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_training_time(train_times: dict[str, float], output_path: str):
    """Bar chart of wall-clock training cost per algorithm (log scale).

    Highlights the central trade-off of the project: DQN reaches the same
    final policy as tabular Q-Learning but costs ~70x more to train.
    """
    names = list(train_times.keys())
    # Clamp for the log axis; keep the true value for the annotation.
    times = [max(float(train_times[n]), 1e-3) for n in names]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(names, times, color=PALETTE[: len(names)])
    ax.set_yscale("log")
    ax.set_ylabel("Temps d'entraînement (s, échelle log)")
    ax.set_title("Coût d'entraînement par algorithme")
    for bar, name in zip(bars, names):
        real = float(train_times[name])
        label = f"{real:.1f}s" if real >= 1 else f"{real:.2f}s"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=12,
        )
    for label in ax.get_xticklabels():
        label.set_rotation(20)
        label.set_ha("right")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_reward_histograms(
    eval_rewards: dict[str, list[float]],
    output_path: str,
    bins: int = 25,
):
    """Small-multiples histogram of per-episode evaluation rewards.

    Makes the Monte Carlo bimodality explicit (a cluster near the optimum and
    a cluster of truncated failures) versus the unimodal TD/DQN agents.
    """
    names = list(eval_rewards.keys())
    n = len(names)
    ncols = min(3, n)
    nrows = ceil(n / ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 4.2 * nrows), squeeze=False
    )
    for i, name in enumerate(names):
        ax = axes[i // ncols][i % ncols]
        data = np.asarray(eval_rewards[name], dtype=np.float64)
        ax.hist(
            data,
            bins=bins,
            color=PALETTE[i % len(PALETTE)],
            alpha=0.8,
            edgecolor="white",
        )
        mean_v = float(data.mean())
        med_v = float(np.median(data))
        ax.axvline(mean_v, color="red", linestyle="--", linewidth=1.5,
                   label=f"moyenne = {mean_v:.1f}")
        ax.axvline(med_v, color="black", linestyle=":", linewidth=1.5,
                   label=f"médiane = {med_v:.1f}")
        ax.set_title(name)
        ax.set_xlabel("Récompense (épisode)")
        ax.set_ylabel("Fréquence")
        ax.legend(fontsize=9)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle(
        "Distribution des récompenses en évaluation "
        "(bimodalité Monte Carlo vs agents unimodaux)",
        y=1.0,
    )
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_hparam_sweep(
    sweep: dict[float, list[float]],
    param_name: str,
    output_path: str,
    window: int = 100,
):
    """Convergence curves for a sweep over a single hyperparameter."""
    fig, ax = plt.subplots(figsize=(11, 6))
    keys = sorted(sweep.keys())
    for i, k in enumerate(keys):
        rewards = sweep[k]
        smoothed = smooth_curve(rewards, window=window)
        x = np.arange(len(smoothed)) + (len(rewards) - len(smoothed))
        ax.plot(x, smoothed, label=f"{param_name}={k}", color=PALETTE[i % len(PALETTE)], linewidth=2)
    ax.set_xlabel("Épisode")
    ax.set_ylabel(f"Récompense moyenne (fenêtre = {window})")
    ax.set_title(f"Sensibilité au paramètre {param_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
