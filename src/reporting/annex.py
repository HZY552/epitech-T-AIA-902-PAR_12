"""Optional benchmark annex: loads results/ artifacts when they exist."""

from __future__ import annotations

import base64
import json
from pathlib import Path


def _b64_png(path: Path) -> str | None:
    if not path.is_file():
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _load_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None


def load_annex(results_dir: str = "results") -> dict | None:
    """Collect the benchmark artifacts present in results_dir.

    Every key degrades to None (or [] for qtables) when its file is missing,
    so the template can include each block independently. Returns None when
    nothing at all is available.
    """
    root = Path(results_dir)
    annex = {
        "summary": _load_json(root / "summary.json"),
        "convergence_png": _b64_png(root / "convergence.png"),
        "distribution_png": _b64_png(root / "reward_distribution.png"),
        "sweep_png": _b64_png(root / "sweep_epsilon_decay.png"),
        "grid": _load_json(root / "grid_alpha_gamma.json"),
        "grid_png": _b64_png(root / "grid_alpha_gamma.png"),
        "shaping": _load_json(root / "reward_shaping_comparison.json"),
        "shaping_png": _b64_png(root / "reward_shaping_convergence.png"),
        "multi": _load_json(root / "multi_summary.json"),
        "multi_png": _b64_png(root / "multi_convergence.png"),
        "qtables": [
            {"name": p.stem.replace("qtable_", ""), "b64": _b64_png(p)}
            for p in sorted(root.glob("qtable_*.png"))
        ],
    }
    has_content = any(
        value for key, value in annex.items() if key != "qtables"
    ) or bool(annex["qtables"])
    return annex if has_content else None
