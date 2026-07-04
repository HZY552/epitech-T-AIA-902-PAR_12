# Rapport HTML interactif post-entraînement — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Un flag CLI `--report` qui génère, après train+eval, un fichier HTML unique, autonome et interactif (Chart.js) avec métriques, hyperparamètres, courbes et commande de reproduction.

**Architecture:** Nouveau module `src/reporting/` : fonctions pures de préparation de données (sous-échantillonnage, histogramme, options de lissage) + `generate_report()` qui rend un template Jinja2 dans lequel sont inlinés le source Chart.js (vendored) et les séries en JSON. `main.py` appelle `generate_report` après l'évaluation si `--report` est passé. Aucune modification de `Trainer` ni du `visualizer`.

**Tech Stack:** Python 3.10+, Jinja2 (déjà installé via Flask), Chart.js 4.4.1 (vendored, même version que le dashboard web), numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-07-04-training-report-design.md`

## Global Constraints

- **Aucune nouvelle dépendance pip** — Jinja2 vient de Flask 3.1.2 (jinja2 3.1.6 installé), numpy déjà présent.
- **Chart.js épinglé à 4.4.1** (version identique à `src/web/templates/base.html`), vendored dans `src/reporting/vendor/chart.umd.min.js`, inliné dans chaque rapport (hors-ligne).
- **Un seul fichier HTML de sortie**, aucune écriture annexe hors `results/reports/`.
- **Texte du rapport en français** (cohérent avec le reste du projet).
- **Sous-échantillonnage : max 2 000 points par série** embarquée.
- Toutes les commandes s'exécutent depuis la racine du repo avec `venv/bin/python` (le venv existe déjà, deps installées).
- Les rapports générés ne sont **pas commités** (`results/reports/` ajouté au `.gitignore`).
- Comportement CLI **strictement inchangé** sans `--report`.

---

### Task 1: Squelette du module + vendoring Chart.js

**Files:**
- Create: `src/reporting/__init__.py` (vide pour l'instant)
- Create: `src/reporting/vendor/chart.umd.min.js` (téléchargé)
- Create: `tests/test_report_generator.py` (premier test : présence du vendor)
- Modify: `.gitignore` (ignorer les rapports générés)

**Interfaces:**
- Consumes: rien.
- Produces: le fichier vendor `src/reporting/vendor/chart.umd.min.js` que Task 3 lira via `Path(__file__).parent / "vendor" / "chart.umd.min.js"`.

- [ ] **Step 1: Créer les dossiers et l'__init__ vide**

```bash
mkdir -p src/reporting/vendor src/reporting/templates
touch src/reporting/__init__.py
```

- [ ] **Step 2: Télécharger Chart.js 4.4.1 (UMD minifié)**

```bash
curl -fsSL -o src/reporting/vendor/chart.umd.min.js \
  https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js
```

- [ ] **Step 3: Vérifier l'intégrité du fichier téléchargé**

```bash
ls -la src/reporting/vendor/chart.umd.min.js   # attendu: ~200 Ko (203-210 Ko)
grep -c "4.4.1" src/reporting/vendor/chart.umd.min.js   # attendu: >= 1
grep -c "</script" src/reporting/vendor/chart.umd.min.js || echo "OK: pas de </script"
```
Attendu : taille ≈ 205 Ko, version présente, **aucune** occurrence de `</script` (sinon l'inline casserait le HTML — si présent, STOP et signaler).

- [ ] **Step 4: Écrire le test de présence du vendor (failing d'abord n'a pas de sens ici — le fichier vient d'être créé ; le test protège les checkouts futurs)**

Créer `tests/test_report_generator.py` :

```python
from pathlib import Path

VENDOR_CHARTJS = Path("src/reporting/vendor/chart.umd.min.js")


def test_chartjs_vendor_present_and_plausible():
    """Le rapport inline ce fichier : un checkout sans lui produirait des rapports cassés."""
    assert VENDOR_CHARTJS.is_file()
    source = VENDOR_CHARTJS.read_text(encoding="utf-8")
    assert len(source) > 100_000          # UMD minifié ~205 Ko
    assert "4.4.1" in source              # version épinglée (= dashboard web)
    assert "</script" not in source       # sinon impossible à inliner dans <script>
```

- [ ] **Step 5: Lancer le test**

Run: `venv/bin/python -m pytest tests/test_report_generator.py -v`
Expected: `1 passed`

- [ ] **Step 6: Ignorer les rapports générés**

Ajouter à la fin de `.gitignore` :

```
# Generated training reports
results/reports/
```

- [ ] **Step 7: Commit**

```bash
git add src/reporting/ tests/test_report_generator.py .gitignore
git commit -m "feat(reporting): scaffold module + vendor Chart.js 4.4.1"
```

---

### Task 2: Fonctions pures de préparation des données (TDD)

**Files:**
- Create: `src/reporting/report_generator.py`
- Test: `tests/test_report_generator.py` (ajout)

**Interfaces:**
- Consumes: `src.benchmarking.metrics.compute_metrics(algorithm, rewards, steps, times, max_steps) -> AgentMetrics` ; `src.utils.config.Config` (champs : `mode`, `algorithm`, `train_episodes`, `test_episodes`, `max_steps_per_episode`, `reward_mode`, `time_budget`, `learning_rate`, `discount_factor`, `epsilon`, `epsilon_decay`, `epsilon_min`, `dqn_learning_rate`, `dqn_hidden_dim`, `dqn_batch_size`, `dqn_buffer_size`, `dqn_min_buffer`, `dqn_target_update`, `dqn_train_freq`, `device`).
- Produces (utilisées par Task 3) :
  - `_slugify(label: str) -> str`
  - `_series_payload(values: list, max_points: int = 2000) -> dict`  # {"x": list[int], "y": list[float], "total": int}
  - `_histogram(values: list, bins: int = 20) -> dict`  # {"labels": list[str], "counts": list[int]}
  - `_smoothing_options(n_episodes: int) -> dict`  # {"options": list[int], "default": int}
  - `_metrics_or_none(label: str, results: dict, max_steps: int) -> AgentMetrics | None`
  - `_metrics_rows(train_m, eval_m) -> list[dict]`  # [{"label","train","eval"}] chaînes préformatées
  - `_hyperparam_rows(config: Config) -> list[dict]`  # [{"label","value"}]
  - `_repro_command(config: Config) -> str`
  - Constantes : `MAX_POINTS = 2000`, `SMOOTHING_CHOICES = [10, 50, 100, 200]`

- [ ] **Step 1: Écrire les tests (failing)**

Ajouter à `tests/test_report_generator.py` :

```python
import pytest

from src.reporting.report_generator import (
    _histogram,
    _hyperparam_rows,
    _metrics_or_none,
    _metrics_rows,
    _repro_command,
    _series_payload,
    _slugify,
    _smoothing_options,
    MAX_POINTS,
)
from src.utils.config import Config


def _fake_results(n: int, base: float = -100.0) -> dict:
    return {
        "rewards": [base + i * 0.1 for i in range(n)],
        "steps": [200 - (i % 50) for i in range(n)],
        "times": [0.001] * n,
    }


def test_slugify():
    assert _slugify("Q-Learning") == "q-learning"
    assert _slugify("Deep Q-Learning (DQN)") == "deep-q-learning-dqn"
    assert _slugify("***") == "run"


def test_series_payload_small_series_kept_intact():
    payload = _series_payload([1.0, 2.0, 3.0])
    assert payload == {"x": [1, 2, 3], "y": [1.0, 2.0, 3.0], "total": 3}


def test_series_payload_downsamples_long_series():
    values = list(range(5000))
    payload = _series_payload(values)
    assert payload["total"] == 5000
    assert len(payload["y"]) == MAX_POINTS
    assert payload["x"][0] == 1
    assert payload["x"][-1] == 5000
    # strictement croissant (pas de doublons d'épisodes)
    assert all(a < b for a, b in zip(payload["x"], payload["x"][1:]))
    # y[i] correspond bien à values[x[i]-1]
    assert payload["y"][0] == 0.0
    assert payload["y"][-1] == 4999.0


def test_smoothing_options_large_run():
    result = _smoothing_options(5000)
    assert result["options"] == [10, 50, 100, 200]
    assert result["default"] == 200  # plus grande option <= 5000/5


def test_smoothing_options_medium_run():
    result = _smoothing_options(100)
    assert result["options"] == [10, 50, 100]
    assert result["default"] == 10  # seule option <= 100/5


def test_smoothing_options_tiny_run():
    result = _smoothing_options(3)
    assert result["options"] == [1]
    assert result["default"] == 1


def test_histogram_counts_sum_to_n():
    hist = _histogram([1.0, 1.0, 2.0, 10.0], bins=3)
    assert sum(hist["counts"]) == 4
    assert len(hist["labels"]) == len(hist["counts"]) == 3


def test_histogram_empty():
    assert _histogram([]) == {"labels": [], "counts": []}


def test_metrics_or_none():
    assert _metrics_or_none("X", {"rewards": [], "steps": [], "times": []}, 200) is None
    m = _metrics_or_none("X", _fake_results(10), 200)
    assert m is not None and m.n_episodes == 10


def test_metrics_rows_placeholder_when_no_train():
    eval_m = _metrics_or_none("X", _fake_results(10, base=5.0), 200)
    rows = _metrics_rows(None, eval_m)
    assert all(r["train"] == "—" for r in rows)
    labels = [r["label"] for r in rows]
    assert "Récompense moyenne" in labels
    assert "Taux de réussite" in labels


def test_hyperparam_rows_by_algorithm():
    tabular = _hyperparam_rows(Config(algorithm="q-learning"))
    labels = [r["label"] for r in tabular]
    assert "Learning rate (alpha)" in labels
    assert "Hidden dim" not in labels

    dqn = _hyperparam_rows(Config(algorithm="dqn"))
    dqn_labels = [r["label"] for r in dqn]
    assert "Hidden dim" in dqn_labels
    assert "Device" in dqn_labels

    random_rows = _hyperparam_rows(Config(algorithm="random"))
    random_labels = [r["label"] for r in random_rows]
    assert "Learning rate (alpha)" not in random_labels


def test_repro_command_uses_real_cli_flags():
    cmd = _repro_command(Config(algorithm="q-learning", train_episodes=500, test_episodes=50))
    assert cmd.startswith("python -m src.main")
    assert "--algorithm q-learning" in cmd
    assert "--train-episodes 500" in cmd
    assert "--lr 0.1" in cmd
    assert "--epsilon-decay 0.995" in cmd
    assert "--report" in cmd

    cmd_random = _repro_command(Config(algorithm="random"))
    assert "--lr" not in cmd_random
```

- [ ] **Step 2: Vérifier que les tests échouent**

Run: `venv/bin/python -m pytest tests/test_report_generator.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.reporting.report_generator'` (le test vendor de Task 1 passe toujours).

- [ ] **Step 3: Implémenter les helpers**

Créer `src/reporting/report_generator.py` :

```python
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
```

- [ ] **Step 4: Vérifier que les tests passent**

Run: `venv/bin/python -m pytest tests/test_report_generator.py -v`
Expected: tous PASS (13 tests).

- [ ] **Step 5: Commit**

```bash
git add src/reporting/report_generator.py tests/test_report_generator.py
git commit -m "feat(reporting): data-prep helpers (downsampling, histogram, smoothing, repro command)"
```

---

### Task 3: Template Jinja2 + generate_report (TDD)

**Files:**
- Create: `src/reporting/templates/report.html`
- Modify: `src/reporting/report_generator.py` (ajout de `generate_report`)
- Modify: `src/reporting/__init__.py` (export)
- Test: `tests/test_report_generator.py` (ajout)

**Interfaces:**
- Consumes: tous les helpers de Task 2, le vendor de Task 1, `jinja2.Environment`.
- Produces: `generate_report(algo_label: str, config: Config, train_results: dict, eval_results: dict, output_dir: str = "results/reports") -> Path` — exportée par `src.reporting`. `train_results`/`eval_results` sont les dicts `{"rewards", "steps", "times"}` de `Trainer.train()`/`evaluate()`.
- IDs stables dans le HTML (utilisés par les tests et le JS) : `chart-convergence`, `chart-steps`, `chart-eval-hist`, `smoothing-select`, et le marqueur JS `const DATA =`.

- [ ] **Step 1: Écrire les tests (failing)**

Ajouter à `tests/test_report_generator.py` :

```python
from src.reporting import generate_report


def test_generate_report_creates_named_file(tmp_path):
    path = generate_report(
        algo_label="Tabular Q-Learning",
        config=Config(algorithm="q-learning", train_episodes=50, test_episodes=10),
        train_results=_fake_results(50),
        eval_results=_fake_results(10, base=5.0),
        output_dir=str(tmp_path),
    )
    assert path.is_file()
    assert path.parent == tmp_path
    import re as _re
    assert _re.fullmatch(r"q-learning_\d{8}-\d{6}\.html", path.name)


def test_generate_report_html_content(tmp_path):
    path = generate_report(
        algo_label="Tabular Q-Learning",
        config=Config(algorithm="q-learning", train_episodes=50, test_episodes=10),
        train_results=_fake_results(50),
        eval_results=_fake_results(10, base=5.0),
        output_dir=str(tmp_path),
    )
    html = path.read_text(encoding="utf-8")
    # contenu
    assert "Tabular Q-Learning" in html
    assert "Récompense moyenne" in html
    assert "python -m src.main" in html          # commande de reproduction
    # interactivité : données inline + Chart.js inline + les 3 canvas + select
    assert "const DATA =" in html
    assert '"total": 50' in html or '"total":50' in html
    assert "4.4.1" in html                        # Chart.js inliné
    assert 'id="chart-convergence"' in html
    assert 'id="chart-steps"' in html
    assert 'id="chart-eval-hist"' in html
    assert 'id="smoothing-select"' in html


def test_generate_report_empty_train_no_crash(tmp_path):
    path = generate_report(
        algo_label="Tabular Q-Learning",
        config=Config(algorithm="q-learning", train_episodes=0, test_episodes=10),
        train_results={"rewards": [], "steps": [], "times": []},
        eval_results=_fake_results(10, base=5.0),
        output_dir=str(tmp_path),
    )
    html = path.read_text(encoding="utf-8")
    assert "Aucune donnée d'entraînement" in html
    assert "—" in html                            # colonnes train vides


def test_generate_report_small_run(tmp_path):
    path = generate_report(
        algo_label="Random (Brute-force)",
        config=Config(algorithm="random", train_episodes=10, test_episodes=5),
        train_results=_fake_results(10),
        eval_results=_fake_results(5),
        output_dir=str(tmp_path),
    )
    assert path.is_file()


def test_generate_report_downsamples_embedded_series(tmp_path):
    path = generate_report(
        algo_label="Tabular Q-Learning",
        config=Config(algorithm="q-learning", train_episodes=5000, test_episodes=10),
        train_results=_fake_results(5000),
        eval_results=_fake_results(10, base=5.0),
        output_dir=str(tmp_path),
    )
    html = path.read_text(encoding="utf-8")
    assert '"total": 5000' in html or '"total":5000' in html
    assert "sous-échantillonnée" in html          # note affichée
```

- [ ] **Step 2: Vérifier que les tests échouent**

Run: `venv/bin/python -m pytest tests/test_report_generator.py -v`
Expected: FAIL — `ImportError: cannot import name 'generate_report' from 'src.reporting'`.

- [ ] **Step 3: Créer le template**

Créer `src/reporting/templates/report.html` :

```html
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapport — {{ algo_label }}</title>
<script>{{ chartjs_source | safe }}</script>
<style>
:root { --border:#d8dee4; --muted:#57606a; --bg:#f6f8fa; }
* { box-sizing: border-box; }
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0;
       color:#1f2328; background: var(--bg); }
.container { max-width: 960px; margin: 0 auto; padding: 24px 16px 48px; }
header h1 { margin: 0 0 4px; font-size: 1.6rem; }
header .meta { color: var(--muted); margin: 0 0 24px; }
.card { background:#fff; border:1px solid var(--border); border-radius:8px;
        padding:20px; margin-bottom:20px; }
.card h2 { margin-top:0; font-size:1.15rem; }
table { border-collapse: collapse; width:100%; }
th, td { text-align:left; padding:6px 10px; border-bottom:1px solid var(--border); }
th { color:var(--muted); font-weight:600; }
td.num, th.num { text-align:right; font-variant-numeric: tabular-nums; }
code.cmd { display:block; background:#0d1117; color:#e6edf3; padding:12px;
           border-radius:6px; overflow-x:auto; font-size:0.85rem; }
.controls { margin-bottom:8px; color:var(--muted); font-size:0.9rem; }
.note { color:var(--muted); font-size:0.85rem; margin-top:8px; }
.empty { color:var(--muted); font-style:italic; }
canvas { max-width:100%; }
footer { color:var(--muted); font-size:0.85rem; text-align:center; margin-top:32px; }
</style>
</head>
<body>
<div class="container">
<header>
  <h1>Rapport d'entraînement — {{ algo_label }}</h1>
  <p class="meta">Généré le {{ generated_at }} · mode <strong>{{ config.mode }}</strong></p>
</header>

<div class="card">
  <h2>Configuration</h2>
  <table>
    <tbody>
    {% for row in hyperparam_rows %}
      <tr><th>{{ row.label }}</th><td>{{ row.value }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  <p class="note">Commande de reproduction :</p>
  <code class="cmd">{{ repro_command }}</code>
</div>

<div class="card">
  <h2>Métriques</h2>
  <table>
    <thead><tr><th></th><th class="num">Entraînement</th><th class="num">Évaluation</th></tr></thead>
    <tbody>
    {% for row in metrics_rows %}
      <tr><th>{{ row.label }}</th><td class="num">{{ row.train }}</td><td class="num">{{ row.eval }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
</div>

<div class="card">
  <h2>Convergence — récompense par épisode (entraînement)</h2>
  {% if data.train.rewards.y %}
  <div class="controls">Fenêtre de lissage :
    <select id="smoothing-select">
      {% for w in data.smoothing.options %}
      <option value="{{ w }}"{% if w == data.smoothing.default %} selected{% endif %}>{{ w }}</option>
      {% endfor %}
    </select>
  </div>
  <canvas id="chart-convergence" height="120"></canvas>
  {% if data.train.rewards.total > data.train.rewards.y | length %}
  <p class="note">Série sous-échantillonnée : {{ data.train.rewards.y | length }} points affichés
    sur {{ data.train.rewards.total }} épisodes (le lissage s'applique aux points affichés).</p>
  {% endif %}
  {% else %}
  <p class="empty">Aucune donnée d'entraînement.</p>
  {% endif %}
</div>

<div class="card">
  <h2>Steps par épisode (entraînement)</h2>
  {% if data.train.steps.y %}
  <canvas id="chart-steps" height="120"></canvas>
  {% else %}
  <p class="empty">Aucune donnée d'entraînement.</p>
  {% endif %}
</div>

<div class="card">
  <h2>Distribution des récompenses (évaluation)</h2>
  {% if data.evalHist.counts %}
  <canvas id="chart-eval-hist" height="120"></canvas>
  {% else %}
  <p class="empty">Aucune donnée d'évaluation.</p>
  {% endif %}
</div>

<footer>T-AIA-902 — Taxi Driver · Groupe PAR_12 · Epitech MSc Pro 2026</footer>
</div>

<script>
const DATA = {{ data | tojson }};

function movingAverage(values, window) {
  if (window <= 1) return values.slice();
  const out = [];
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= window) sum -= values[i - window];
    out.push(i >= window - 1 ? sum / window : null);
  }
  return out;
}

const charts = {};

function lineChart(canvasId, series, label, color, windowSize) {
  const ctx = document.getElementById(canvasId);
  if (!ctx || !series.y.length) return null;
  return new Chart(ctx, {
    type: "line",
    data: {
      labels: series.x,
      datasets: [
        { label: label + " (brut)", data: series.y, borderColor: color + "33",
          backgroundColor: "transparent", borderWidth: 1, pointRadius: 0 },
        { label: label + " (lissé, fenêtre " + windowSize + ")",
          data: movingAverage(series.y, windowSize),
          borderColor: color, backgroundColor: "transparent", borderWidth: 2, pointRadius: 0 },
      ],
    },
    options: {
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "bottom" } },
      scales: { x: { title: { display: true, text: "Épisode" }, ticks: { maxTicksLimit: 12 } } },
    },
  });
}

const defaultWindow = DATA.smoothing.default;
charts.convergence = lineChart("chart-convergence", DATA.train.rewards, "Récompense", "#0969da", defaultWindow);
charts.steps = lineChart("chart-steps", DATA.train.steps, "Steps", "#8250df", defaultWindow);

const histCtx = document.getElementById("chart-eval-hist");
if (histCtx && DATA.evalHist.counts.length) {
  charts.hist = new Chart(histCtx, {
    type: "bar",
    data: {
      labels: DATA.evalHist.labels,
      datasets: [{ label: "Épisodes", data: DATA.evalHist.counts,
                   backgroundColor: "#1a7f37aa", borderColor: "#1a7f37", borderWidth: 1 }],
    },
    options: {
      animation: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Récompense totale" }, ticks: { maxTicksLimit: 10 } },
        y: { title: { display: true, text: "Nombre d'épisodes" } },
      },
    },
  });
}

const select = document.getElementById("smoothing-select");
if (select) {
  select.addEventListener("change", () => {
    const w = parseInt(select.value, 10);
    [["convergence", DATA.train.rewards, "Récompense"],
     ["steps", DATA.train.steps, "Steps"]].forEach(([key, series, label]) => {
      const chart = charts[key];
      if (!chart) return;
      chart.data.datasets[1].data = movingAverage(series.y, w);
      chart.data.datasets[1].label = label + " (lissé, fenêtre " + w + ")";
      chart.update();
    });
  });
}
</script>
</body>
</html>
```

- [ ] **Step 4: Ajouter generate_report**

Dans `src/reporting/report_generator.py`, ajouter l'import Jinja2 en tête (après `import numpy as np`) :

```python
from jinja2 import Environment, FileSystemLoader, select_autoescape
```

puis ajouter à la fin du fichier :

```python
def generate_report(
    algo_label: str,
    config: Config,
    train_results: dict,
    eval_results: dict,
    output_dir: str = "results/reports",
) -> Path:
    """Render a self-contained interactive HTML report for one train+eval run.

    train_results / eval_results are the {"rewards", "steps", "times"} dicts
    returned by Trainer.train() / Trainer.evaluate(). Returns the report path.
    """
    chartjs_source = _VENDOR_CHARTJS.read_text(encoding="utf-8")

    train_metrics = _metrics_or_none(algo_label, train_results, config.max_steps_per_episode)
    eval_metrics = _metrics_or_none(algo_label, eval_results, config.max_steps_per_episode)

    data = {
        "train": {
            "rewards": _series_payload(train_results.get("rewards", [])),
            "steps": _series_payload(train_results.get("steps", [])),
        },
        "evalHist": _histogram(eval_results.get("rewards", [])),
        "smoothing": _smoothing_options(len(train_results.get("rewards", []))),
    }

    env = Environment(
        loader=FileSystemLoader(_MODULE_DIR / "templates"),
        autoescape=select_autoescape(["html"]),
    )
    html = env.get_template("report.html").render(
        algo_label=algo_label,
        config=config,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        hyperparam_rows=_hyperparam_rows(config),
        metrics_rows=_metrics_rows(train_metrics, eval_metrics),
        repro_command=_repro_command(config),
        data=data,
        chartjs_source=chartjs_source,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{_slugify(config.algorithm)}_{time.strftime('%Y%m%d-%H%M%S')}.html"
    path = out_dir / filename
    path.write_text(html, encoding="utf-8")
    return path
```

Remplacer le contenu de `src/reporting/__init__.py` par :

```python
from src.reporting.report_generator import generate_report

__all__ = ["generate_report"]
```

- [ ] **Step 5: Vérifier que les tests passent**

Run: `venv/bin/python -m pytest tests/test_report_generator.py -v`
Expected: tous PASS (19 tests).
Note : si `'"total": 50' in html or '"total":50' in html` échoue, inspecter le JSON réellement produit par le filtre `tojson` (`grep -o 'const DATA = .\{0,120\}' <fichier>`) et ajuster l'assertion — ne pas modifier le template pour satisfaire le test.

- [ ] **Step 6: Contrôle visuel rapide (généré une fois, ouvert dans le navigateur)**

```bash
venv/bin/python -c "
from src.reporting import generate_report
from src.utils.config import Config
import random
train = {'rewards': [-500 + i * 0.4 + random.uniform(-40, 40) for i in range(1200)],
         'steps': [max(13, 200 - i // 8) for i in range(1200)],
         'times': [0.001] * 1200}
ev = {'rewards': [random.uniform(4, 12) for _ in range(100)],
      'steps': [13] * 100, 'times': [0.0005] * 100}
p = generate_report('Tabular Q-Learning', Config(algorithm='q-learning', train_episodes=1200, test_episodes=100), train, ev, output_dir='/tmp/claude-1000/report-check')
print(p)
"
```
Ouvrir le fichier affiché dans un navigateur : 3 graphiques visibles, tooltips au survol, le select de lissage change la courbe lissée, tableaux remplis. (Vérification humaine ou via l'exécuteur si outil navigateur disponible.)

- [ ] **Step 7: Commit**

```bash
git add src/reporting/ tests/test_report_generator.py
git commit -m "feat(reporting): generate_report + interactive Jinja2/Chart.js template"
```

---

### Task 4: Branchement CLI --report (TDD)

**Files:**
- Modify: `src/main.py` (parser + appel après évaluation)
- Test: `tests/test_report_generator.py` (ajout)

**Interfaces:**
- Consumes: `generate_report` (Task 3), `AVAILABLE_ALGORITHMS` (dict existant dans `src/main.py`).
- Produces: flag CLI `--report` (bool, défaut `False`).

- [ ] **Step 1: Écrire le test parser (failing)**

Ajouter à `tests/test_report_generator.py` :

```python
def test_cli_report_flag():
    from src.main import build_parser
    parser = build_parser()
    base = ["--train-episodes", "10", "--test-episodes", "5"]
    assert parser.parse_args(base).report is False
    assert parser.parse_args(base + ["--report"]).report is True
```

- [ ] **Step 2: Vérifier qu'il échoue**

Run: `venv/bin/python -m pytest tests/test_report_generator.py::test_cli_report_flag -v`
Expected: FAIL — `AttributeError: 'Namespace' object has no attribute 'report'`.

- [ ] **Step 3: Ajouter le flag au parser**

Dans `src/main.py`, dans `build_parser()`, juste avant `return parser` (après le bloc `--device`), ajouter :

```python
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate a self-contained interactive HTML report after evaluation "
        "(written to results/reports/)",
    )
```

- [ ] **Step 4: Brancher l'appel dans main()**

Dans `src/main.py` :

a) Ajouter l'import en tête, après `from src.environment import TaxiEnvironment` :

```python
from src.reporting import generate_report
```

b) Dans `main()`, le `else` de la phase d'entraînement devient (pour que `train_results` existe toujours) :

```python
    else:
        print("\n[1/3] Skipping training phase (--train-episodes 0).")
        train_results = {"rewards": [], "steps": [], "times": []}
```

c) Juste après le bloc :

```python
    # Restore epsilon for display/potential further use
    if hasattr(agent, "epsilon"):
        agent.epsilon = old_epsilon
```

insérer :

```python
    # Generate the interactive HTML report if requested
    if args.report:
        report_path = generate_report(
            algo_label=AVAILABLE_ALGORITHMS.get(config.algorithm, config.algorithm),
            config=config,
            train_results=train_results,
            eval_results=eval_results,
        )
        print(f"\n[*] Rapport HTML généré : {report_path}")
```

- [ ] **Step 5: Vérifier que les tests passent**

Run: `venv/bin/python -m pytest tests/test_report_generator.py -v`
Expected: tous PASS (20 tests).

- [ ] **Step 6: Commit**

```bash
git add src/main.py tests/test_report_generator.py
git commit -m "feat(cli): --report flag generates interactive HTML report after evaluation"
```

---

### Task 5: Vérification end-to-end + documentation

**Files:**
- Modify: `README.md` (usage, tableau d'options, structure)
- Modify: `AGENTS.md` (structure, execution modes)

**Interfaces:**
- Consumes: le flag `--report` (Task 4).
- Produces: rien de programmatique — docs à jour + validation réelle.

- [ ] **Step 1: Run end-to-end réel**

```bash
venv/bin/python -m src.main --algorithm q-learning --train-episodes 800 \
    --test-episodes 100 --display 0 --report
```
Expected: entraînement + éval OK, dernière ligne `[*] Rapport HTML généré : results/reports/q-learning_<timestamp>.html`.

- [ ] **Step 2: Inspecter le fichier généré**

```bash
REPORT=$(ls -t results/reports/*.html | head -1)
grep -c 'id="chart-convergence"' "$REPORT"   # attendu: 1
grep -c "const DATA =" "$REPORT"             # attendu: 1
du -h "$REPORT"                              # attendu: ~250-400 Ko
git status --short results/                  # attendu: rien (gitignoré)
```
Puis ouvrir `$REPORT` dans un navigateur (hors-ligne de préférence) : graphiques interactifs fonctionnels.

- [ ] **Step 3: Mettre à jour README.md**

a) Dans le bloc d'utilisation, après la ligne `python -m src.web.app` / `# Ouvre http://localhost:5001`, ajouter :

```bash
# Rapport HTML interactif du run (métriques, courbes Chart.js, reproduction)
python -m src.main --algorithm q-learning --train-episodes 5000 \
    --test-episodes 100 --display 0 --report
# → results/reports/q-learning_<horodatage>.html (fichier unique, ouvrable hors-ligne)
```

b) Dans le tableau « Principales options CLI », ajouter après la ligne `--time-budget` :

```markdown
| `--report`          | Génère un rapport HTML interactif du run dans `results/reports/` |
```

c) Dans la structure du projet, après le bloc `│   └── web/ ...`, insérer (en respectant l'arborescence existante — `web/` devient `├──` et `reporting/` prend le `└──`) :

```
│   └── reporting/                  # Rapport HTML interactif post-entraînement (--report)
│       ├── report_generator.py     # Préparation données + rendu Jinja2
│       ├── templates/report.html   # Template (Chart.js inliné, autonome)
│       └── vendor/chart.umd.min.js # Chart.js 4.4.1 vendored
```

d) Dans la section « Avancement », ajouter :

```markdown
- ✅ **Rapport HTML interactif** : `--report` génère un fichier autonome (Chart.js inliné) avec métriques train/eval, courbes interactives (lissage ajustable), histogramme d'évaluation et commande de reproduction.
```

- [ ] **Step 4: Mettre à jour AGENTS.md**

a) Structure du projet : mêmes 4 lignes `reporting/` que le README (adaptées à l'arborescence d'AGENTS.md).

b) Section « Execution Modes », après le bloc web dashboard, ajouter :

```bash
# Interactive HTML report for a single run (metrics, Chart.js curves, repro command)
python -m src.main --algorithm q-learning --train-episodes 5000 \
    --test-episodes 100 --display 0 --report
# → results/reports/q-learning_<timestamp>.html (single offline-ready file)
```

- [ ] **Step 5: Suite complète + commit final**

Run: `venv/bin/python -m pytest tests/ -q`
Expected: `67 passed` (47 existants + 20 nouveaux).

```bash
git add README.md AGENTS.md
git commit -m "docs: document --report interactive HTML report"
```

---

## Self-Review (fait à l'écriture du plan)

- **Couverture spec** : §3 architecture → T1-T3 ; §4 API → T3 ; §5 contenu (en-tête T3 template, repro T2/T3, métriques T2/T3, convergence+steps+histogramme T3) ; §6 données/interactivité (downsampling T2, JSON+lissage client T3) ; §7 CLI → T4 ; §8 erreurs (mkdir T3, petits runs T2/T3, train vide T3/T4b, vendor manquant → `read_text` lève FileNotFoundError explicite + test présence T1) ; §9 tests → T1-T4 ; §10 docs → T5. Aucun écart.
- **Placeholders** : aucun — chaque étape contient le code/commande exacts.
- **Cohérence de types** : `generate_report` (T3) consomme les helpers T2 avec les mêmes signatures ; IDs HTML identiques entre template (T3 step 3), JS (T3 step 3) et tests (T3 step 1) ; `build_parser`/`AVAILABLE_ALGORITHMS` vérifiés dans `src/main.py`.
- **Comptes de tests** : T1 = 1, T2 = +12 (13), T3 = +6 (19), T4 = +1 (20) ; suite finale 47 + 20 = 67.

---

# Extension v2 — Annexe benchmark + thème sombre

> Addendum validé (spec §Addendum v2). Trois tâches supplémentaires. Palette sombre
> validée par le validateur dataviz (ALL CHECKS PASS ; WARN CVD 10,3 vert↔jaune couvert
> par les labels d'axe = encodage secondaire).

## Contraintes v2 (s'ajoutent aux Global Constraints)

- Annexe **auto-incluse** : chaque bloc apparaît seulement si ses fichiers `results/*` existent ; aucun flag CLI supplémentaire.
- Thème **sombre unique** : page `#0d0d0d`, surface `#1a1a19`, encres `#ffffff`/`#c3c2b7`/`#898781`, grille `#2c2c2a`, bordure `rgba(255,255,255,.10)`.
- Séries catégorielles ordre FIXE (entité = algorithme, ordre de summary.json) : `#3987e5`, `#199e70`, `#c98500`, `#008300`, `#9085e9`. Run : convergence bleu `#3987e5`, steps violet `#9085e9`, histogramme aqua `#199e70`.
- IDs v1 inchangés (`chart-convergence`, `chart-steps`, `chart-eval-hist`, `smoothing-select`, `const DATA =`) — les tests v1 doivent continuer à passer.
- Valeurs textuelles en encre, jamais en couleur de série ; `tabular-nums` sur les colonnes numériques.

---

### Task 6: Chargeurs d'annexe (`src/reporting/annex.py`) — TDD

**Files:**
- Create: `src/reporting/annex.py`
- Test: `tests/test_report_generator.py` (ajout)

**Interfaces:**
- Consumes: rien (stdlib + pathlib).
- Produces: `load_annex(results_dir: str = "results") -> dict | None` avec les clés :
  `summary` (list|None), `convergence_png`/`distribution_png`/`sweep_png`/`grid_png`/`shaping_png`/`multi_png` (str base64|None), `grid` (list|None), `shaping` (dict|None), `multi` (dict|None), `qtables` (list[{"name","b64"}], possiblement vide). Retourne None si aucune donnée ni image.

- [ ] **Step 1: Tests (failing)** — ajouter à `tests/test_report_generator.py` :

```python
import base64

from src.reporting.annex import load_annex

_PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _make_results_dir(tmp_path, full=True):
    root = tmp_path / "results_fixture"
    root.mkdir()
    (root / "summary.json").write_text(
        '[{"algorithm": "Random", "mean_reward": -784.43, "median_reward": -780.5,'
        ' "mean_steps": 198.98, "success_rate": 0.0, "wallclock_train_s": 0.3},'
        ' {"algorithm": "Q-Learning", "mean_reward": 8.13, "median_reward": 8.0,'
        ' "mean_steps": 12.87, "success_rate": 1.0, "wallclock_train_s": 6.45}]',
        encoding="utf-8",
    )
    if full:
        (root / "grid_alpha_gamma.json").write_text(
            '[{"alpha": 0.1, "gamma": 0.99, "mean_reward": 5.2, "mean_steps": 14.1, "success_rate": 0.97}]',
            encoding="utf-8",
        )
        (root / "reward_shaping_comparison.json").write_text(
            '{"default": {"algorithm": "Q-Learning (default)", "mean_reward": -41.5,'
            ' "median_reward": 8.0, "mean_steps": 57.46, "success_rate": 0.62},'
            ' "shaped": {"algorithm": "Q-Learning (shaped)", "mean_reward": 2.1,'
            ' "median_reward": 8.0, "mean_steps": 20.0, "success_rate": 0.9}}',
            encoding="utf-8",
        )
        (root / "multi_summary.json").write_text(
            '{"Random": {"algorithm": "Random (multi)", "mean_reward": -1883.32,'
            ' "median_reward": -1946.0, "mean_steps": 479.62, "success_rate": 0.0},'
            ' "Q-Learning": {"algorithm": "Q-Learning (multi)", "mean_reward": 3.5,'
            ' "median_reward": 6.0, "mean_steps": 25.0, "success_rate": 0.88}}',
            encoding="utf-8",
        )
        for name in (
            "convergence.png", "reward_distribution.png", "sweep_epsilon_decay.png",
            "grid_alpha_gamma.png", "reward_shaping_convergence.png", "multi_convergence.png",
            "qtable_q-learning.png", "qtable_sarsa.png",
        ):
            (root / name).write_bytes(_PNG_1PX)
    return root


def test_load_annex_missing_dir_returns_none(tmp_path):
    assert load_annex(str(tmp_path / "nope")) is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert load_annex(str(empty)) is None


def test_load_annex_partial_artifacts(tmp_path):
    root = _make_results_dir(tmp_path, full=False)
    annex = load_annex(str(root))
    assert annex is not None
    assert annex["summary"][1]["algorithm"] == "Q-Learning"
    assert annex["grid"] is None
    assert annex["convergence_png"] is None
    assert annex["qtables"] == []


def test_load_annex_full_fixture(tmp_path):
    root = _make_results_dir(tmp_path)
    annex = load_annex(str(root))
    assert annex["grid"][0]["alpha"] == 0.1
    assert annex["shaping"]["default"]["mean_reward"] == -41.5
    assert annex["multi"]["Random"]["mean_steps"] == 479.62
    assert isinstance(annex["convergence_png"], str) and len(annex["convergence_png"]) > 0
    names = [q["name"] for q in annex["qtables"]]
    assert names == ["q-learning", "sarsa"]
    assert all(q["b64"] for q in annex["qtables"])
```

- [ ] **Step 2: Vérifier l'échec** — Run: `venv/bin/python -m pytest tests/test_report_generator.py -q` → FAIL `ModuleNotFoundError: No module named 'src.reporting.annex'`.

- [ ] **Step 3: Implémentation** — créer `src/reporting/annex.py` :

```python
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
    except (json.JSONDecodeError, OSError):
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
```

- [ ] **Step 4: Vérifier le passage** — Run: `venv/bin/python -m pytest tests/test_report_generator.py -q` → 22 passed (19 + 3).
- [ ] **Step 5: Suite complète puis commit**

```bash
venv/bin/python -m pytest tests/ -q   # attendu: 69 passed
git add src/reporting/annex.py tests/test_report_generator.py
git commit -m "feat(reporting): chargeurs annexe benchmark (results/)"
```

---

### Task 7: Refonte template sombre + annexe + wiring — TDD

**Files:**
- Modify: `src/reporting/templates/report.html` (remplacement complet)
- Modify: `src/reporting/report_generator.py` (formatters annexe + KPI + param results_dir)
- Test: `tests/test_report_generator.py` (ajout)

**Interfaces:**
- Consumes: `load_annex` (Task 6), helpers v1.
- Produces: `generate_report(..., results_dir: str = "results")` (nouveau paramètre keyword, défaut "results") ; nouveaux helpers `_kpi_tiles`, `_bench_rows`, `_bench_chart`, `_grid_rows`, `_dict_rows` ; marqueurs HTML stables : `id="annex-benchmark"`, `id="chart-bench-reward"`, `id="chart-bench-steps"`, `id="chart-bench-success"`, `id="annex-grid"`, `id="annex-shaping"`, `id="annex-multi"`, `id="annex-qtables"`, classe `kpi-tile`.

- [ ] **Step 1: Tests (failing)** — ajouter à `tests/test_report_generator.py` :

```python
def test_generate_report_with_annex(tmp_path):
    root = _make_results_dir(tmp_path)
    path = generate_report(
        algo_label="Tabular Q-Learning",
        config=Config(algorithm="q-learning", train_episodes=50, test_episodes=10),
        train_results=_fake_results(50),
        eval_results=_fake_results(10, base=5.0),
        output_dir=str(tmp_path / "out"),
        results_dir=str(root),
    )
    html = path.read_text(encoding="utf-8")
    assert 'id="annex-benchmark"' in html
    assert 'id="chart-bench-reward"' in html
    assert 'id="chart-bench-steps"' in html
    assert 'id="chart-bench-success"' in html
    assert 'id="annex-grid"' in html
    assert 'id="annex-shaping"' in html
    assert 'id="annex-multi"' in html
    assert 'id="annex-qtables"' in html
    assert "data:image/png;base64," in html
    assert '"annexBench"' in html          # payload des bar charts


def test_generate_report_without_annex(tmp_path):
    empty = tmp_path / "empty_results"
    empty.mkdir()
    path = generate_report(
        algo_label="Tabular Q-Learning",
        config=Config(algorithm="q-learning", train_episodes=20, test_episodes=5),
        train_results=_fake_results(20),
        eval_results=_fake_results(5, base=5.0),
        output_dir=str(tmp_path / "out"),
        results_dir=str(empty),
    )
    html = path.read_text(encoding="utf-8")
    assert 'id="annex-benchmark"' not in html
    assert 'id="annex-qtables"' not in html
    assert 'id="chart-convergence"' in html   # le rapport de base reste complet


def test_report_dark_theme_and_kpis(tmp_path):
    path = generate_report(
        algo_label="Tabular Q-Learning",
        config=Config(algorithm="q-learning", train_episodes=50, test_episodes=10),
        train_results=_fake_results(50),
        eval_results=_fake_results(10, base=5.0),
        output_dir=str(tmp_path / "out"),
        results_dir=str(tmp_path / "no_results"),
    )
    html = path.read_text(encoding="utf-8")
    assert "--surface:#1a1a19" in html
    assert html.count('class="kpi-tile"') == 4
    assert "Taux de réussite" in html
```

- [ ] **Step 2: Vérifier l'échec** — Run: `venv/bin/python -m pytest tests/test_report_generator.py -q` → FAIL (`unexpected keyword argument 'results_dir'`).

- [ ] **Step 3: Formatters + wiring dans `report_generator.py`**

En tête, après `from src.benchmarking.metrics import ...`, ajouter :

```python
from src.reporting.annex import load_annex
```

Ajouter après `_repro_command` :

```python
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
            "alpha": str(g.get("alpha")),
            "gamma": str(g.get("gamma")),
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
```

Remplacer la signature et le corps de `generate_report` par :

```python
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
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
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
    filename = f"{_slugify(config.algorithm)}_{time.strftime('%Y%m%d-%H%M%S')}.html"
    path = out_dir / filename
    path.write_text(html, encoding="utf-8")
    return path
```

- [ ] **Step 4: Remplacer intégralement `src/reporting/templates/report.html`** par :

```html
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapport — {{ algo_label }}</title>
<script>{{ chartjs_source | safe }}</script>
<style>
:root {
  --page:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --ink-2:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --baseline:#383835;
  --border:rgba(255,255,255,0.10);
  --s-blue:#3987e5; --s-aqua:#199e70; --s-yellow:#c98500; --s-green:#008300; --s-violet:#9085e9;
}
* { box-sizing: border-box; }
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0;
       color: var(--ink-2); background: var(--page); line-height: 1.5; }
.container { max-width: 1020px; margin: 0 auto; padding: 32px 20px 56px; }
header h1 { margin: 0 0 6px; font-size: 1.7rem; color: var(--ink); letter-spacing: -0.01em; }
header .meta { color: var(--muted); margin: 0 0 28px; font-size: 0.95rem; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }
.kpi-tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
            padding: 16px 18px; }
.kpi-tile .value { font-size: 1.7rem; font-weight: 650; color: var(--ink); }
.kpi-tile .label { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
        padding: 22px; margin-bottom: 20px; }
.card h2 { margin: 0 0 14px; font-size: 1.12rem; color: var(--ink); }
.card h3 { margin: 18px 0 8px; font-size: 0.95rem; color: var(--ink-2); }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); }
th { color: var(--muted); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
code.cmd { display: block; background: #0d0d0d; border: 1px solid var(--grid); color: #e6edf3;
           padding: 12px 14px; border-radius: 8px; overflow-x: auto; font-size: 0.84rem; }
.controls { margin-bottom: 10px; color: var(--muted); font-size: 0.9rem; }
.controls select { margin-left: 6px; background: var(--page); color: var(--ink-2);
                   border: 1px solid var(--baseline); border-radius: 6px; padding: 3px 8px; }
.note { color: var(--muted); font-size: 0.84rem; margin-top: 10px; }
.empty { color: var(--muted); font-style: italic; }
canvas { max-width: 100%; }
figure { margin: 14px 0 0; }
figure img { display: block; width: 100%; background: #fcfcfb; border: 1px solid var(--border);
             border-radius: 8px; padding: 8px; }
figure figcaption { color: var(--muted); font-size: 0.82rem; margin-top: 6px; }
.fig-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.gallery { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
.annex-sep { display: flex; align-items: center; gap: 12px; margin: 34px 0 18px;
             color: var(--muted); font-size: 0.85rem; text-transform: uppercase;
             letter-spacing: 0.08em; }
.annex-sep::before, .annex-sep::after { content: ""; flex: 1; height: 1px; background: var(--grid); }
footer { color: var(--muted); font-size: 0.85rem; text-align: center; margin-top: 36px; }
@media (max-width: 860px) { .kpis { grid-template-columns: repeat(2, 1fr); }
                            .fig-grid, .gallery { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="container">
<header>
  <h1>Rapport d'entraînement — {{ algo_label }}</h1>
  <p class="meta">Généré le {{ generated_at }} · mode <strong>{{ config.mode }}</strong> · T-AIA-902 (PAR_12)</p>
</header>

<div class="kpis">
  {% for tile in kpi_tiles %}
  <div class="kpi-tile"><div class="value">{{ tile.value }}</div><div class="label">{{ tile.label }}</div></div>
  {% endfor %}
</div>

<div class="card">
  <h2>Configuration</h2>
  <table>
    <tbody>
    {% for row in hyperparam_rows %}
      <tr><th>{{ row.label }}</th><td>{{ row.value }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  <p class="note">Commande de reproduction :</p>
  <code class="cmd">{{ repro_command }}</code>
</div>

<div class="card">
  <h2>Métriques</h2>
  <table>
    <thead><tr><th></th><th class="num">Entraînement</th><th class="num">Évaluation</th></tr></thead>
    <tbody>
    {% for row in metrics_rows %}
      <tr><th>{{ row.label }}</th><td class="num">{{ row.train }}</td><td class="num">{{ row.eval }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
</div>

<div class="card">
  <h2>Convergence — récompense par épisode (entraînement)</h2>
  {% if data.train.rewards.y %}
  <div class="controls">Fenêtre de lissage :
    <select id="smoothing-select">
      {% for w in data.smoothing.options %}
      <option value="{{ w }}"{% if w == data.smoothing.default %} selected{% endif %}>{{ w }}</option>
      {% endfor %}
    </select>
  </div>
  <canvas id="chart-convergence" height="120"></canvas>
  {% if data.train.rewards.total > data.train.rewards.y | length %}
  <p class="note">Série sous-échantillonnée : {{ data.train.rewards.y | length }} points affichés
    sur {{ data.train.rewards.total }} épisodes (le lissage s'applique aux points affichés).</p>
  {% endif %}
  {% else %}
  <p class="empty">Aucune donnée d'entraînement.</p>
  {% endif %}
</div>

<div class="card">
  <h2>Steps par épisode (entraînement)</h2>
  {% if data.train.steps.y %}
  <canvas id="chart-steps" height="120"></canvas>
  {% else %}
  <p class="empty">Aucune donnée d'entraînement.</p>
  {% endif %}
</div>

<div class="card">
  <h2>Distribution des récompenses (évaluation)</h2>
  {% if data.evalHist.counts %}
  <canvas id="chart-eval-hist" height="120"></canvas>
  {% else %}
  <p class="empty">Aucune donnée d'évaluation.</p>
  {% endif %}
</div>

{% if annex %}
<div class="annex-sep">Annexe — benchmarks du projet (results/)</div>

{% if annex.bench_rows %}
<div class="card" id="annex-benchmark">
  <h2>Benchmark — comparaison des algorithmes</h2>
  <table>
    <thead><tr><th>Algorithme</th><th class="num">Reward moy.</th><th class="num">Reward méd.</th>
      <th class="num">Steps moy.</th><th class="num">Réussite</th><th class="num">Train (s)</th></tr></thead>
    <tbody>
    {% for r in annex.bench_rows %}
      <tr><th>{{ r.algo }}</th><td class="num">{{ r.reward }}</td><td class="num">{{ r.median }}</td>
        <td class="num">{{ r.steps }}</td><td class="num">{{ r.success }}</td><td class="num">{{ r.wall }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  <h3>Récompense moyenne (évaluation)</h3>
  <canvas id="chart-bench-reward" height="110"></canvas>
  <h3>Steps moyens (évaluation)</h3>
  <canvas id="chart-bench-steps" height="110"></canvas>
  <h3>Taux de réussite (%)</h3>
  <canvas id="chart-bench-success" height="110"></canvas>
  {% if annex.convergence_png or annex.distribution_png %}
  <div class="fig-grid">
    {% if annex.convergence_png %}
    <figure><img src="data:image/png;base64,{{ annex.convergence_png }}" alt="Courbes de convergence par algorithme">
      <figcaption>Convergence (moyenne glissante) — benchmark complet</figcaption></figure>
    {% endif %}
    {% if annex.distribution_png %}
    <figure><img src="data:image/png;base64,{{ annex.distribution_png }}" alt="Distribution des récompenses par algorithme">
      <figcaption>Distribution des récompenses (évaluation)</figcaption></figure>
    {% endif %}
  </div>
  {% endif %}
  {% if annex.sweep_png %}
  <figure><img src="data:image/png;base64,{{ annex.sweep_png }}" alt="Sensibilité à epsilon decay">
    <figcaption>Sensibilité à <code>epsilon_decay</code> (Q-Learning)</figcaption></figure>
  {% endif %}
</div>
{% endif %}

{% if annex.grid_rows or annex.grid_png %}
<div class="card" id="annex-grid">
  <h2>Grid search α × γ (Q-Learning)</h2>
  {% if annex.grid_rows %}
  <table>
    <thead><tr><th class="num">α</th><th class="num">γ</th><th class="num">Reward moy.</th>
      <th class="num">Steps moy.</th><th class="num">Réussite</th></tr></thead>
    <tbody>
    {% for g in annex.grid_rows %}
      <tr><td class="num">{{ g.alpha }}</td><td class="num">{{ g.gamma }}</td><td class="num">{{ g.reward }}</td>
        <td class="num">{{ g.steps }}</td><td class="num">{{ g.success }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if annex.grid_png %}
  <figure><img src="data:image/png;base64,{{ annex.grid_png }}" alt="Heatmap grid search alpha gamma">
    <figcaption>Heatmap reward moyen par (α, γ)</figcaption></figure>
  {% endif %}
</div>
{% endif %}

{% if annex.shaping_rows or annex.shaping_png %}
<div class="card" id="annex-shaping">
  <h2>Reward shaping — default vs Manhattan</h2>
  {% if annex.shaping_rows %}
  <table>
    <thead><tr><th>Variante</th><th class="num">Reward moy.</th><th class="num">Reward méd.</th>
      <th class="num">Steps moy.</th><th class="num">Réussite</th></tr></thead>
    <tbody>
    {% for s in annex.shaping_rows %}
      <tr><th>{{ s.name }}</th><td class="num">{{ s.reward }}</td><td class="num">{{ s.median }}</td>
        <td class="num">{{ s.steps }}</td><td class="num">{{ s.success }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if annex.shaping_png %}
  <figure><img src="data:image/png;base64,{{ annex.shaping_png }}" alt="Convergence reward shaping">
    <figcaption>Convergence default vs shaped</figcaption></figure>
  {% endif %}
</div>
{% endif %}

{% if annex.multi_rows or annex.multi_png %}
<div class="card" id="annex-multi">
  <h2>Extension bonus — environnement 2 passagers (57 600 états)</h2>
  {% if annex.multi_rows %}
  <table>
    <thead><tr><th>Agent</th><th class="num">Reward moy.</th><th class="num">Reward méd.</th>
      <th class="num">Steps moy.</th><th class="num">Réussite</th></tr></thead>
    <tbody>
    {% for m in annex.multi_rows %}
      <tr><th>{{ m.name }}</th><td class="num">{{ m.reward }}</td><td class="num">{{ m.median }}</td>
        <td class="num">{{ m.steps }}</td><td class="num">{{ m.success }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if annex.multi_png %}
  <figure><img src="data:image/png;base64,{{ annex.multi_png }}" alt="Convergence environnement multi-passagers">
    <figcaption>Convergence sur TaxiMultiEnv</figcaption></figure>
  {% endif %}
</div>
{% endif %}

{% if annex.qtables %}
<div class="card" id="annex-qtables">
  <h2>Heatmaps des Q-tables</h2>
  <div class="gallery">
    {% for q in annex.qtables %}
    <figure><img src="data:image/png;base64,{{ q.b64 }}" alt="Q-table {{ q.name }}">
      <figcaption>{{ q.name }}</figcaption></figure>
    {% endfor %}
  </div>
</div>
{% endif %}
{% endif %}

<footer>T-AIA-902 — Taxi Driver · Groupe PAR_12 · Epitech MSc Pro 2026</footer>
</div>

<script>
const DATA = {{ data | tojson }};

Chart.defaults.color = "#c3c2b7";
Chart.defaults.borderColor = "#2c2c2a";
Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';

function movingAverage(values, window) {
  if (window <= 1) return values.slice();
  const out = [];
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= window) sum -= values[i - window];
    out.push(i >= window - 1 ? sum / window : null);
  }
  return out;
}

const charts = {};

function lineChart(canvasId, series, label, color, windowSize) {
  const ctx = document.getElementById(canvasId);
  if (!ctx || !series.y.length) return null;
  return new Chart(ctx, {
    type: "line",
    data: {
      labels: series.x,
      datasets: [
        { label: label + " (brut)", data: series.y, borderColor: color + "33",
          backgroundColor: "transparent", borderWidth: 1, pointRadius: 0 },
        { label: label + " (lissé, fenêtre " + windowSize + ")",
          data: movingAverage(series.y, windowSize),
          borderColor: color, backgroundColor: "transparent", borderWidth: 2, pointRadius: 0 },
      ],
    },
    options: {
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "bottom" } },
      scales: { x: { title: { display: true, text: "Épisode" }, ticks: { maxTicksLimit: 12 } } },
    },
  });
}

const defaultWindow = DATA.smoothing.default;
charts.convergence = lineChart("chart-convergence", DATA.train.rewards, "Récompense", "#3987e5", defaultWindow);
charts.steps = lineChart("chart-steps", DATA.train.steps, "Steps", "#9085e9", defaultWindow);

const histCtx = document.getElementById("chart-eval-hist");
if (histCtx && DATA.evalHist.counts.length) {
  charts.hist = new Chart(histCtx, {
    type: "bar",
    data: {
      labels: DATA.evalHist.labels,
      datasets: [{ label: "Épisodes", data: DATA.evalHist.counts,
                   backgroundColor: "#199e70aa", borderColor: "#199e70",
                   borderWidth: 1, borderRadius: 4 }],
    },
    options: {
      animation: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Récompense totale" }, ticks: { maxTicksLimit: 10 },
             grid: { display: false } },
        y: { title: { display: true, text: "Nombre d'épisodes" } },
      },
    },
  });
}

const select = document.getElementById("smoothing-select");
if (select) {
  select.addEventListener("change", () => {
    const w = parseInt(select.value, 10);
    [["convergence", DATA.train.rewards, "Récompense"],
     ["steps", DATA.train.steps, "Steps"]].forEach(([key, series, label]) => {
      const chart = charts[key];
      if (!chart) return;
      chart.data.datasets[1].data = movingAverage(series.y, w);
      chart.data.datasets[1].label = label + " (lissé, fenêtre " + w + ")";
      chart.update();
    });
  });
}

if (DATA.annexBench) {
  const PALETTE = ["#3987e5", "#199e70", "#c98500", "#008300", "#9085e9"];
  const colors = DATA.annexBench.labels.map((_, i) => PALETTE[i % PALETTE.length]);
  const benchBar = (canvasId, values, yTitle) => {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;
    new Chart(ctx, {
      type: "bar",
      data: { labels: DATA.annexBench.labels,
              datasets: [{ data: values, backgroundColor: colors,
                           borderRadius: 4, maxBarThickness: 56 }] },
      options: {
        animation: false,
        plugins: { legend: { display: false } },
        scales: { x: { grid: { display: false } },
                  y: { title: { display: true, text: yTitle } } },
      },
    });
  };
  benchBar("chart-bench-reward", DATA.annexBench.reward, "Récompense moyenne");
  benchBar("chart-bench-steps", DATA.annexBench.steps, "Steps moyens");
  benchBar("chart-bench-success", DATA.annexBench.success, "Réussite (%)");
}
</script>
</body>
</html>
```

- [ ] **Step 5: Vérifier le passage** — Run: `venv/bin/python -m pytest tests/test_report_generator.py -q` → 25 passed (22 + 3). Les tests v1 doivent passer sans modification.
- [ ] **Step 6: Suite complète puis commit**

```bash
venv/bin/python -m pytest tests/ -q   # attendu: 72 passed
git add src/reporting/ tests/test_report_generator.py
git commit -m "feat(reporting): thème sombre + annexe benchmark interactive"
```

---

### Task 8: E2E v2 + docs + rapport frais

**Files:**
- Modify: `README.md`, `AGENTS.md`, `report/RAPPORT.md`

**Interfaces:** consomme le flag `--report` complet (Tasks 4-7).

- [ ] **Step 1: E2E réel avec annexe**

```bash
venv/bin/python -m src.main --algorithm q-learning --train-episodes 800 \
    --test-episodes 100 --display 0 --report
```
Attendu : `[*] Rapport HTML généré : results/reports/q-learning_<ts>.html`. NE PAS supprimer le fichier (destiné à l'utilisateur).

- [ ] **Step 2: Inspection**

```bash
REPORT=$(ls -t results/reports/*.html | head -1)
grep -c 'id="annex-benchmark"' "$REPORT"    # attendu: 1
grep -c 'id="annex-qtables"' "$REPORT"      # attendu: 1
grep -c 'data:image/png;base64,' "$REPORT"  # attendu: >= 8
grep -c 'class="kpi-tile"' "$REPORT"        # attendu: 4
du -h "$REPORT"                              # attendu: ~1,3-1,8 Mo
git status --short results/                 # attendu: vide
```

- [ ] **Step 3: Docs — compte de tests 66 → 72 PARTOUT + mentions annexe/thème**

1. `README.md` (~191) : `# 66 tests pytest (...)` → `# 72 tests pytest (agents/env/métriques/trainer/web/reporting)`
2. `README.md` (~259) : `66 tests` → `72 tests` ; fin de la puce : ajouter `..., annexe benchmark auto-incluse et thème sombre.`
3. `README.md` bloc usage : le commentaire du rapport devient `# → results/reports/q-learning_<horodatage>.html (fichier unique, thème sombre, annexe benchmark auto si results/ présent)`
4. `AGENTS.md` (~86) : `66 pytest tests` → `72 pytest tests ... and HTML reporting (report generator, benchmark annex, CLI flag)`
5. `AGENTS.md` bloc execution modes : commentaire → `# → single offline-ready file (dark theme; auto-embeds benchmark annex from results/ when present)`
6. `report/RAPPORT.md` (~273) : `**66 tests passants** (62 fonctions, ...)` → `**72 tests passants** (68 fonctions, dont 2 paramétrées sur les 3 agents tabulaires → 72 cas collectés)`
7. `report/RAPPORT.md` puce §7 reporting : ajouter `, annexe benchmark (chargeurs results/)` avant le point-virgule/point final.

- [ ] **Step 4: Suite complète + vérif greps + commit**

```bash
venv/bin/python -m pytest tests/ -q                                  # attendu: 72 passed
grep -rn "66 tests\|66 pytest\|66 cas\|62 fonctions" README.md AGENTS.md report/RAPPORT.md  # attendu: rien
git add README.md AGENTS.md report/RAPPORT.md
git commit -m "docs: annexe benchmark + thème sombre, 66 -> 72 tests"
```
