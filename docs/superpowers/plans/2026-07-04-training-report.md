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
