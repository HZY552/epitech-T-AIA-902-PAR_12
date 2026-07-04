import pytest
from pathlib import Path

from src.reporting import generate_report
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

VENDOR_CHARTJS = Path("src/reporting/vendor/chart.umd.min.js")


def test_chartjs_vendor_present_and_plausible():
    """Le rapport inline ce fichier : un checkout sans lui produirait des rapports cassés."""
    assert VENDOR_CHARTJS.is_file()
    source = VENDOR_CHARTJS.read_text(encoding="utf-8")
    assert len(source) > 100_000          # UMD minifié ~205 Ko
    assert "4.4.1" in source              # version épinglée (= dashboard web)
    assert "</script" not in source       # sinon impossible à inliner dans <script>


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
    assert '<td class="num">—</td>' in html            # colonnes train vides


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


def test_cli_report_flag():
    from src.main import build_parser
    parser = build_parser()
    base = ["--train-episodes", "10", "--test-episodes", "5"]
    assert parser.parse_args(base).report is False
    assert parser.parse_args(base + ["--report"]).report is True
