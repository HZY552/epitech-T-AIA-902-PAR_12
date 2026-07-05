# AGENTS.md - Taxi Driver (T-AIA-902)

## Main Language

- **Python 3.10+**

## Packages & Libraries

### RL Environment

| Package             | Usage                                    |
| ------------------- | ---------------------------------------- |
| `gymnasium` (1.2.3) | Taxi-v3 environment (successor of `gym`) |
| `pygame-ce` (2.5.7) | Graphical rendering for episode display  |

### RL Algorithms

| Package                  | Usage                                   |
| ------------------------ | --------------------------------------- |
| `numpy` (2.4.4)          | Q-table manipulation, matrix operations |
| `torch` (PyTorch 2.11.0) | Deep Q-Learning (DQN), neural network   |

### Visualization & Benchmarking

| Package               | Usage                                                   |
| --------------------- | ------------------------------------------------------- |
| `matplotlib` (3.10.8) | Convergence plots, algorithm comparisons                |
| `seaborn` (0.13.2)    | Advanced statistical graphics (heatmaps, distributions) |
| `pandas` (3.0.2)      | Metrics tables, CSV export                              |

### CLI & User Interface

| Package             | Usage                         |
| ------------------- | ----------------------------- |
| `argparse` (stdlib) | Command-line argument parsing |
| `time` (stdlib)     | Execution time measurement    |
| `tqdm` (4.67.3)     | Progress bars during training |

### Utilities

| Package                   | Usage                            |
| ------------------------- | -------------------------------- |
| `pickle` (stdlib)         | Save/load trained Q-table        |
| `json` (stdlib)           | Save hyperparameters and results |
| `os` / `pathlib` (stdlib) | File path management             |

## Project Progress

### Part 1 - Setup + Brute-force ✅ DONE

- Project structure (directories, **init**.py)
- `requirements.txt` with pinned versions
- `BaseAgent` abstract class (act, learn, save, load)
- `TaxiEnvironment` wrapper (reset, step, render, decode_state, action_name)
- `RandomAgent` brute-force baseline (~200 steps, ~-775 reward)
- `Trainer` with train/evaluate loops, display, print_results
- `Config` dataclass with save/load JSON, optimized defaults
- `main.py` CLI with argparse, 2 modes (user / time-limited)

### Part 2 - Tabular Q-Learning ✅ DONE

- `src/agents/q_learning.py`
- Epsilon-greedy exploration with decay
- Q-table 500x6, save/load with pickle
- Registered in `main.py` CLI

### Part 3 - Deep Q-Learning (DQN) ✅ DONE

- `src/agents/dqn.py` with PyTorch
- Replay buffer (50k), target network synced every 500 updates
- One-hot state encoding (500-dim), 2-layer MLP (128/128), Adam + SmoothL1
- `--device auto` by default: detects CUDA -> Apple MPS -> CPU (AMD GPUs via the ROCm build of PyTorch expose the CUDA API)
- Registered in `main.py` CLI

### Part 4 - Benchmarking + Report ✅ DONE

- `src/benchmarking/metrics.py` (per-agent summary stats, success rate, smoothing helpers)
- `src/benchmarking/visualizer.py` (convergence curves, eval comparison bars, reward distribution box plot, Q-table heatmaps, hparam sweep)
- `src/benchmarking/run_benchmark.py` orchestrator → outputs `results/summary.csv`, `results/summary.json` and PNG figures
- `src/benchmarking/compare_reward_shaping.py` (Manhattan-potential reward shaping comparison)
- `src/benchmarking/grid_search.py` (alpha × gamma grid → heatmap)
- `src/benchmarking/run_multi_benchmark.py` (bonus 2-passenger env)
- `report/RAPPORT.md` (French report, ~17 KB) covering methodology, results, hyperparameter strategy, reward shaping, grid search, bonus extension, unit tests, and conclusion
- Bonus algorithms: `src/agents/sarsa.py`, `src/agents/monte_carlo.py` (first-visit MC)
- Bonus environment: `src/environment/taxi_multi_env.py` (2 passengers, 57 600 states)
- Unit tests: `tests/` — 75 pytest tests covering agents, env wrappers, multi-env, metrics, trainer (time-budget), web services (training service, model registry, episode player) and HTML reporting (report generator, benchmark annex, CLI flag)

## Implemented Algorithms

| #   | Algorithm                      | Status  | File                          |
| --- | ------------------------------ | ------- | ----------------------------- |
| 1   | **Brute-force (Random Agent)** | ✅ Done | `src/agents/random_agent.py`  |
| 2   | **Tabular Q-Learning**         | ✅ Done | `src/agents/q_learning.py`    |
| 3   | **Deep Q-Learning (DQN)**      | ✅ Done | `src/agents/dqn.py`           |
| 4   | **SARSA** (on-policy TD)       | ✅ Done | `src/agents/sarsa.py`         |
| 5   | **Monte Carlo** (first-visit)  | ✅ Done | `src/agents/monte_carlo.py`   |

## Project Structure

```
T-AIA-902-PAR_12/
├── AGENTS.md
├── requirements.txt
├── Docs/
│   └── Projet T-AIA-902.pdf
├── src/
│   ├── __init__.py
│   ├── main.py                 # Entry point, CLI, user/time-limited modes
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py       # Abstract Agent class
│   │   ├── random_agent.py     # Brute-force baseline
│   │   ├── q_learning.py       # Tabular Q-Learning
│   │   ├── sarsa.py            # On-policy TD (SARSA)
│   │   ├── monte_carlo.py      # First-visit Monte Carlo control
│   │   └── dqn.py              # Deep Q-Learning (PyTorch, GPU cross-platform CUDA/MPS/CPU)
│   ├── environment/
│   │   ├── __init__.py
│   │   └── taxi_env.py         # Wrapper around Taxi-v3
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py          # Training and evaluation loop
│   ├── benchmarking/
│   │   ├── __init__.py
│   │   ├── metrics.py          # Per-agent summary stats + curve smoothing
│   │   ├── visualizer.py       # Convergence / comparison / heatmap plots
│   │   └── run_benchmark.py    # Full benchmark orchestrator
│   └── utils/
│       ├── __init__.py
│       └── config.py           # Hyperparameters management
│   ├── web/
│   │   ├── __init__.py
│   │   ├── app.py               # Flask web dashboard
│   │   ├── training_service.py  # Background thread training + SSE
│   │   ├── model_registry.py    # Scan/load/evaluate saved models
│   │   ├── episode_player.py    # Step-by-step playback data
│   │   ├── templates/           # Jinja2 HTML templates (dashboard, compare, models, grid_search, playback)
│   │   └── static/              # CSS (dark theme) + JS (Chart.js live updates)
│   └── reporting/               # Interactive HTML report after training (--report)
│       ├── report_generator.py  # Data prep + Jinja2 rendering
│       ├── annex.py             # Benchmark annex loaders (results/)
│       ├── templates/
│       │   └── report.html      # Template (Chart.js inlined, self-contained)
│       └── vendor/
│           └── chart.umd.min.js # Vendored Chart.js 4.4.1
├── tests/                       # pytest tests (agents, env, metrics, web services, reporting)
├── models/                     # Saved Q-tables and trained models
├── results/                    # Charts and benchmark results
├── report/                     # Report document
└── venv/                       # Python virtual environment
```

## Key Hyperparameters (Q-Learning)

| Parameter                 | Default Value | Description                 |
| ------------------------- | ------------- | --------------------------- |
| `learning_rate` (alpha)   | 0.1           | Learning rate               |
| `discount_factor` (gamma) | 0.99          | Discount factor             |
| `epsilon`                 | 1.0           | Initial exploration rate    |
| `epsilon_decay`           | 0.995         | Epsilon decay rate          |
| `epsilon_min`             | 0.01          | Minimum epsilon             |
| `n_episodes`              | 10000         | Number of training episodes |

## Benchmark Metrics

- Mean reward per episode
- Mean steps per episode
- Mean time per episode
- Success rate (%)
- Convergence curve
- Algorithm comparison (brute-force vs Q-Learning vs DQN)

## Baseline Results (Random Agent)

| Metric       | Value   |
| ------------ | ------- |
| Mean reward  | ~-775   |
| Mean steps   | ~196    |
| Mean time/ep | ~1.0 ms |

## Execution Modes

```bash
# User mode - parameter tuning
python -m src.main --mode user --algorithm random --train-episodes 100 --test-episodes 20

# Time-limited mode - optimized parameters
python -m src.main --mode time-limited --algorithm random --train-episodes 100 --test-episodes 20

# With hyperparameter overrides (user mode)
python -m src.main --algorithm q-learning --train-episodes 10000 --test-episodes 100 \
    --lr 0.1 --gamma 0.99 --epsilon 1.0

# Disable episode display
python -m src.main --algorithm random --train-episodes 100 --test-episodes 20 --display 0

# Full benchmark (all 5 agents + epsilon_decay sweep, ~15-20 min on GPU)
python -m src.benchmarking.run_benchmark --train-episodes 5000 --eval-episodes 100

# Reward shaping (Manhattan potential)
python -m src.main --algorithm q-learning --reward-mode shaped \
    --train-episodes 2000 --test-episodes 100 --display 0
python -m src.benchmarking.compare_reward_shaping --episodes 2000

# Hyperparameter grid search
python -m src.benchmarking.grid_search --episodes 2000

# Bonus extension: 2 passengers, 57 600 states
python -m src.benchmarking.run_multi_benchmark --episodes 50000 --eval-episodes 200

# Unit tests
pytest tests/ -v

# Display random episodes (auto-detects DISPLAY: pygame window or ANSI terminal)
python -m src.main --algorithm q-learning --train-episodes 5000 --test-episodes 5 \
    --display 3 --render-mode auto --step-delay 0.4

# True time-limited mode: train within 10s wall-clock budget
python -m src.main --mode time-limited --algorithm q-learning \
    --train-episodes 100000 --test-episodes 100 --display 0 --time-budget 10

# Interactive viewer for all benchmark figures (left/right arrows to navigate)
python -m src.benchmarking.show_results

# Web dashboard — interactive training, visualization, comparison, playback
python -m src.web.app
# Opens at http://localhost:5001

# Interactive HTML report for a single run (metrics, Chart.js curves, repro command)
python -m src.main --algorithm q-learning --train-episodes 5000 \
    --test-episodes 100 --display 0 --report
# → single offline-ready file (dark theme; auto-embeds benchmark annex from results/ when present)
```

## requirements.txt

```
gymnasium==1.2.3
numpy==2.4.4
torch==2.11.0
matplotlib==3.10.8
seaborn==0.13.2
pandas==3.0.2
tqdm==4.67.3
pygame-ce==2.5.7
flask==3.1.2
pytest==9.1.1
```
