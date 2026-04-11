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

### Part 2 - Tabular Q-Learning 🔲 TODO

- Implement `src/agents/q_learning.py`
- Epsilon-greedy exploration with decay
- Q-table 500x6, save/load with pickle
- Register in `main.py` CLI
- Expected: ~20 steps, ~+8 reward after training

### Part 3 - Deep Q-Learning (DQN) 🔲 TODO

- Implement `src/agents/dqn.py` with PyTorch
- Replay buffer, target network
- Register in `main.py` CLI
- Compare performance against Q-Learning

### Part 4 - Benchmarking + Report 🔲 TODO

- Implement `src/benchmarking/metrics.py` and `visualizer.py`
- Convergence curves, comparison charts, heatmaps
- Generate report document with analysis and justifications
- Benchmark: brute-force vs Q-Learning vs DQN

## Implemented Algorithms

| #   | Algorithm                      | Status  | File                         |
| --- | ------------------------------ | ------- | ---------------------------- |
| 1   | **Brute-force (Random Agent)** | ✅ Done | `src/agents/random_agent.py` |
| 2   | **Tabular Q-Learning**         | 🔲 TODO | `src/agents/q_learning.py`   |
| 3   | **Deep Q-Learning (DQN)**      | 🔲 TODO | `src/agents/dqn.py`          |
| 4   | _(Optional)_ **SARSA**         | 🔲 TODO | -                            |
| 5   | _(Optional)_ **Monte Carlo**   | 🔲 TODO | -                            |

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
│   │   ├── q_learning.py       # Tabular Q-Learning (TODO)
│   │   └── dqn.py              # Deep Q-Learning (TODO)
│   ├── environment/
│   │   ├── __init__.py
│   │   └── taxi_env.py         # Wrapper around Taxi-v3
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py          # Training and evaluation loop
│   ├── benchmarking/
│   │   ├── __init__.py
│   │   ├── metrics.py          # Metrics computation (TODO)
│   │   └── visualizer.py       # Chart generation (TODO)
│   └── utils/
│       ├── __init__.py
│       └── config.py           # Hyperparameters management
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
```
