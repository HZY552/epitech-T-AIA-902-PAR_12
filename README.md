# Taxi Driver — T-AIA-902 (PAR_12)

Projet d'apprentissage par renforcement appliqué à l'environnement **Taxi-v3** de Gymnasium. L'objectif est d'entraîner un agent à prendre en charge un passager puis à le déposer à destination en un minimum d'étapes, en comparant plusieurs algorithmes : brute-force aléatoire, Q-Learning tabulaire et Deep Q-Learning (DQN).

## Sommaire

- [Contexte](#contexte)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Structure du projet](#structure-du-projet)
- [Algorithmes implémentés](#algorithmes-implémentés)
- [Hyperparamètres clés (Q-Learning)](#hyperparamètres-clés-q-learning)
- [Métriques de benchmark](#métriques-de-benchmark)
- [Avancement](#avancement)
- [Équipe](#équipe)

## Contexte

Ce dépôt correspond au module **T-AIA-902 — Taxi Driver** du cursus MSc Pro d'Epitech (promotion 2026, groupe PAR_12). Il s'agit de mettre en œuvre, comparer et documenter plusieurs approches d'apprentissage par renforcement sur l'environnement classique `Taxi-v3`.

L'agent évolue dans une grille 5×5 et doit :

1. Récupérer un passager à un emplacement donné.
2. Le conduire à la destination demandée.
3. Minimiser le nombre d'étapes (et donc maximiser la récompense).

## Prérequis

- **Python 3.10+**
- `pip` et `venv` (ou tout autre gestionnaire d'environnements virtuels)
- Système permettant l'affichage `pygame` si vous souhaitez visualiser les épisodes

## Installation

```bash
# 1. Cloner le dépôt
git clone git@github.com:EpitechMscProPromo2026/T-AIA-902-PAR_12.git
cd T-AIA-902-PAR_12

# 2. Créer et activer un environnement virtuel
python3 -m venv venv
source venv/bin/activate     # sous Windows : venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

Contenu de `requirements.txt` :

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

## Utilisation

Toutes les commandes se lancent depuis la racine du projet, environnement virtuel activé.

```bash
# Mode utilisateur — réglage manuel des paramètres
python -m src.main --mode user --algorithm random \
    --train-episodes 100 --test-episodes 20

# Mode time-limited — paramètres optimisés
python -m src.main --mode time-limited --algorithm random \
    --train-episodes 100 --test-episodes 20

# Q-Learning avec hyperparamètres personnalisés
python -m src.main --algorithm q-learning \
    --train-episodes 10000 --test-episodes 100 \
    --lr 0.1 --gamma 0.99 --epsilon 1.0

# Désactiver l'affichage graphique des épisodes
python -m src.main --algorithm random \
    --train-episodes 100 --test-episodes 20 --display 0

# SARSA / Monte Carlo
python -m src.main --algorithm sarsa --train-episodes 5000 --test-episodes 100 --display 0
python -m src.main --algorithm monte-carlo --train-episodes 5000 --test-episodes 100 --display 0

# DQN — GPU auto-détecté (CUDA / Apple MPS / CPU) ; --device pour forcer
python -m src.main --algorithm dqn --train-episodes 5000 --test-episodes 100 \
    --display 0 --save-model models/dqn_taxi.pt

# Benchmark complet (5 agents + sweep, ~15-20 min sur GPU) — produit results/*.png + summary.csv
python -m src.benchmarking.run_benchmark --train-episodes 5000 --eval-episodes 100

# Comparaison reward shaping default vs Manhattan-shaped
python -m src.benchmarking.compare_reward_shaping --episodes 2000

# Grid search alpha × gamma sur Q-Learning
python -m src.benchmarking.grid_search --episodes 2000

# Extension bonus : env 2 passagers, Q-Learning sur 57 600 états
python -m src.benchmarking.run_multi_benchmark --episodes 50000 --eval-episodes 200

# Tests unitaires
pytest tests/ -v

# Affichage d'épisodes (fenêtre pygame si DISPLAY, sinon ANSI dans le terminal)
python -m src.main --algorithm q-learning --train-episodes 5000 --test-episodes 5 \
    --display 3 --render-mode auto --step-delay 0.4

# Mode time-limited : entraîne pendant 10 secondes maximum, puis évalue
python -m src.main --mode time-limited --algorithm q-learning \
    --train-episodes 100000 --test-episodes 100 --display 0 --time-budget 10

# Fenêtre interactive parcourant tous les graphes de results/
python -m src.benchmarking.show_results

# Dashboard web — entraînement live (SSE), comparaison, grid search, playback d'épisodes
python -m src.web.app
# Ouvre http://localhost:5001

# Rapport HTML interactif du run (métriques, courbes Chart.js, reproduction)
python -m src.main --algorithm q-learning --train-episodes 5000 \
    --test-episodes 100 --display 0 --report
# → results/reports/q-learning_<horodatage>.html (fichier unique, thème sombre, annexe benchmark auto si results/ présent)
```

### Principales options CLI

| Option              | Description                                              |
| ------------------- | -------------------------------------------------------- |
| `--mode`            | `user` (réglage manuel) ou `time-limited` (préréglé)     |
| `--algorithm`       | `random`, `q-learning`, `sarsa`, `monte-carlo`, `dqn`    |
| `--train-episodes`  | Nombre d'épisodes d'entraînement                         |
| `--test-episodes`   | Nombre d'épisodes d'évaluation                           |
| `--lr`              | Taux d'apprentissage (alpha)                             |
| `--gamma`           | Facteur d'actualisation                                  |
| `--epsilon`         | Taux d'exploration initial                               |
| `--display`         | Nombre d'épisodes à afficher après évaluation (0 désactive) |
| `--render-mode`     | `auto` / `human` (pygame) / `ansi` (terminal)            |
| `--step-delay`      | Délai entre étapes pendant l'affichage (s)               |
| `--reward-mode`     | `default` ou `shaped` (potentiel Manhattan)              |
| `--time-budget`     | Budget temps d'entraînement (s) — arrête au seuil        |
| `--report`          | Génère un rapport HTML interactif du run dans `results/reports/` |

## Structure du projet

```
T-AIA-902-PAR_12/
├── AGENTS.md                       # Fiche technique des agents
├── README.md                       # Ce fichier
├── requirements.txt
├── Docs/
│   └── Projet T-AIA-902.pdf        # Sujet officiel
├── src/
│   ├── main.py                     # Point d'entrée, CLI
│   ├── agents/
│   │   ├── base_agent.py           # Classe abstraite Agent
│   │   ├── random_agent.py         # Baseline brute-force
│   │   ├── q_learning.py           # Q-Learning tabulaire
│   │   ├── sarsa.py                # SARSA (TD on-policy)
│   │   ├── monte_carlo.py          # Monte Carlo first-visit
│   │   └── dqn.py                  # Deep Q-Learning (PyTorch, GPU cross-platform CUDA/MPS/CPU)
│   ├── environment/
│   │   ├── taxi_env.py             # Wrapper Taxi-v3 (+ reward shaping)
│   │   └── taxi_multi_env.py       # Bonus : env 2 passagers (57 600 états)
│   ├── training/
│   │   └── trainer.py              # Boucles d'entraînement / évaluation
│   ├── benchmarking/
│   │   ├── metrics.py              # Stats par agent + lissage
│   │   ├── visualizer.py           # Courbes / barres / heatmaps
│   │   ├── run_benchmark.py        # Orchestrateur Taxi-v3
│   │   ├── compare_reward_shaping.py # default vs shaped
│   │   ├── grid_search.py          # Grille alpha × gamma
│   │   └── run_multi_benchmark.py  # Bonus 2 passagers
│   ├── utils/
│   │   └── config.py               # Gestion des hyperparamètres
│   ├── web/                        # Dashboard Flask (localhost:5001)
│   │   ├── app.py                  # Serveur Flask + routes
│   │   ├── training_service.py     # Entraînement en thread + streaming SSE
│   │   ├── model_registry.py       # Scan/chargement/évaluation des modèles
│   │   ├── episode_player.py       # Données de playback pas-à-pas
│   │   ├── templates/              # Vues Jinja2 (dashboard, compare, models, grid_search, playback)
│   │   └── static/                 # CSS (thème sombre) + JS (Chart.js live)
│   └── reporting/                  # Rapport HTML interactif post-entraînement (--report)
│       ├── report_generator.py     # Préparation données + rendu Jinja2
│       ├── annex.py                # Chargeurs annexe benchmark (results/)
│       ├── templates/report.html   # Template (Chart.js inliné, autonome)
│       └── vendor/chart.umd.min.js # Chart.js 4.4.1 vendored
├── tests/                          # 75 tests pytest (agents/env/métriques/trainer/web/reporting)
├── models/                         # Q-tables et modèles entraînés
├── results/                        # Graphiques et résultats de benchmark
├── report/                         # Document de rapport
└── venv/                           # Environnement virtuel Python
```

## Algorithmes implémentés

| #   | Algorithme                       | Statut     | Fichier                       |
| --- | -------------------------------- | ---------- | ----------------------------- |
| 1   | **Brute-force (Random Agent)**   | ✅ Terminé | `src/agents/random_agent.py`  |
| 2   | **Q-Learning tabulaire**         | ✅ Terminé | `src/agents/q_learning.py`    |
| 3   | **Deep Q-Learning (DQN)**        | ✅ Terminé | `src/agents/dqn.py`           |
| 4   | **SARSA** (TD on-policy)         | ✅ Terminé | `src/agents/sarsa.py`         |
| 5   | **Monte Carlo** (first-visit)    | ✅ Terminé | `src/agents/monte_carlo.py`   |

### Résultats de référence (Random Agent)

| Métrique                     | Valeur     |
| ---------------------------- | ---------- |
| Récompense moyenne           | ~ -775     |
| Nombre moyen d'étapes        | ~ 196      |
| Temps moyen par épisode      | ~ 1.0 ms   |

## Hyperparamètres clés (Q-Learning)

| Paramètre                     | Valeur par défaut | Description                          |
| ----------------------------- | ----------------- | ------------------------------------ |
| `learning_rate` (alpha)       | 0.1               | Taux d'apprentissage                 |
| `discount_factor` (gamma)     | 0.99              | Facteur d'actualisation              |
| `epsilon`                     | 1.0               | Taux d'exploration initial           |
| `epsilon_decay`               | 0.995             | Décroissance d'epsilon               |
| `epsilon_min`                 | 0.01              | Valeur minimale d'epsilon            |
| `n_episodes`                  | 10000             | Nombre d'épisodes d'entraînement     |

## Métriques de benchmark

- Récompense moyenne / médiane / écart-type par épisode
- Nombre moyen / médian d'étapes par épisode
- Temps moyen par épisode (ms)
- Taux de réussite (= % d'épisodes avec récompense > 0)
- Courbe de convergence (moyenne glissante)
- Comparaison cross-algorithmes (Random vs Q-Learning vs SARSA vs MC vs DQN)
- Sensibilité à `epsilon_decay`

### Résultats benchmark — 5000 épisodes train / 100 eval

| Agent        | Reward moy. | Steps moy. | Réussite | Train wall (s) |
| ------------ | ----------- | ---------- | -------- | -------------- |
| Random       | -784,43     | 198,98     | 0 %      | 0,30           |
| Q-Learning   | +8,13       | 12,87      | 100 %    | 6,45           |
| SARSA        | +7,78       | 13,22      | 100 %    | 4,67           |
| Monte Carlo  | -82,99      | 94,75      | 55 %     | 10,85          |
| DQN          | +7,49       | 13,51      | 100 %    | 470,31         |

> Q-Learning offre le meilleur rapport performance / coût d'entraînement. Voir `report/RAPPORT.md` pour la justification détaillée.

## Avancement

- ✅ **Partie 1 — Setup + Brute-force** : structure du projet, classes de base, agent aléatoire, boucle d'entraînement, configuration JSON, CLI.
- ✅ **Partie 2 — Q-Learning tabulaire** : exploration epsilon-greedy avec décroissance, Q-table 500×6, sauvegarde/chargement.
- ✅ **Partie 3 — Deep Q-Learning (DQN)** : MLP PyTorch (128/128), replay buffer 50k, target network synchronisé toutes les 500 mises à jour, GPU auto-détecté cross-platform (CUDA / Apple MPS / CPU ; AMD via ROCm).
- ✅ **Partie 4 — Benchmarking** : `src/benchmarking/{metrics,visualizer,run_benchmark}.py` — courbes de convergence, comparatifs, heatmaps Q-table, sweep d'hyperparamètre.
- ✅ **Bonus algorithmes** : SARSA (TD on-policy) et Monte Carlo first-visit ajoutés et intégrés au benchmark.
- ✅ **Reward shaping** : potentiel Manhattan via `--reward-mode shaped`, comparaison fournie (`results/reward_shaping_*`).
- ✅ **Grid search** `(α, γ)` sur Q-Learning (`src/benchmarking/grid_search.py`).
- ✅ **Extension bonus du sujet** : `TaxiMultiEnv` à 2 passagers et 4 emplacements (57 600 états), benchmark dédié (`src/benchmarking/run_multi_benchmark.py`).
- ✅ **Tests unitaires** : 75 tests `pytest` (`tests/`) couvrant agents, env, métriques, trainer (time-budget), services web (training service, model registry, episode player) et rapport HTML (`src/reporting/`), annexe benchmark auto-incluse et thème sombre.
- ✅ **Affichage d'épisodes** : `--render-mode {auto,human,ansi}` + `--step-delay`, fenêtre pygame ou rendu texte annoté.
- ✅ **Mode time-limited réel** : `--time-budget SECONDES` arrête l'entraînement quand le budget est atteint.
- ✅ **Visualiseur de résultats** : `python -m src.benchmarking.show_results` ouvre une fenêtre interactive parcourant tous les PNG de `results/`.
- ✅ **Rapport HTML interactif** : `--report` génère un fichier autonome (Chart.js inliné) avec métriques train/eval, courbes interactives (lissage ajustable), histogramme d'évaluation et commande de reproduction.

Voir [`AGENTS.md`](./AGENTS.md) pour le détail technique de chaque agent.

## Équipe

Projet réalisé par le groupe **PAR_12** — Epitech MSc Pro, promotion 2026.

---

## Ma contribution (Zeyu HOU)

Projet d'équipe Epitech (mai – juillet 2026). Mes commits portent sur :

- **Algorithmes** : agent Deep Q-Learning (DQN, avec support GPU), SARSA et Monte Carlo, en plus du Q-Learning.
- **Benchmarking** : module de comparaison des algorithmes (récompense, taux de succès, temps d'entraînement), grid search sur alpha / gamma, reward shaping.
- **Environnement** : variante à 2 passagers et tests unitaires de l'environnement.
- **Visualisation** : affichage des épisodes (pygame / ANSI), mode à durée limitée, visualiseur de résultats.
- **Rapport** : rédaction du rapport et du README (démarche d'optimisation, tableau de conformité au sujet).
