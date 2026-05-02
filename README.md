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
```

### Principales options CLI

| Option              | Description                                              |
| ------------------- | -------------------------------------------------------- |
| `--mode`            | `user` (réglage manuel) ou `time-limited` (préréglé)     |
| `--algorithm`       | `random`, `q-learning`, `dqn`                            |
| `--train-episodes`  | Nombre d'épisodes d'entraînement                         |
| `--test-episodes`   | Nombre d'épisodes d'évaluation                           |
| `--lr`              | Taux d'apprentissage (alpha)                             |
| `--gamma`           | Facteur d'actualisation                                  |
| `--epsilon`         | Taux d'exploration initial                               |
| `--display`         | `1` pour afficher les épisodes, `0` pour désactiver      |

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
│   │   ├── q_learning.py           # Q-Learning tabulaire (TODO)
│   │   └── dqn.py                  # Deep Q-Learning (TODO)
│   ├── environment/
│   │   └── taxi_env.py             # Wrapper autour de Taxi-v3
│   ├── training/
│   │   └── trainer.py              # Boucles d'entraînement / évaluation
│   ├── benchmarking/
│   │   ├── metrics.py              # Calcul des métriques (TODO)
│   │   └── visualizer.py           # Génération de graphiques (TODO)
│   └── utils/
│       └── config.py               # Gestion des hyperparamètres
├── models/                         # Q-tables et modèles entraînés
├── results/                        # Graphiques et résultats de benchmark
├── report/                         # Document de rapport
└── venv/                           # Environnement virtuel Python
```

## Algorithmes implémentés

| #   | Algorithme                       | Statut     | Fichier                       |
| --- | -------------------------------- | ---------- | ----------------------------- |
| 1   | **Brute-force (Random Agent)**   | ✅ Terminé | `src/agents/random_agent.py`  |
| 2   | **Q-Learning tabulaire**         | 🔲 En dev  | `src/agents/q_learning.py`    |
| 3   | **Deep Q-Learning (DQN)**        | 🔲 À faire | `src/agents/dqn.py`           |
| 4   | _(Optionnel)_ **SARSA**          | 🔲 À faire | —                             |
| 5   | _(Optionnel)_ **Monte Carlo**    | 🔲 À faire | —                             |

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

- Récompense moyenne par épisode
- Nombre moyen d'étapes par épisode
- Temps moyen par épisode
- Taux de réussite (%)
- Courbe de convergence
- Comparaison entre algorithmes (brute-force vs Q-Learning vs DQN)

## Avancement

- ✅ **Partie 1 — Setup + Brute-force** : structure du projet, classes de base, agent aléatoire, boucle d'entraînement, configuration JSON, CLI.
- 🔲 **Partie 2 — Q-Learning tabulaire** : exploration epsilon-greedy avec décroissance, Q-table 500×6, sauvegarde/chargement (~ 20 étapes, ~ +8 de récompense attendus).
- 🔲 **Partie 3 — Deep Q-Learning (DQN)** : réseau de neurones PyTorch, replay buffer, target network.
- 🔲 **Partie 4 — Benchmarking + Rapport** : courbes de convergence, comparatifs, heatmaps, rédaction du rapport.

Voir [`AGENTS.md`](./AGENTS.md) pour le détail technique de chaque agent.

## Équipe

Projet réalisé par le groupe **PAR_12** — Epitech MSc Pro, promotion 2026.
