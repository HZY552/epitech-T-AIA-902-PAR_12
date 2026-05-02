# T-AIA-902 — Taxi Driver
## Rapport de projet — Groupe PAR_12

---

## 1. Contexte et objectif

L'environnement Gymnasium **Taxi-v3** simule un taxi sur une grille 5×5 qui doit récupérer un passager à un emplacement aléatoire (R, G, Y, B) puis le déposer à une destination demandée. L'espace d'états est discret de taille 500 (`taxi_row × taxi_col × passenger_loc × destination = 5×5×5×4`), l'espace d'actions discret de taille 6 (`South, North, East, West, Pickup, Dropoff`).

Récompenses natives :

| Événement                                  | Récompense |
| ------------------------------------------ | ---------- |
| Chaque pas de déplacement                  | -1         |
| `Pickup` ou `Dropoff` illégal              | -10        |
| `Dropoff` du passager au bon endroit       | +20        |

Une politique optimale résout le problème en ~13 étapes en moyenne et obtient une récompense moyenne de ~+8.

**Objectif** : entraîner un agent par apprentissage par renforcement model-free, le comparer à une baseline brute-force, et justifier les choix d'algorithme et d'hyperparamètres.

## 2. Méthodologie

### 2.1 Architecture logicielle

Tous les agents implémentent l'interface `BaseAgent` (`act`, `learn`, `save`, `load`, `name`) ce qui permet de partager la même boucle d'entraînement / évaluation (`Trainer`) et le même point d'entrée CLI (`src/main.py`). La même configuration `Config` (dataclass + JSON) sert pour les hyperparamètres.

### 2.2 Algorithmes comparés

| Algorithme           | Type                | Politique     | Mise à jour                                     |
| -------------------- | ------------------- | ------------- | ----------------------------------------------- |
| **Random**           | Brute-force         | Uniforme      | Aucune                                          |
| **Q-Learning**       | TD off-policy       | ε-greedy      | `Q ← Q + α(r + γ·max Q' − Q)`                   |
| **SARSA**            | TD on-policy        | ε-greedy      | `Q ← Q + α(r + γ·Q(s',a') − Q)` avec a' suivi  |
| **Monte Carlo**      | First-visit MC      | ε-greedy      | Mise à jour à la fin de l'épisode (retour Gᵗ)  |
| **Deep Q-Learning**  | DQN (PyTorch)       | ε-greedy      | TD avec replay buffer + target network         |

L'état est encodé en one-hot 500-dim pour le DQN. Le réseau est un MLP `500 → 128 → 128 → 6` (ReLU), entraîné avec Adam et perte SmoothL1, replay buffer de 50 000 transitions, target network synchronisé toutes les 500 mises à jour. L'exécution est faite sur GPU AMD via PyTorch ROCm.

### 2.3 Modes d'exécution

Conformément au sujet :

- **Mode `user`** : tous les hyperparamètres sont exposés en CLI (`--lr`, `--gamma`, `--epsilon`, `--epsilon-decay`, `--epsilon-min`, plus les paramètres DQN dédiés).
- **Mode `time-limited`** : valeurs pré-tunées (`Config.optimized()`).

Le nombre d'épisodes d'entraînement et de test est toujours saisi par l'utilisateur (`--train-episodes`, `--test-episodes`).

### 2.4 Métriques

Pour chaque agent, à l'évaluation (ε = 0) sur 100 épisodes :

- récompense moyenne, médiane, écart-type
- nombre de pas moyen, médian, écart-type
- temps moyen par épisode (ms)
- **taux de réussite** = proportion d'épisodes avec récompense > 0 (équivalent à un dropoff réussi sur Taxi-v3)

À l'entraînement, on enregistre la récompense par épisode pour tracer la **courbe de convergence** (moyenne glissante sur fenêtre = 100 épisodes).

## 3. Résultats

### 3.1 Benchmark principal — 5000 épisodes d'entraînement, 100 d'évaluation

Configuration : seed = 42, `epsilon_decay = 0.995`, `gamma = 0.99`, `alpha = 0.1`, GPU AMD RX 6600 XT via PyTorch ROCm 7.2.

| Agent        | Reward moy.  | Reward méd.  | Steps moy.   | Steps méd.  | Réussite | Train wall (s) | ms/ep eval |
| ------------ | ------------ | ------------ | ------------ | ----------- | -------- | -------------- | ---------- |
| Random       | **-784,43**  | -780,5       | 198,98       | 200         | **0 %**  | 0,30           | 2,91       |
| Q-Learning   | **+8,13**    | +8           | 12,87        | 13          | **100 %**| 6,45           | 0,27       |
| SARSA        | **+7,78**    | +8           | 13,22        | 13          | **100 %**| 4,67           | 0,24       |
| Monte Carlo  | **-82,99**   | +4           | 94,75        | 17          | **55 %** | 10,85          | 1,53       |
| DQN          | **+7,49**    | +7           | 13,51        | 14          | **100 %**| 470,31         | 7,90       |

Source : `results/summary.csv` / `results/summary.json`. Figures : `results/eval_comparison.png`, `results/reward_distribution.png`.

### 3.2 Courbe de convergence

`results/convergence.png` superpose la récompense moyenne lissée (fenêtre = 100) durant l'entraînement pour Q-Learning, SARSA, Monte Carlo et DQN. Constats :

- **Q-Learning et SARSA** convergent autour de l'épisode 1 000 vers une récompense ~+8.
- **DQN** converge plus tard (~épisode 3 000) mais atteint la même récompense.
- **Monte Carlo** progresse beaucoup plus lentement et reste très bruité même à 5 000 épisodes.

### 3.3 Heatmaps des Q-tables

`results/qtable_q-learning.png`, `qtable_sarsa.png`, `qtable_monte_carlo.png` montrent la valeur `Q(s, a)` sur 500 états × 6 actions. On observe que les Q-tables Q-Learning et SARSA sont quasi-identiques, alors que celle de Monte Carlo est nettement plus claire (plus d'états jamais visités → valeur 0).

### 3.4 Sensibilité à `epsilon_decay`

`results/sweep_epsilon_decay.png` compare Q-Learning entraîné avec `epsilon_decay ∈ {0,99 ; 0,995 ; 0,999}`. Constats :

- **0,99** : exploration coupée trop tôt (ε ≈ 0,01 dès l'épisode ~460), l'agent peut se figer dans une politique sous-optimale si la phase d'exploration n'a pas couvert assez d'états.
- **0,995** (défaut) : compromis efficace, atteint l'optimum vers 1 000 épisodes.
- **0,999** : exploration trop longue, atteint l'optimum plus tard (~3 000 épisodes) car le ratio actions aléatoires reste élevé pendant longtemps.

## 4. Justification des choix

### 4.1 Algorithme retenu pour le mode time-limited

**Q-Learning tabulaire** est le meilleur compromis sur Taxi-v3 :

- Atteint la performance optimale (+8 reward, 13 steps) en quelques secondes d'entraînement.
- Inférence en sub-milliseconde (lookup pur).
- Stable, reproductible, peu de paramètres à régler.

**DQN** atteint exactement les mêmes performances finales mais avec un coût d'entraînement ~70× supérieur (466 s vs 6,7 s) — l'overhead de lancement CUDA/HIP par étape n'est pas amorti sur un espace d'états aussi petit (500 états → encodage one-hot trivial). DQN n'apporte un avantage que lorsque l'espace d'états devient continu ou très grand.

**SARSA** donne des résultats équivalents à Q-Learning ; en pratique sur Taxi-v3 la différence on-policy / off-policy n'est pas mesurable car la politique optimale ne dépend pas du chemin d'exploration.

**Monte Carlo** présente un comportement intéressant et asymétrique : médiane des étapes = 17 (proche de l'optimum 13), mais moyenne = 94,75 et taux de réussite seulement 55 %. La distribution est **bimodale** :

- ~55 % des épisodes terminent en ~13-20 pas avec une récompense ~+8 (politique optimale apprise) ;
- ~45 % des épisodes échouent en plafonnant à 200 pas, indiquant des états initiaux pour lesquels la Q-table n'a jamais été mise à jour (ou mal estimée).

Causes :
1. Mise à jour uniquement à la fin de l'épisode → seulement 5 000 mises à jour (vs ~80 000 pour les méthodes TD avec ~16 steps/ep une fois convergées).
2. En phase d'exploration (ε élevé), les épisodes durent 200 pas (truncation Gymnasium) → returns très négatifs et bruités qui retardent la convergence.
3. Avec une politique partiellement convergée, certains états restent peu visités et leur Q-table conserve des valeurs initiales (zéros), d'où les échecs résiduels.

À 5 000 épisodes égaux, MC est donc nettement en retard ; à 20 000-30 000 épisodes il rejoindrait probablement Q-Learning, mais cela illustre exactement pourquoi les méthodes TD sont préférées sur ce type d'environnement.

### 4.2 Stratégie d'optimisation des hyperparamètres

Les valeurs retenues (`Config()` par défaut) :

| Paramètre        | Valeur | Justification                                                              |
| ---------------- | ------ | -------------------------------------------------------------------------- |
| `learning_rate`  | 0,1    | Suffisamment grand pour converger vite sur un Q-table 500×6.               |
| `discount_factor`| 0,99   | Standard ; valorise les récompenses futures (le +20 final).                |
| `epsilon`        | 1,0    | Exploration totale au démarrage.                                           |
| `epsilon_decay`  | 0,995  | Atteint ε_min en ~920 épisodes — couvre la phase d'exploration utile.     |
| `epsilon_min`    | 0,01   | Exploration résiduelle pour éviter de figer une politique sous-optimale.   |

Pour le DQN spécifiquement :

| Paramètre         | Valeur | Justification                                                          |
| ----------------- | ------ | ---------------------------------------------------------------------- |
| `dqn_lr`          | 5e-4   | Adam : valeur classique, stable.                                       |
| `hidden_dim`      | 128    | Suffisant pour 500 états one-hot.                                      |
| `batch_size`      | 64     | Compromis vitesse / variance du gradient.                              |
| `buffer_size`     | 50 000 | Couvre largement les transitions vues sur 5 000 épisodes.              |
| `target_update`   | 500    | Stabilise la cible TD sans figer le réseau.                            |
| `min_buffer`      | 1 000  | Évite d'apprendre sur trop peu d'expérience initiale.                  |

### 4.3 Définition des récompenses

La fonction de récompense native de Taxi-v3 (-1/pas, -10 illégal, +20 succès) est suffisamment informative pour permettre la convergence de Q-Learning sans reward shaping : la pénalité par pas pousse l'agent à minimiser le nombre d'étapes, et la récompense terminale +20 est largement supérieure au coût cumulé d'un trajet optimal (~13 × −1 = −13, total +7).

Aucun reward shaping (e.g. bonus sur la distance Manhattan vers le passager / la destination) n'a été nécessaire. C'est cohérent avec la littérature sur Taxi-v3 : le problème est suffisamment petit et la fonction de récompense suffisamment dense pour ne pas justifier de modifications.

## 5. Discussion

### 5.1 Brute-force vs RL

Le sujet rappelle qu'un agent brute-force peut prendre ~350 pas alors qu'un modèle RL fine-tuné en prend ~20. Nos chiffres confirment exactement cet ordre de grandeur :

- Random : 198,98 pas (limité par la troncation Gymnasium à 200, sinon serait bien pire), récompense -784,43.
- RL (Q-Learning, SARSA, DQN) : 12,87 / 13,22 / 13,51 pas, récompense +8,13 / +7,78 / +7,49.

Le ratio de pas est donc **~15×** et le ratio de récompense **~100×** (en valeur absolue), ce qui justifie pleinement l'approche RL.

### 5.2 Pourquoi DQN ne bat pas le Q-Learning tabulaire

Sur un problème discret avec un espace d'états de 500, le Q-table tabulaire est représentation **exacte** : chaque cellule peut être apprise séparément, sans approximation. Le DQN introduit une approximation de fonction (un MLP) qui généralise entre états — utile quand on a beaucoup d'états ou un espace continu, mais ici cette généralisation n'apporte rien et coûte de la stabilité. La conclusion (qui se vérifie dans la littérature) : **DQN n'a d'intérêt que quand le tabulaire devient infaisable.**

### 5.3 SARSA vs Q-Learning

SARSA est on-policy, Q-Learning est off-policy. Sur Taxi-v3, les deux convergent vers la même Q-table car :
- Il n'y a pas d'actions intrinsèquement risquées avec récompense très négative (à part les illégaux à -10, peu pénalisants).
- La politique optimale est déterministe et n'a pas de zone "à éviter".

Sur un problème de type "Cliff Walking", la différence serait nette (SARSA prend un chemin plus sûr mais plus long, Q-Learning prend l'optimal au bord de la falaise).

### 5.4 Monte Carlo : limitations observées

MC apprend uniquement à la fin d'un épisode. Au début de l'entraînement (ε ≈ 1), les épisodes durent 200 pas (truncation) et donnent des returns très négatifs et très bruités. Cela retarde la convergence. TD apprend dès la première transition, ce qui lui donne un avantage massif ici.

## 6. Conclusion

Le projet implémente cinq agents couvrant trois familles d'algorithmes (brute-force, TD tabulaire, deep RL) et un quatrième (MC) à titre de comparaison méthodologique. Tous les agents partagent la même interface, la même boucle d'entraînement et le même point d'entrée CLI, ce qui permet un benchmark équitable.

**Recommandation** : sur Taxi-v3, le **Q-Learning tabulaire** offre le meilleur rapport performance / coût d'entraînement. Le DQN reste pertinent pour valider l'extensibilité du pipeline à des environnements plus grands.

Tous les artefacts (CSV, JSON, figures PNG) sont reproductibles via :

```bash
python -m src.benchmarking.run_benchmark --train-episodes 5000 --eval-episodes 100
```

## 7. Annexes

- `results/summary.csv` — métriques agrégées par agent
- `results/summary.json` — même chose au format JSON
- `results/raw_eval.json` — récompenses brutes par épisode (pour reanalyse)
- `results/convergence.png` — courbes de convergence par algorithme
- `results/eval_comparison.png` — comparaison reward / steps / réussite
- `results/reward_distribution.png` — boxplot des récompenses
- `results/qtable_*.png` — heatmaps des Q-tables tabulaires
- `results/sweep_epsilon_decay.png` — sensibilité à `epsilon_decay`
- `models/dqn_taxi.pt` — checkpoint DQN entraîné
