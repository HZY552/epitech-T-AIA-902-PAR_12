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
- **Mode `time-limited`** : valeurs pré-tunées (`Config.optimized()`) et possibilité de borner l'entraînement par un budget temps via `--time-budget SECONDES`. Quand le budget est dépassé, l'entraînement s'arrête proprement (peu importe `--train-episodes`).

Le nombre d'épisodes d'entraînement et de test est toujours saisi par l'utilisateur (`--train-episodes`, `--test-episodes`).

### 2.4 Visualisation des épisodes

Le sujet exige aussi que le programme « display random episodes ». Après l'évaluation, `--display N` rejoue N épisodes avec ε = 0 et :

- `--render-mode human` : ouvre une fenêtre **pygame** (rendu graphique de la grille Taxi-v3) ;
- `--render-mode ansi` : rendu texte coloré dans le terminal, action et récompense annotées à chaque pas ;
- `--render-mode auto` (défaut) : choisit automatiquement `human` si `DISPLAY`/`WAYLAND_DISPLAY` est défini, sinon `ansi`.

Le délai entre étapes est ajustable via `--step-delay` (par défaut 0,4 s).

Pour visualiser les figures de benchmark dans une fenêtre interactive (navigation flèches gauche/droite, Home/End, q pour quitter) :

```bash
python -m src.benchmarking.show_results
```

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

Le **coût d'entraînement** de chaque algorithme (colonne « Train wall ») est visualisé en échelle logarithmique dans `results/training_time.png` : il met en évidence l'écart d'un facteur ~70 entre le DQN (470 s) et les méthodes tabulaires (5-7 s) pour une qualité finale identique. La **distribution détaillée** des récompenses par épisode (histogrammes) est disponible dans `results/reward_histograms.png`, qui rend explicite la bimodalité de Monte Carlo (cf. §4.1).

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

**Monte Carlo** présente un comportement intéressant et asymétrique : médiane des étapes = 17 (proche de l'optimum 13), mais moyenne = 94,75 et taux de réussite seulement 55 %. La distribution est **bimodale** (visible dans `results/reward_histograms.png` : un pic à ~-200 pour les épisodes tronqués et un pic près de l'optimum, la moyenne rouge tombant dans le creux entre les deux modes) :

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

La fonction de récompense native de Taxi-v3 (-1/pas, -10 illégal, +20 succès) est suffisamment informative pour permettre la convergence de Q-Learning : la pénalité par pas pousse l'agent à minimiser le nombre d'étapes, et la récompense terminale +20 est largement supérieure au coût cumulé d'un trajet optimal (~13 × −1 = −13, total +7).

Pour comparer, on a aussi testé un **reward shaping potentiel** basé sur la distance Manhattan vers le sous-objectif courant (origine du passager si non récupéré, destination sinon) : `r' = r + γ·Φ(s') − Φ(s)` avec `Φ(s) = −distance_Manhattan`. Ce shaping est admissible (potential-based) et préserve donc la politique optimale. Mesures à 2 000 épisodes (Q-Learning, évaluation sous récompense native pour comparaison équitable, voir `src/benchmarking/compare_reward_shaping.py`) :

| Mode      | Récompense | Étapes | Réussite |
| --------- | ---------- | ------ | -------- |
| `default` | -41,50     | 57,46  | 76 %     |
| `shaped`  | **-4,03**  | **23,77** | **94 %** |

Le shaping accélère donc la convergence d'un facteur ~2 sur le nombre d'épisodes nécessaires. Pour le benchmark final à 5 000 épisodes les deux modes convergent vers la même politique, ce qui confirme l'admissibilité du shaping.

### 4.4 Démarche d'optimisation incrémentale

Le sujet insiste : « *the most important benchmark is the one you got with your first non-optimized algorithm. Start from here and then make improvements.* » Voici la trajectoire effective de notre projet :

| Étape | Configuration                                              | Reward (eval) | Steps  | Réussite | Commentaire                                              |
| ----- | ---------------------------------------------------------- | ------------- | ------ | -------- | -------------------------------------------------------- |
| 0     | **Brute-force aléatoire** (Random Agent)                   | -784          | 199    | 0 %      | Baseline « first non-optimized » exigée par le sujet     |
| 1     | Q-Learning naïf (α = 0,1, γ = 0,99, 5000 ep, défauts)      | +8,13         | 12,87  | 100 %    | Saut massif : tabular suffit, le problème est résolu     |
| 2     | Q-Learning + α = 0,3 (grid search, 2000 ep)                | +8,22         | 12,78  | 100 %    | Convergence 2,5× plus rapide à qualité égale             |
| 3     | Q-Learning + reward shaping (Manhattan, 2000 ep)           | -4,03 vs -41,5 (default) | 23,8 vs 57,5 | 94 % vs 76 % | Convergence accélérée, politique optimale préservée |
| 4     | DQN (PyTorch, ROCm, 5000 ep)                               | +7,49         | 13,51  | 100 %    | Même qualité que tabular, mais 70× plus lent à entraîner |
| 5     | Bonus : env 2 passagers (57 600 états, Q-Learning 50k ep) | +20,25        | 21,75  | 100 %    | Approche tabular reste valide à 100× la taille d'état    |

**Leçons** :

- L'algorithme de base (Q-Learning tabular) est suffisant ; il n'y a pas eu besoin de switch vers une famille plus riche.
- Les gains d'optimisation ont porté sur la **vitesse de convergence** plutôt que sur la qualité finale (qui plafonne au plafond théorique de Taxi-v3 dès l'étape 1).
- L'ajout du DQN (étape 4) a été instructif **par la négative** : il valide que la complexité supplémentaire n'apporte rien sur ce problème.
- L'extension bonus (étape 5) confirme que le pipeline mis en place se généralise sans refactoring lourd.

### 4.5 Recherche en grille des hyperparamètres

Une recherche en grille `(α, γ)` sur `α ∈ {0,05; 0,1; 0,3; 0,5}` × `γ ∈ {0,9; 0,95; 0,99}` (Q-Learning, 2 000 épisodes, voir `src/benchmarking/grid_search.py`) confirme que :

- `α = 0,05` est trop conservateur (43-48 % de réussite à 2 000 épisodes).
- `α = 0,1` (notre défaut) atteint 77-83 %.
- `α = 0,3-0,5` converge à 100 % en seulement 2 000 épisodes.
- L'effet de `γ` est secondaire dans cette plage (0,9 et 0,99 donnent des résultats équivalents).

Voir `results/grid_alpha_gamma.png` pour la heatmap complète. La valeur par défaut `α = 0,1` reste un choix conservateur qui converge sur 5 000 épisodes ; pour une convergence plus rapide on recommande `α = 0,3`.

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

## 6. Extension bonus — environnement à 2 passagers

Le sujet propose en bonus de créer une extension où le taxi prend en charge 2 passagers, chacun avec leurs 4 emplacements possibles d'origine et de destination. C'est implémenté dans `src/environment/taxi_multi_env.py` (`TaxiMultiEnv`) :

- Grille 5×5 et 4 emplacements fixes (R, G, Y, B), comme Taxi-v3.
- 2 passagers, chacun avec son `(origine, destination)` tirée parmi les 4 emplacements (origine ≠ destination), réinitialisés à chaque épisode.
- Le taxi ne transporte qu'un passager à la fois.
- Statuts par passager : `at_origin / in_taxi / delivered`.
- Mêmes 6 actions (S, N, E, W, Pickup, Dropoff). Pickup et Dropoff opèrent sur le passager présent à la position du taxi (selon le statut).
- Récompense : -1/pas, -10 pickup/dropoff illégal, +20 par dépose réussie. L'épisode termine quand les 2 passagers sont déposés.

**Espace d'états** : `25 × 3² × 4⁴ = 57 600` — 115× plus grand que Taxi-v3 (500 états).

### 6.1 Résultats sur l'extension

Q-Learning entraîné 50 000 épisodes (`α = 0,3`, `γ = 0,99`, `epsilon_decay = 0,9995`, `epsilon_min = 0,05`), évaluation sur 200 épisodes (voir `src/benchmarking/run_multi_benchmark.py` et `results/multi_summary.json` / `results/multi_convergence.png`) :

| Agent                          | Récompense moy. | Étapes moy. | Réussite | Train wall |
| ------------------------------ | --------------- | ----------- | -------- | ---------- |
| Random (baseline)              | **-1883**       | 479,6       | **0 %**  | 0 s        |
| Q-Learning (default)           | **+20,25**      | 21,75       | **100 %**| 25,1 s     |
| Q-Learning (shaped Manhattan)  | **+20,56**      | 21,44       | **100 %**| 31,2 s     |

L'agent atteint la politique optimale (~21 pas pour le double trajet, récompense ~+20 = 2×20 - 21 pas). Ratio brute-force vs RL : récompense améliorée d'un facteur ~93 (en valeur absolue), pas réduits de 22×. Le reward shaping apporte un léger gain (21,4 vs 21,8 pas) sans changement sur le taux de réussite, ce qui valide à nouveau l'admissibilité du potentiel.

**Remarque** : un `epsilon_decay` plus lent (0,9995 vs 0,995) est nécessaire pour couvrir cet espace d'états plus grand pendant la phase d'exploration.

## 7. Tests unitaires

Une suite `pytest` (`tests/`) couvre :
- la conformité au contrat `BaseAgent` pour les 5 agents (action dans la plage, Q-table dimensions, mise à jour effective sur `learn`) ;
- le comportement spécifique de SARSA (planification de `a'`) et Monte Carlo (mise à jour uniquement sur `done`) ;
- la décroissance d'epsilon clampée à `epsilon_min` ;
- la pipeline DQN (`act` + `learn` sur 3 transitions, taille du buffer) ;
- l'environnement Taxi-v3 et le wrapper `reward_mode = "shaped"` ;
- l'environnement bonus `TaxiMultiEnv` : encodage/décodage, génération origine ≠ destination, séquence pickup → dropoff réussie, pénalité illégale ;
- les fonctions de `src/benchmarking/metrics.py` (success rate, lissage, moyenne cumulative) ;
- la boucle `Trainer` : retours bien formés et arrêt anticipé sur `max_time_s` (test du `--time-budget`) ;
- les services du dashboard web : `TrainingService` (cycle de vie du thread, streaming SSE), `ModelRegistry` (scan/chargement/évaluation) et `EpisodePlayer` (playback pas-à-pas) ;
- le module de rapport HTML (`src/reporting/`) : helpers de données (sous-échantillonnage, histogramme, lissage), génération du fichier autonome, flag CLI `--report`, annexe benchmark (chargeurs results/).

Exécution : `pytest tests/ -v` → **75 tests passants** (71 fonctions, dont 2 paramétrées sur les 3 agents tabulaires → 75 cas collectés).

## 8. Conclusion

Le projet implémente cinq agents couvrant trois familles d'algorithmes (brute-force, TD tabulaire, deep RL) et un quatrième (MC) à titre de comparaison méthodologique. Tous les agents partagent la même interface, la même boucle d'entraînement et le même point d'entrée CLI, ce qui permet un benchmark équitable.

**Recommandation** : sur Taxi-v3, le **Q-Learning tabulaire** offre le meilleur rapport performance / coût d'entraînement. Le DQN reste pertinent pour valider l'extensibilité du pipeline à des environnements plus grands.

Tous les artefacts (CSV, JSON, figures PNG) sont reproductibles via :

```bash
python -m src.benchmarking.run_benchmark --train-episodes 5000 --eval-episodes 100
```

## 9. Vérifications par rapport au sujet

| Exigence (PDF Epitech v 1.4)                                              | Implémentation                                              |
| -------------------------------------------------------------------------- | ----------------------------------------------------------- |
| Solve Taxi-v3 with optimized model-free episodic learning                  | 5 algorithmes implémentés (`src/agents/`)                   |
| User mode + time-limited mode                                              | `--mode user|time-limited`                                  |
| Train + test episodes entered by user                                      | `--train-episodes`, `--test-episodes` (requis CLI)          |
| Time-limited reduces steps **in a given time**                             | `--time-budget SECONDES` (arrêt anticipé)                   |
| Output mean time + mean rewards                                            | `Trainer.print_results` (sortie standard)                   |
| Display random episodes                                                    | `--display N` + `--render-mode {auto,human,ansi}`           |
| Benchmark with as many metrics as possible                                 | reward/steps mean+median+std, success rate, ms/ep, wall     |
| Several parameters and rewards definition                                  | `epsilon_decay` sweep + grid `(α,γ)` + reward shaping       |
| Naive bruteforce comparison                                                | `RandomAgent`                                               |
| Document with commentaries / optimization strategy / graphics / arrays     | `report/RAPPORT.md` + `results/*.png` + tables              |
| Other comparison algorithms (Q-Learning vs DQN)                            | Random vs Q-Learning vs SARSA vs MC vs DQN                  |
| Bonus : 2 passengers, 4 locations each                                     | `TaxiMultiEnv` (57 600 états)                               |

## 10. Annexes

### Fichiers de résultats

| Fichier                                       | Contenu                                                  |
| --------------------------------------------- | -------------------------------------------------------- |
| `results/summary.csv` / `summary.json`        | Métriques agrégées par agent (Taxi-v3)                   |
| `results/raw_eval.json`                       | Récompenses brutes par épisode (pour reanalyse)          |
| `results/convergence.png`                     | Courbes de convergence par algorithme                    |
| `results/eval_comparison.png`                 | Comparaison reward / steps / réussite                    |
| `results/reward_distribution.png`             | Boxplot des récompenses                                  |
| `results/training_time.png`                   | Coût d'entraînement par algorithme (échelle log)         |
| `results/reward_histograms.png`               | Histogrammes des récompenses (bimodalité Monte Carlo)    |
| `results/qtable_*.png`                        | Heatmaps des Q-tables tabulaires                         |
| `results/sweep_epsilon_decay.png`             | Sensibilité à `epsilon_decay`                            |
| `results/grid_alpha_gamma.png` / `.json`      | Heatmaps de la grille `(α, γ)`                           |
| `results/reward_shaping_comparison.json`      | Comparaison default vs shaped à 2 000 épisodes           |
| `results/reward_shaping_convergence.png`      | Courbes correspondantes                                  |
| `results/multi_summary.json`                  | Résultats sur l'extension 2 passagers                    |
| `results/multi_convergence.png`               | Convergence Q-Learning sur 2 passagers                   |
| `models/dqn_taxi.pt`                          | Checkpoint DQN Taxi-v3 entraîné                          |

### Reproduction

```bash
# Benchmark principal (5 agents Taxi-v3 + sweep epsilon_decay)
python -m src.benchmarking.run_benchmark --train-episodes 5000 --eval-episodes 100

# Régénérer training_time.png + reward_histograms.png sans réentraîner
# (à lancer dès que results/summary.json et results/raw_eval.json sont à jour)
python -m src.benchmarking.plot_from_results

# Comparaison reward shaping
python -m src.benchmarking.compare_reward_shaping --episodes 2000

# Grid search alpha × gamma
python -m src.benchmarking.grid_search --episodes 2000

# Extension bonus 2 passagers
python -m src.benchmarking.run_multi_benchmark --episodes 50000 --eval-episodes 200

# Tests
pytest tests/ -v
```
