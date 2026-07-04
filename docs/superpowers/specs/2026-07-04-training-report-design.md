# Spec — Rapport HTML interactif post-entraînement

**Date** : 2026-07-04 · **Projet** : T-AIA-902 Taxi Driver (PAR_12) · **Statut** : validé (design approuvé en session)

## 1. Contexte et objectif

Après un entraînement + évaluation via la CLI (`python -m src.main`), l'utilisateur doit pouvoir
obtenir un **rapport HTML autonome, interactif et détaillé** du run : scores, courbes, métriques,
hyperparamètres. Projet étudiant : propre, mais sans sur-ingénierie.

## 2. Périmètre

**Inclus**
- Génération d'un rapport pour **un run CLI** (`src.main`), un seul algorithme.
- Déclenchement **opt-in** par flag `--report`.
- Format : **un seul fichier HTML** autonome (ouvrable hors-ligne, rien d'autre sur le disque).
- Graphiques **interactifs** (Chart.js) : tooltips, légendes cliquables, fenêtre de lissage ajustable.

**Exclus (non-objectifs)**
- Rapport comparatif multi-algos du benchmark (`run_benchmark` garde ses PNG).
- Export depuis le dashboard web.
- Export PDF.
- Courbe d'epsilon « théorique » `ε·decayⁿ` : **vérifiée inexacte** — le decay ne s'applique que sur
  `terminated` (les épisodes tronqués à 200 steps ne décrémentent pas epsilon,
  cf. `src/agents/q_learning.py:48`), la formule fermée serait donc fausse en début d'entraînement.
- Heatmap Q-table (peu lisible en Chart.js ; disponible via le benchmark et le dashboard).

## 3. Architecture

```
src/reporting/
├── __init__.py                 # exporte generate_report
├── report_generator.py         # collecte données + rendu Jinja2 → Path du .html
├── templates/
│   └── report.html             # template Jinja2 : layout, CSS inline sobre, JS des charts
└── vendor/
    └── chart.umd.min.js        # Chart.js 4.4.1 vendored (même version que le dashboard web)
```

- **Jinja2** : déjà installé (dépendance de Flask), déjà le pattern du projet (`src/web/templates/`).
- **Chart.js vendored et inliné** dans chaque HTML généré (~200 Ko) : le rapport fonctionne
  hors-ligne, contrairement au CDN utilisé par le dashboard.
- Aucune nouvelle dépendance pip.

## 4. API

```python
def generate_report(
    algo_label: str,          # ex. "Tabular Q-Learning"
    config: Config,           # hyperparamètres + mode + device
    train_results: dict,      # {"rewards", "steps", "times"} retourné par Trainer.train()
    eval_results: dict,       # idem, retourné par Trainer.evaluate()
    output_dir: str = "results/reports",
) -> Path                     # chemin du fichier généré
```

- Aucune modification de `Trainer` : on consomme ses retours existants.
- Nom de fichier : `<algo-slug>_<YYYYMMDD-HHMMSS>.html` (ex. `q-learning_20260704-153012.html`).
- Métriques calculées via `src.benchmarking.metrics.compute_metrics` (réutilisation, pas de duplication).

## 5. Contenu du rapport

1. **En-tête** : titre, algorithme, date/heure, mode (`user`/`time-limited`), épisodes train/test,
   device (si DQN), tableau des hyperparamètres depuis `Config`.
2. **Commande de reproduction** : la ligne `python -m src.main ...` reconstituée depuis la config.
3. **Tableau métriques** double colonne Train | Eval : reward moyen/médian/écart-type,
   steps moyen/médian, taux de réussite (% reward > 0), temps moyen/épisode (ms), temps total.
4. **Courbe de convergence** (train) : rewards bruts (ligne fine/transparente) + moyenne glissante
   (ligne pleine), fenêtre de lissage **ajustable côté client** (select : 10 / 50 / 100 / 200 ;
   seules les options ≤ n_épisodes sont proposées ; défaut = la plus grande option ≤ n_épisodes/5,
   sinon 10).
5. **Courbe steps par épisode** (train) : même mécanique de lissage.
6. **Histogramme des rewards d'évaluation** (barres, bins calculés côté serveur).
7. Pied de page : groupe PAR_12, module T-AIA-902.

## 6. Données embarquées et interactivité

- Les séries (rewards/steps train, rewards/steps eval) sont injectées en **JSON inline** dans la page.
- **Sous-échantillonnage** : si une série dépasse 2 000 points, échantillonnage par pas régulier
  (stride) côté serveur pour garder le fichier léger ; le nombre de points d'origine est affiché.
  Le lissage client s'applique alors aux données sous-échantillonnées (approximation acceptable,
  mentionnée dans le rapport).
- Interactivité Chart.js standard : tooltips au survol, toggle des séries via la légende,
  select de fenêtre de lissage (moyenne glissante recalculée en JS).
- Pas de plugin de zoom (dépendances supplémentaires hammer.js/chartjs-plugin-zoom : hors périmètre).

## 7. CLI

- `--report` (booléen, défaut désactivé) dans `src/main.py`.
- Après train + eval : génération du rapport, chemin affiché sur stdout.
- Sans le flag : comportement strictement inchangé.

## 8. Gestion d'erreurs

- `output_dir` créé avec `mkdir(parents=True, exist_ok=True)`.
- Petits runs (ex. 10 épisodes) : options de lissage plafonnées à la taille de la série, pas de crash.
- Historique train vide (time-budget épuisé avant le 1er épisode) : rapport généré avec tableaux
  vides signalés « aucune donnée », pas d'exception.
- Échec de lecture du vendor Chart.js : erreur explicite (fichier du repo manquant = bug d'install).

## 9. Tests (pytest, suite existante)

- `generate_report` crée le fichier HTML au chemin attendu (nom slug + timestamp).
- Le HTML contient : nom de l'algo, valeurs de métriques clés, le JSON des séries,
  le source Chart.js inliné, les 3 canvas.
- Sous-échantillonnage : série de 5 000 points → ≤ 2 000 points embarqués ; série de 100 → intacte.
- Petit run (10 épisodes) : génération sans erreur.
- Parser CLI : `--report` accepté, défaut `False`.

## 10. Documentation

- README : exemple d'utilisation + ligne `--report` dans le tableau d'options + `src/reporting/`
  dans la structure.
- AGENTS.md : idem (structure + execution modes).

## 11. Décisions actées

| Décision | Choix | Raison |
| --- | --- | --- |
| Point d'entrée | CLI `src.main` seul | cœur du sujet Epitech ; benchmark/web hors périmètre |
| Format | HTML autonome unique | zéro dépendance de lecture, partage facile |
| Charts | Chart.js 4.4.1 inliné (vendored) | interactivité demandée ; déjà utilisé par le dashboard ; hors-ligne |
| Moteur template | Jinja2 | déjà installé (Flask), pattern existant du projet |
| Déclenchement | flag `--report` opt-in | zéro surprise, zéro ralentissement par défaut |
| Courbe epsilon | exclue | formule fermée inexacte (decay seulement sur `terminated`) |
| Zoom/pan | exclu | éviterait 2 libs JS de plus pour un gain marginal |
