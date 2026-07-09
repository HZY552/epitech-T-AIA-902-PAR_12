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

---

## Addendum v2 — Annexe benchmark + thème sombre (validé en session, 2026-07-04)

Demande utilisateur après livraison v1 : intégrer les artefacts de `results/` au rapport et revoir le style.

### A. Annexe benchmark (auto-incluse)

Nouveau module `src/reporting/annex.py` : `load_annex(results_dir="results") -> dict | None`.
Chaque bloc n'apparaît que si ses fichiers existent (dégradation propre, aucun flag CLI en plus) :

1. **Benchmark 5 algos** : tableau depuis `summary.json` + 3 bar charts Chart.js interactifs
   (reward moyen, steps moyens, taux de réussite) construits depuis les données JSON —
   pas de PNG statique pour ce qui a des données ; figures `convergence.png`,
   `reward_distribution.png`, `sweep_epsilon_decay.png` embarquées en base64.
2. **Grid search α×γ** : tableau depuis `grid_alpha_gamma.json` + `grid_alpha_gamma.png`.
3. **Reward shaping** : comparatif default/shaped depuis `reward_shaping_comparison.json` + PNG.
4. **Multi-env (2 passagers)** : tableau depuis `multi_summary.json` + `multi_convergence.png`.
5. **Galerie Q-tables** : les `qtable_*.png` trouvés.

`generate_report` gagne un paramètre `results_dir: str = "results"`. Taille attendue du
rapport complet : ~1,5-1,7 Mo (10 PNG base64 + Chart.js) — acceptable pour un fichier autonome.

### B. Thème sombre (méthode dataviz, palette validée)

Un seul thème, sombre, assorti au dashboard web. Rôles CSS (palette de référence dataviz) :
page `#0d0d0d`, surface `#1a1a19`, encres `#ffffff`/`#c3c2b7`/`#898781`, grille `#2c2c2a`,
bordure `rgba(255,255,255,.10)`.

Séries catégorielles (ordre FIXE, suit l'entité algorithme dans l'ordre de `summary.json`) :
`#3987e5` (bleu), `#199e70` (aqua), `#c98500` (jaune), `#008300` (vert), `#9085e9` (violet).
**Validée** par `validate_palette.js --mode dark --surface #1a1a19` : ALL CHECKS PASS,
WARN CVD ΔE 10,3 (bande 8-12) sur vert↔jaune → couvert par l'encodage secondaire
(les bar charts nomment chaque algo sur l'axe des catégories ; jamais d'identité par couleur seule).
Graphes du run : convergence = bleu, steps = violet, histogramme = aqua.
Marques : barres à coins arrondis 4px ancrées à la baseline, lignes 2px, grille discrète,
texte des valeurs en encre (jamais en couleur de série), `tabular-nums` sur les colonnes.

Ajouts UI : rangée de 4 **KPI tiles** en tête (reward moyen éval, steps moyens, taux de
réussite, temps d'entraînement) ; PNG matplotlib (fond blanc) présentés dans des cadres
clairs avec bordure pour rester lisibles sur fond sombre.

### C. Tests

- `load_annex` : dossier absent → None ; artefacts partiels → seuls les blocs présents ;
  PNG 1×1 de fixture pour les images.
- Rendu : annexe présente/absente sans crash, marqueurs du thème sombre, IDs v1 inchangés.
