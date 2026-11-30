# lichess-features

Recherche de parties d'échecs remarquables (du type « partie du mois » de Lichess) dans un dump mensuel de la base
Lichess (~90 millions de parties) : filtrage, calcul d'environ 70 features par partie, sélection statistique
des parties atypiques, puis PU learning appris sur les parties du mois pour ne garder que 20 parties.

```
dump Lichess (.pgn.zst, ~90 M parties)
   │  1. filtrer_parties.py      parties exploitables (Elo ≥ 1500, 20-120 coups, décisives, évaluées)
   │  2. filtrer_abandons.py     abandon gardé ssi le vainqueur a >= +3 dans la position finale
   │  2. analyse_features.py     ~70 features par partie (phase utile) + statistiques et graphiques
   ▼
features.parquet (quelques millions de parties)
   │  2. selection_pot.py        Mahalanobis robuste orientée, à longueur égale, + POT, par code ECO -> base unique
   ▼
base_selection.parquet (quelques milliers de candidates)
   │  3a. scraping.py            parties du mois du blog Lichess        (positifs P)
   │  3b. temoin.py              5 000 parties tirées au hasard          (non étiquetées U)
   │  3c. augmentation.py        Stockfish à profondeur fixe + features, pour P, U et les candidates
   │  3d. pu_learning.py         classifieur P contre U (Elkan-Noto) -> candidates étiquetées positives
   │  3e. echantillon_final.py   20 parties : score (précision, conclusion, mat), garde-fous, courtes/moyennes d'abord
   ▼
echantillon_final.csv (20 parties)          comparaison.py : 200 parties quelconques (10 blocs de 20)
```

Tout se pilote depuis le notebook **`main.ipynb`**, qui lance les scripts dans l'ordre, affiche tableaux et graphiques
et laisse de la place pour les commentaires. Chaque script peut aussi être lancé seul en ligne de commande.

## Structure du dépôt

```
lichess-features/
├── main.ipynb               notebook principal (toutes les étapes, tableaux, graphiques, commentaires)
├── README.md
├── requirements.txt
├── .gitignore               exclut les données, les parquets, les résultats, .venv
├── src/
│   ├── features_core.py     calcul des features d'une partie (module, ne se lance pas)
│   ├── outils.py            chemins, lecture rapide des dumps, extraction de lignes (module)
│   ├── correction.py        correction de l'effet de la longueur (module, étapes 2 et 3d)
│   ├── filtrer_parties.py   étape 1 : filtrage du dump
│   ├── filtrer_abandons.py  étape 2 : abandons conservés seulement si le vainqueur a >= +3
│   ├── analyse_features.py  étape 2 : features, statistiques, graphiques
│   ├── selection_pot.py     étape 2 : sélection Mahalanobis + POT
│   ├── scraping.py          étape 3a : parties du mois
│   ├── temoin.py            étape 3b : groupe témoin
│   ├── augmentation.py      étape 3c : Stockfish + features
│   ├── pu_learning.py       étape 3d : PU learning
│   ├── echantillon_final.py étape 3e : 20 parties
│   └── comparaison.py       200 parties tirées au hasard
├── exemples/
│   ├── mini_dump.pgn.zst    700 parties SYNTHÉTIQUES (coups au hasard) pour tester l'installation
│   └── gotm_exemple.pgn     40 « parties du mois » SYNTHÉTIQUES (test sans réseau)
├── tests/                   tests hors ligne (pytest)
└── donnees/                 vide dans le dépôt : vos données (ou ailleurs, voir plus bas)
```

## Installation

Python 3.10 ou plus récent.

```powershell
# Windows (PowerShell), à la racine du dépôt
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
```bash
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Stockfish** (étape 3c) ne s'installe pas avec pip : télécharger l'exécutable sur <https://stockfishchess.org/download/>
(Windows : version « x86-64-avx2 » pour un processeur récent), le décompresser hors du dépôt, puis indiquer son chemin :
variable d'environnement `STOCKFISH_PATH`, variable `STOCKFISH` du notebook, ou option `--stockfish`.

## Données (restent sur votre machine)

Les données ne sont jamais versionnées. Par défaut elles sont lues et écrites dans `donnees/` à la racine du dépôt ;
pour un autre emplacement (conseillé : un disque hors OneDrive), définir la variable `LICHESS_DATA`, ou régler
`DONNEES` dans le notebook, ou passer `--dossier` aux scripts.

1. Télécharger le dump mensuel sur <https://database.lichess.org> (`lichess_db_standard_rated_2026-01.pgn.zst`).
2. Le placer dans le dossier des données, sans le décompresser.

Fichiers produits dans le dossier des données :

| Étape | Fichiers |
|---|---|
| 1 | `parties_filtrees.parquet`, `comptes_par_tranche.csv` |
| 2 | `parties_etape2.parquet`, `abandons_ecartes.csv`, `abandons_resume.json` |
| 2 | `resultats/features.parquet`, `resume_statistiques.csv`, `distributions_*.png`, `matrice_correlation.png`, `nuages_de_points_*.png` |
| 2 | `resultats/selection/base_selection.parquet` (+ `.csv`), `resume_par_groupe.csv` |
| 3a | `pu/gotm.pgn`, `pu/gotm_index.csv` |
| 3b | `pu/temoin.parquet` |
| 3c | `pu/features_augmentees.parquet`, `pu/cache_stockfish_d12/` |
| 3d | `pu/pu_candidats.parquet` (+ `.csv`), `pu/pu_resume.json`, `pu/pu_scores.png`, `pu/pu_coefficients.csv` |
| 3e | `pu/echantillon_final.csv` |
| Comparaison | `comparaison/comparaison_200.csv` |

## Exécution

### Avec le notebook (recommandé)

1. Ouvrir le dossier du dépôt dans VS Code, ouvrir `main.ipynb`, choisir le noyau du `.venv` (en haut à droite).
2. **Test de l'installation** : dans la cellule de configuration, `MODE = "exemple"`, renseigner `STOCKFISH`, puis
   *Run All* (quelques minutes). Les résultats vont dans `exemples/travail/` (non versionné).
3. **Vos données** : `MODE = "complet"`, vérifier `DONNEES`, `DUMP` et `STOCKFISH`, puis exécuter les cellules
   dans l'ordre. Une étape déjà faite se saute avec `LANCER["…"] = False` (ses fichiers sont relus et affichés).

Chaque script tourne dans un processus séparé : la sortie s'affiche en direct dans la cellule, et le calcul
parallèle fonctionne aussi sous Windows.

### En ligne de commande

Depuis la racine du dépôt, dans l'ordre (le dossier des données vient de `LICHESS_DATA`, ou ajouter `--dossier …`) :

```bash
python src/filtrer_parties.py --dump lichess_db_standard_rated_2026-01.pgn.zst
python src/filtrer_abandons.py                    # --stockfish <exe ou dossier> --seuil 300
python src/analyse_features.py
python src/selection_pot.py                       # --n-min 2000 --p-seuil 1e-3
python src/scraping.py                            # internet requis
python src/temoin.py                              # --n 5000
python src/augmentation.py --stockfish CHEMIN     # --profondeur 12
python src/pu_learning.py                         # --seuil 0.5
python src/echantillon_final.py                   # --n 20
python src/comparaison.py --dump lichess_db_standard_rated_2026-01.pgn.zst
```

`python src/<script>.py --help` liste les options de chaque script.

### Durées indicatives (dump d'un mois, PC portable 4 à 8 cœurs)

| Étape | Durée | Remarque |
|---|---|---|
| filtrer_parties | 1 à 2 h | lit tout le dump, une seule fois par mois |
| filtrer_abandons | quelques minutes | + Stockfish pour les seules positions finales sans évaluation |
| analyse_features | 10 min à 1 h | selon le nombre de parties retenues |
| selection_pot | quelques minutes | |
| scraping | quelques minutes | une requête par seconde (règles de l'API Lichess) |
| temoin | quelques secondes | (`--source dump` : un passage complet sur le dump) |
| augmentation | 1 à 3 h | Stockfish ; reprend là où il s'est arrêté |
| pu_learning, echantillon_final | moins d'une minute | |
| comparaison | 5 à 30 min | décompression de tout le dump |

## Méthode, en bref

**Sélection (étape 2).** Pour chaque code ECO d'au moins 2 000 parties, la distance de Mahalanobis robuste (covariance
élaguée, régularisée) ramène les features à une seule mesure d'atypicité ; une loi de Pareto généralisée ajustée sur la
queue (méthode POT) donne une p-valeur de rareté ; les parties sous `--p-seuil` sont retenues et réunies en une base.

**PU learning (étape 3).** Les parties du mois sont les seuls exemples positifs connus ; le témoin est un échantillon de
la population, non étiqueté. Méthode d'Elkan et Noto (2008) : un classifieur g(x) apprend à séparer P de U ;
c = P(s=1 | y=1) est estimé par la moyenne de g sur les positifs non vus (validation croisée) ; une candidate est
positive si g(x)/c ≥ 0,5. Le classifieur (régression logistique régularisée) n'utilise pas l'Elo, la longueur ni la
fréquence de l'ouverture, pour apprendre l'intérêt de la partie et non le niveau des joueurs.

**Échantillon final.** Au plus 20 parties : la moitié parmi les plus grandes raretés, l'autre moitié parmi les
positives plus communes (réparties en tranches de rareté), au plus 3 par code ECO.

**Parties du mois de janvier et février 2026.** Elles sont exclues des positifs ; celle de janvier peut servir de
test : se trouve-t-elle dans le dump de janvier, puis parmi les candidates, puis dans les 20 parties finales ?

## Reproductibilité

* Tirages aléatoires à graine fixe (`--graine`, 0 par défaut) : témoin, comparaison, validation croisée.
* Stockfish à profondeur fixe (et non à temps fixe) : mêmes évaluations d'une machine à l'autre pour une même
  version de Stockfish ; noter la version utilisée. Le cache `pu/cache_stockfish_d<profondeur>/` garde les évaluations.
* Les parties du mois évoluent chaque mois : conserver `pu/gotm.pgn` et `pu/gotm_index.csv` utilisés pour une analyse.
* Paramètres de chaque exécution : dans la cellule de configuration du notebook (et `pu/pu_resume.json`).
* Tests hors ligne : `python -m pytest tests`.

## Limites

* Toutes les parties retenues à l'étape 1 sont des parties analysées à la demande d'un joueur : population biaisée
  vers des parties que leurs joueurs trouvaient intéressantes.
* Peu de positifs (une partie par mois depuis 2023) : le PU learning reste indicatif ; regarder l'AUC hors
  échantillon et la part du témoin étiquetée positive dans `pu_resume.json`.
* Le scraping dépend de la mise en page du blog Lichess ; si elle change, fournir la liste des billets avec
  `python src/scraping.py --urls billets.txt`.
* Les fichiers d'`exemples/` sont synthétiques (coups joués au hasard) : ils vérifient le fonctionnement, leurs
  résultats n'ont aucun sens échiquéen.

## Licence et données

Ajouter ici la licence du code (par exemple MIT). Les parties de la base Lichess sont publiées sous licence CC0
(<https://database.lichess.org>).

## Biais corrigés : longueur, conclusion, précision, mat

Quatre corrections limitent la préférence pour les parties longues où le vainqueur « fait tourner » l'adversaire :

| Où | Quoi |
|---|---|
| `features_core.py` | **phase utile** : les compteurs s'arrêtent 10 coups après le moment décisif (vainqueur à ≥ 90 % de chances de gain) ; nouveaux indicateurs de **conclusion** (`duree_conversion`, `retard_mat`, `n_coups_mat_sans_progres`, `ecart_materiel_final`, `n_promotions_superflues`), de **mat** (`mat_final`, `mat_pur`, `longueur_mat_force`, `sacrifice_dans_mat`) et de **précision** (`accuracy_disputee_*`, `precision_partie`) |
| `selection_pot.py` | features **corrigées de la longueur** (`correction.py`) et distance **orientée** (`features_core.SENS`) : seuls les écarts favorables comptent ; `--sans-orientation` et `--sans-correction-longueur` rendent le comportement d'origine |
| `pu_learning.py` | mêmes features corrigées de la longueur (tendance estimée sur le témoin) |
| `echantillon_final.py` | **garde-fous** et **score** calés sur les parties du mois (précision, conclusion, bonus de mat) et **quotas** de longueur (tiers de la longueur des parties du mois) ; `--sans-quotas` |

Les features ayant changé, il faut relancer `analyse_features.py` puis les étapes suivantes. Les évaluations Stockfish
de l'étape 3c restent en cache : seule la partie « features » d'`augmentation.py` est recalculée.

## Abandons non justifiés

`filtrer_abandons.py` (début de l'étape 2) lit `parties_filtrees.parquet` et ne conserve une partie gagnée par abandon
(décisive, sans mat au dernier coup) **que si** l'évaluation de la position finale vaut **≥ +3 quand les blancs
gagnent** et **≤ −3 quand les noirs gagnent** (`--seuil 300` centipions ; un mat annoncé pour le vainqueur compte
comme suffisant). L'évaluation est celle de Lichess ; quand elle manque, la position finale est évaluée avec
Stockfish (`--stockfish`, `--profondeur`) ; sans évaluation possible, la partie est écartée. Sorties :
`parties_etape2.parquet` (entrée d'`analyse_features.py`), `abandons_ecartes.csv` (avec la raison),
`abandons_resume.json`.

Garde-fous : `analyse_features.py` refuse de démarrer sans `parties_etape2.parquet` ; `selection_pot.py` refuse des
features calculées avant le dernier filtre ; `echantillon_final.py` revérifie la règle sur l'évaluation Stockfish
de l'étape 3c et exclut toute candidate qui ne la respecte pas.

## Échantillon final : priorité aux parties courtes et moyennes

Classes de longueur = tiers de la longueur des parties du mois. Par défaut, `--parts 0.5,0.5,0` : 10 courtes et
10 moyennes ; les longues ne servent qu'à compléter (après les courtes et moyennes qui passent les garde-fous).
