"""
Étape 2, avant le calcul des features : ne garde que les abandons JUSTIFIÉS PAR LA POSITION.

Une victoire par abandon n'a de sens que si le perdant abandonne une position réellement perdue. Quand il
abandonne une position équilibrée, ou même favorable (déconnexion, lassitude, erreur de manipulation…), la
victoire ne reflète pas le jeu et la partie est écartée.

Règle (les parties terminées par un mat ne sont pas concernées) : une partie gagnée par ABANDON est conservée
SI ET SEULEMENT SI l'évaluation de la position finale (point de vue des blancs) vaut
    >= +3 (300 centipions) quand les blancs gagnent (1-0),
    <= -3 (-300 centipions) quand les noirs gagnent (0-1),
c'est-à-dire au moins 3 pions d'avance pour le vainqueur ; un mat annoncé pour le vainqueur compte comme une
avance suffisante, un mat annoncé pour le perdant comme une avance insuffisante.

  1. abandon = partie décisive (étape 1 : terminaison « Normal ») dont le dernier coup n'est pas un mat ('#') ;
  2. évaluation de la position finale = la dernière évaluation Lichess (Stockfish côté serveur, colonne Evals).
     Si elle manque, ou si les évaluations ne sont pas alignées sur les coups, la position finale est évaluée avec
     Stockfish (profondeur --profondeur, en parallèle) ;
  3. sans évaluation possible (coups illisibles, ou --sans-stockfish), la partie est écartée : la condition n'est
     pas vérifiée.

Sorties (dans le dossier des données) :
  parties_etape2.parquet       mêmes colonnes que parties_filtrees.parquet, parties écartées en moins ;
                               c'est l'entrée d'analyse_features.py
  abandons_ecartes.csv         parties écartées : Site, résultat, évaluation finale vue par le vainqueur, raison
  abandons_resume.json         effectifs (abandons, évaluations Lichess / Stockfish, conservés, écartés)

Exemples :
    python src/filtrer_abandons.py
    python src/filtrer_abandons.py --stockfish "C:/stockfish" --profondeur 12 --seuil 300
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import chess.engine
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:                                                 # permet d'importer les modules placés à côté de ce fichier
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
from augmentation import coups_san, trouver_stockfish, verifier_stockfish  # noqa: E402
from features_core import SENT, nb_demi_coups  # noqa: E402
from outils import DOSSIER, chemin  # noqa: E402

ENTREE = "parties_filtrees.parquet"
SORTIE = "parties_etape2.parquet"
SEUIL = 300                  # centipions : abandon conservé ssi le vainqueur a au moins +3 dans la position finale
PROFONDEUR = 12              # profondeur Stockfish pour les positions finales sans évaluation Lichess
BLOC = 200_000               # parties lues à la fois
TAILLE_TACHE = 200           # positions par tâche envoyée à un moteur
HASH_MO = 64

_PARAMS = None
_MOTEUR = None


# ----------------------------------------------------------------------------
# Évaluation de la position finale
# ----------------------------------------------------------------------------
def est_abandon(result, coups):
    """Partie décisive sans mat au dernier coup (étape 1 : terminaison « Normal » -> mat ou abandon)."""
    return result in ("1-0", "0-1") and "#" not in coups


def derniere_eval(evals, coups):
    """Dernière évaluation Lichess (centipions ou code de mat ±(10000+k), point de vue des blancs), ou None si elle
    manque ou si les évaluations ne sont pas alignées sur les coups."""
    if not evals or len(evals) < 2:
        return None
    v = int.from_bytes(evals[-2:], "little", signed=True)
    if v == SENT or len(evals) // 2 != nb_demi_coups(coups):
        return None
    return v


def du_point_de_vue_du_gagnant(v, result):
    """Évaluation (format Evals, point de vue des blancs) vue par le vainqueur : > 0 = position en sa faveur."""
    return v if result == "1-0" else -v


def abandon_conserve(v, result, seuil=SEUIL):
    """Règle de conservation d'une partie gagnée par abandon : évaluation finale v (point de vue des blancs, format
    Evals ; None = indisponible) >= +seuil si les blancs gagnent, <= -seuil si les noirs gagnent. Les codes de mat
    ±(10000+k) respectent naturellement la règle (mat pour le vainqueur : conservée ; pour le perdant : écartée)."""
    return v is not None and du_point_de_vue_du_gagnant(v, result) >= seuil


def lisible(v):
    """Centipions, ou « #k » pour un mat (k > 0 : mat en faveur du camp considéré)."""
    if abs(v) >= 10000:
        return f"#{abs(v) - 10000}" if v > 0 else f"#-{abs(v) - 10000}"
    return str(v)


def _init(chemin_sf, profondeur):
    global _PARAMS
    _PARAMS = (chemin_sf, profondeur)


def _ouvrir():
    global _MOTEUR
    _MOTEUR = chess.engine.SimpleEngine.popen_uci(_PARAMS[0], timeout=180)       # machine chargée : délai large
    _MOTEUR.configure({"Threads": 1, "Hash": HASH_MO})


def _fermer():
    global _MOTEUR
    try:
        if _MOTEUR is not None:
            _MOTEUR.quit()
    except Exception:
        try:
            _MOTEUR.close()
        except Exception:
            pass
    _MOTEUR = None


def evaluer_finale(coups):
    """Évaluation Stockfish de la position finale (format Evals, point de vue des blancs)."""
    board = chess.Board()
    for san in coups_san(coups):
        board.push_san(san)
    if board.is_checkmate():
        return -10001 if board.turn == chess.WHITE else 10001
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    sc = _MOTEUR.analyse(board, chess.engine.Limit(depth=_PARAMS[1]))["score"].white()
    if sc.is_mate():
        k = sc.mate()
        return 0 if k == 0 else (10000 + k if k > 0 else -10000 + k)
    return max(-9999, min(9999, sc.score()))


def traiter_tache(tache):
    """tache : liste de (indice, coups). Renvoie une liste de (indice, évaluation ou None). Le moteur est ouvert et
    fermé à chaque tâche (évite qu'un moteur resté ouvert bloque la fin du processus, notamment sous Windows)."""
    sortie = []
    _ouvrir()
    try:
        for i, coups in tache:
            try:
                sortie.append((i, evaluer_finale(coups)))
            except (chess.engine.EngineTerminatedError, chess.engine.EngineError):
                _fermer()
                _ouvrir()
                sortie.append((i, None))
            except Exception:                                      # coup illisible
                sortie.append((i, None))
    finally:
        _fermer()
    return sortie


def evaluer_avec_stockfish(a_calculer, chemin_sf, profondeur, workers):
    """a_calculer : liste de (indice, coups). Renvoie {indice: évaluation ou None}."""
    taches = [a_calculer[i:i + TAILLE_TACHE] for i in range(0, len(a_calculer), TAILLE_TACHE)]
    res, faites, t0 = {}, 0, time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(chemin_sf, profondeur)) as ex:
        for f in as_completed([ex.submit(traiter_tache, t) for t in taches]):
            for i, v in f.result():
                res[i] = v
            faites += TAILLE_TACHE
            if faites % (10 * TAILLE_TACHE) == 0 or len(res) == len(a_calculer):
                dt = time.perf_counter() - t0
                print(f"    {len(res):,}/{len(a_calculer):,} positions | écoulé {dt:,.0f} s | "
                      f"reste ~{dt / len(res) * (len(a_calculer) - len(res)):,.0f} s")
    return res


# ----------------------------------------------------------------------------
# Programme principal
# ----------------------------------------------------------------------------
def main(argv=None):
    a = argparse.ArgumentParser(description="Ne garde les victoires par abandon que si le vainqueur a au moins +3 "
                                            "dans la position finale.")
    a.add_argument("--dossier", default=DOSSIER, help="dossier des données (défaut : %(default)s)")
    a.add_argument("--entree", default=ENTREE, help="parquet de l'étape 1 (défaut : %(default)s)")
    a.add_argument("--sortie", default=SORTIE, help="parquet produit (défaut : %(default)s)")
    a.add_argument("--seuil", type=int, default=SEUIL,
                   help="avance minimale du vainqueur dans la position finale, en centipions (défaut : 300 = +3)")
    a.add_argument("--stockfish", default=None, help="exécutable ou dossier de Stockfish (évaluations manquantes)")
    a.add_argument("--profondeur", type=int, default=PROFONDEUR, help="profondeur Stockfish (défaut : %(default)s)")
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="moteurs en parallèle (défaut : nombre de cœurs - 1)")
    a.add_argument("--sans-stockfish", action="store_true",
                   help="ne pas lancer Stockfish : un abandon sans évaluation finale est écarté")
    o = a.parse_args(argv)
    t0 = time.perf_counter()

    entree, sortie = chemin(o.dossier, o.entree), chemin(o.dossier, o.sortie)
    if not os.path.exists(entree):
        sys.exit(f"Fichier introuvable : {entree}\nLancez d'abord src/filtrer_parties.py.")
    pf = pq.ParquetFile(entree)
    N = pf.metadata.num_rows
    print(f"{N:,} parties dans {os.path.basename(entree)}")
    print(f"Règle : un abandon est conservé si et seulement si l'évaluation finale vaut >= {o.seuil / 100:+g} "
          f"(1-0) ou <= {-o.seuil / 100:+g} (0-1)")

    # --- passe 1 : abandons et évaluation finale Lichess
    abandon = np.zeros(N, dtype=bool)
    v_finale = np.full(N, np.nan)                       # évaluation finale (point de vue des blancs)
    source = np.full(N, "", dtype=object)
    resultats = np.empty(N, dtype=object)
    a_calculer, debut = [], 0
    for batch in pf.iter_batches(batch_size=BLOC, columns=["Result", "Moves_clean", "Evals"]):
        res = batch.column("Result").to_pylist()
        coups = batch.column("Moves_clean").to_pylist()
        evals = batch.column("Evals").to_pylist()
        for j, (r, c, e) in enumerate(zip(res, coups, evals)):
            i = debut + j
            resultats[i] = r
            if not c or not est_abandon(r, c):
                continue
            abandon[i] = True
            v = derniere_eval(e, c)
            if v is None:
                a_calculer.append((i, c))
            else:
                v_finale[i], source[i] = v, "lichess"
        debut += batch.num_rows
    n_ab = int(abandon.sum())
    print(f"  {n_ab:,} parties gagnées par abandon ({n_ab / max(N, 1):.1%}) ; évaluation finale Lichess "
          f"disponible : {n_ab - len(a_calculer):,} ; à calculer avec Stockfish : {len(a_calculer):,}")

    # --- évaluations manquantes : Stockfish
    n_sf = 0
    if a_calculer:
        if o.sans_stockfish:
            print("  --sans-stockfish : ces parties, sans évaluation finale, seront écartées.")
        else:
            chemin_sf = trouver_stockfish(o.stockfish)
            print(f"  Moteur : {verifier_stockfish(chemin_sf)} | profondeur {o.profondeur} | {o.workers} moteur(s)")
            for i, v in evaluer_avec_stockfish(a_calculer, chemin_sf, o.profondeur, o.workers).items():
                if v is not None:
                    v_finale[i], source[i] = v, "stockfish"
                    n_sf += 1

    # --- décision : abandon conservé ssi le vainqueur a au moins +seuil
    sans_eval = abandon & np.isnan(v_finale)
    v_gagnant = np.where(resultats == "1-0", 1.0, -1.0) * v_finale        # NaN conservés
    insuffisant = abandon & ~np.isnan(v_finale) & ~(v_gagnant >= o.seuil)
    ecarter = sans_eval | insuffisant
    n_ec = int(ecarter.sum())

    # --- passe 2 : écriture des parties conservées (mêmes colonnes) et des parties écartées
    tmp = sortie + ".tmp"
    ecartes, debut = [], 0
    with pq.ParquetWriter(tmp, pf.schema_arrow) as w:
        for batch in pf.iter_batches(batch_size=BLOC):
            m = ecarter[debut:debut + batch.num_rows]
            table = pa.Table.from_batches([batch])
            w.write_table(table.filter(pa.array(~m)))
            if m.any():
                idx = np.flatnonzero(m)
                t = table.take(pa.array(idx))
                g = debut + idx
                ecartes.append(pd.DataFrame({
                    "Site": t.column("Site").to_pylist(), "Result": t.column("Result").to_pylist(),
                    "ECO": t.column("ECO").to_pylist(),
                    "eval_finale_gagnant": ["" if np.isnan(x) else lisible(int(x)) for x in v_gagnant[g]],
                    "eval_cp_gagnant": np.clip(v_gagnant[g], -10000, 10000),
                    "source_eval": source[g],
                    "raison": np.where(sans_eval[g], "évaluation indisponible",
                                       f"vainqueur sous {o.seuil / 100:+g}")}))
            debut += batch.num_rows
    os.replace(tmp, sortie)
    colonnes = ["Site", "Result", "ECO", "eval_finale_gagnant", "eval_cp_gagnant", "source_eval", "raison"]
    ec = pd.concat(ecartes, ignore_index=True) if ecartes else pd.DataFrame(columns=colonnes)
    ec.to_csv(chemin(o.dossier, "abandons_ecartes.csv"), index=False)

    ok = abandon & ~np.isnan(v_finale)
    resume = dict(
        parties=N, abandons=n_ab, eval_lichess=int(np.count_nonzero(source == "lichess")), eval_stockfish=n_sf,
        seuil_cp_vainqueur=o.seuil, abandons_conserves=n_ab - n_ec,
        ecartees_avance_insuffisante=int(insuffisant.sum()), ecartees_sans_evaluation=int(sans_eval.sum()),
        ecartees=n_ec, part_ecartees_parmi_abandons=round(n_ec / n_ab, 4) if n_ab else 0.0, conservees=N - n_ec,
        eval_finale_vainqueur_mediane_abandons=(float(np.median(np.clip(v_gagnant[ok], -10000, 10000)))
                                                if ok.any() else None))
    with open(chemin(o.dossier, "abandons_resume.json"), "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)

    print(f"\nAbandons conservés (vainqueur >= {o.seuil / 100:+g}) : {n_ab - n_ec:,}")
    print(f"Parties écartées : {n_ec:,} ({resume['part_ecartees_parmi_abandons']:.1%} des abandons) dont "
          f"{resume['ecartees_avance_insuffisante']:,} avance insuffisante et "
          f"{resume['ecartees_sans_evaluation']:,} sans évaluation")
    print(f"{N - n_ec:,} parties conservées dans {sortie} ({time.perf_counter() - t0:,.0f} s)")
    if n_ec:
        print("\nExemples de parties écartées :")
        print(ec.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
