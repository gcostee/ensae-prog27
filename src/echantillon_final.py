"""
Étape 3e : échantillon final de 20 parties parmi les candidates étiquetées positives par le PU learning.

Trois corrections des biais observés (parties longues favorisées, victoires qui s'éternisent, précision négligée),
toutes CALÉES SUR LES PARTIES DU MOIS (pu/features_augmentees.parquet, groupe « positif ») : le critère est de ne
retenir que des parties qui ressemblent, sur ce point, à celles que des humains ont jugées belles.

1. Garde-fous. Une candidate est écartée si elle est moins précise que 95 % des parties du mois
   (precision_partie < 5e centile), ou si sa conclusion est plus longue que pour 95 % d'entre elles
   (duree_conversion, retard_mat ou ecart_materiel_final > 95e centile ; avec une tolérance minimale).
2. Score final = p_pu × F_précision × F_conclusion × B_mat :
     F_précision  = 0,5 + rang de precision_partie parmi les parties du mois (0 à 1) : ×1 pour une précision égale à
                    la médiane des parties du mois, de ×0,5 à ×1,5 ;
     F_conclusion = exp(-max(0, duree_conversion - D) / D) × exp(-retard_mat / R), D = durée de conversion médiane
                    des parties du mois (au moins 10 demi-coups), R = 5 coups : pénalise l'avantage décisif qui traîne ;
     B_mat        = 1 + 0,25 si mat sur l'échiquier + 0,25 × (part des trois qualités : combinaison forcée d'au moins
                    2 coups, sacrifice dans la combinaison, mat pur) : de ×1 (pas de mat) à ×1,5.
3. Priorité aux parties courtes et moyennes. Trois classes (courte / moyenne / longue) bornées par les tiers de la
   longueur des parties du mois. L'échantillon est réparti selon PARTS (par défaut : moitié courtes, moitié moyennes,
   aucune longue) ; les longues ne servent qu'à compléter quand les courtes et moyennes ne suffisent pas. Dans
   chaque classe, moitié parmi les plus atypiques (rareté de selection_pot au-dessus de la médiane), moitié parmi
   les plus communes, chaque fois au meilleur score ; au plus --max-par-eco parties par code ECO.
4. Contrôle final des abandons. Une candidate gagnée par abandon n'est retenue que si la position finale, évaluée
   par Stockfish à l'étape 3c, donne au vainqueur au moins +3 (même règle que filtrer_abandons.py) : exclusion
   absolue, même pour compléter l'échantillon.

20 positives ou moins : toutes sont renvoyées (sauf les abandons non justifiés), courtes et moyennes d'abord.
Places vides : complétées par les meilleurs scores, d'abord parmi les courtes et moyennes qui passent les
garde-fous, puis les longues, puis les positives hors garde-fous (courtes et moyennes d'abord).

Sortie : <dossier>/pu/echantillon_final.csv (et .parquet), avec le score, ses facteurs et la classe de longueur.

Exemple :
    python src/echantillon_final.py
    python src/echantillon_final.py --n 20 --max-par-eco 2 --parts 0.4,0.4,0.2
    python src/echantillon_final.py --sans-quotas
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

try:                                                 # permet d'importer outils.py, placé à côté de ce fichier
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass
from filtrer_abandons import SEUIL as SEUIL_ABANDON  # noqa: E402
from filtrer_abandons import abandon_conserve, derniere_eval, est_abandon  # noqa: E402
from outils import DOSSIER, chemin  # noqa: E402

N_FINAL = 20
MAX_PAR_ECO = 3
Q_BAS, Q_HAUT = 0.05, 0.95       # centiles des garde-fous
R_RETARD = 5.0                   # échelle de la pénalité de retard au mat (coups)
D_MIN = 10.0                     # durée de conversion de référence minimale (demi-coups)
TOLERANCE = dict(duree_conversion=20.0, retard_mat=2.0, ecart_materiel_final=10.0)   # seuils hauts minimaux
DEFAUTS = dict(duree_conversion=40.0, retard_mat=5.0, ecart_materiel_final=15.0)     # sans parties du mois
CLASSES = ("courte", "moyenne", "longue")      # aussi l'ordre de priorité
PARTS = (0.5, 0.5, 0.0)                         # part de l'échantillon réservée à chaque classe


# ----------------------------------------------------------------------------
# Calibrage sur les parties du mois
# ----------------------------------------------------------------------------
def _col(df, nom):
    return pd.to_numeric(df[nom], errors="coerce") if nom in df else pd.Series(np.nan, index=df.index)


def calibrer(ref, cand):
    """Seuils et références tirés des parties du mois (ref, DataFrame ou None). cand sert de repli pour les bornes
    de longueur. Renvoie un dict."""
    ok = ref is not None and len(ref) >= 5
    cal = dict(n_reference=0 if ref is None else len(ref), reference=ok)
    if ok:
        prec = _col(ref, "precision_partie").dropna().to_numpy()
        cal["precision_ref"] = np.sort(prec)
        cal["precision_min"] = float(np.quantile(prec, Q_BAS)) if prec.size else None
        for c in TOLERANCE:
            x = _col(ref, c).dropna()
            cal[f"{c}_max"] = max(float(x.quantile(Q_HAUT)), TOLERANCE[c]) if len(x) else DEFAUTS[c]
        d = _col(ref, "duree_conversion").dropna()
        cal["D"] = max(float(d.median()), D_MIN) if len(d) else 2 * D_MIN
        longueur = _col(ref, "n_plies").dropna()
    else:
        cal.update(precision_ref=np.array([]), precision_min=None, D=2 * D_MIN,
                   **{f"{c}_max": v for c, v in DEFAUTS.items()})
        longueur = _col(cand, "n_plies").dropna()
    cal["bornes_longueur"] = ([float(longueur.quantile(1 / 3)), float(longueur.quantile(2 / 3))]
                              if len(longueur) else [np.inf, np.inf])
    return cal


def scorer(df, cal):
    """Ajoute à df : classe_longueur, garde_fous (raisons d'exclusion, '' si aucune), f_precision, f_conclusion,
    b_mat et score."""
    df = df.copy()
    n = _col(df, "n_plies")
    b1, b2 = cal["bornes_longueur"]
    df["classe_longueur"] = np.where(n <= b1, CLASSES[0], np.where(n <= b2, CLASSES[1], CLASSES[2]))

    prec = _col(df, "precision_partie")
    raisons = pd.Series("", index=df.index)
    if cal["precision_min"] is not None:
        raisons += np.where(prec < cal["precision_min"], "précision ; ", "")
    for c, lib in (("duree_conversion", "conversion trop longue ; "), ("retard_mat", "mat qui traîne ; "),
                   ("ecart_materiel_final", "écart matériel final ; ")):
        raisons += np.where(_col(df, c) > cal[f"{c}_max"], lib, "")
    df["garde_fous"] = raisons.str.rstrip(" ;")

    ref = cal["precision_ref"]
    if ref.size:                                    # rang moyen (gère les égalités) parmi les parties du mois
        x = prec.fillna(-np.inf).to_numpy()
        rang = (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right")) / (2 * ref.size)
    else:                                           # sans référence : rang parmi les candidates
        rang = prec.rank(pct=True).fillna(0.5).to_numpy()
    df["f_precision"] = 0.5 + np.where(prec.isna(), 0.5, rang)

    duree, retard = _col(df, "duree_conversion").fillna(0), _col(df, "retard_mat").fillna(0)
    D = cal["D"]
    df["f_conclusion"] = np.exp(-np.maximum(0.0, duree - D) / D) * np.exp(-retard / R_RETARD)

    mat = _col(df, "mat_final").fillna(0) > 0
    qualites = ((_col(df, "longueur_mat_force").fillna(0) >= 2).astype(float)
                + (_col(df, "sacrifice_dans_mat").fillna(0) >= 3).astype(float)
                + (_col(df, "mat_pur").fillna(0) > 0).astype(float)) / 3
    df["b_mat"] = 1.0 + np.where(mat, 0.25 + 0.25 * qualites, 0.0)

    p = _col(df, "p_pu").fillna(0) if "p_pu" in df else pd.Series(1.0, index=df.index)
    df["score"] = p * df["f_precision"] * df["f_conclusion"] * df["b_mat"]
    return df


# ----------------------------------------------------------------------------
# Choix des parties
# ----------------------------------------------------------------------------
def _quotas(n, parts):
    """Répartit n places selon les parts (arrondi ; le reste va aux premières classes, prioritaires)."""
    tot = sum(parts) or 1.0
    q = [int(n * p / tot) for p in parts]
    for r in range(n - sum(q)):
        q[[k for k, p in enumerate(parts) if p > 0][r % sum(1 for p in parts if p > 0)]] += 1
    return dict(zip(CLASSES, q))


def choisir(pos, n=N_FINAL, max_par_eco=MAX_PAR_ECO, quotas=True, parts=PARTS):
    """pos : candidates positives (colonnes score, rarete, ECO, classe_longueur, garde_fous ; à défaut, p_pu sert de
    score et il n'y a ni quotas ni garde-fous). Renvoie la sélection, avec une colonne « profil »."""
    pos = pos.copy()
    if "score" not in pos:
        pos["score"] = pos["p_pu"] if "p_pu" in pos else 1.0
    if "garde_fous" not in pos:
        pos["garde_fous"] = ""
    if "classe_longueur" not in pos:
        quotas = False
    rang_classe = {c: k for k, c in enumerate(CLASSES)}
    pos["_classe"] = pos["classe_longueur"].map(rang_classe).fillna(len(CLASSES)) if quotas else 0
    ordre = ["_hors", "_classe", "score"]
    if len(pos) <= n:
        out = pos.assign(profil="toutes les positives", _hors=pos["garde_fous"] != "")
        return out.sort_values(ordre, ascending=[True, True, False]).drop(columns=["_hors", "_classe"])

    par_eco, choix = {}, []
    pris = set()

    def admissible(i):
        return max_par_eco is None or par_eco.get(pos.at[i, "ECO"], 0) < max_par_eco

    def prendre(i, profil):
        choix.append((i, profil))
        pris.add(i)
        par_eco[pos.at[i, "ECO"]] = par_eco.get(pos.at[i, "ECO"], 0) + 1

    def remplir(sous, k, profil, relacher=False):
        """Prend jusqu'à k parties de `sous`, par score décroissant ; renvoie le nombre pris."""
        pris_ici = 0
        for i in sous.sort_values(["score", "rarete"], ascending=False).index:
            if pris_ici >= k or len(choix) >= n:
                break
            if i not in pris and (relacher or admissible(i)):
                prendre(i, profil)
                pris_ici += 1
        return pris_ici

    ok = pos[pos["garde_fous"] == ""]
    med = pos["rarete"].median()
    if quotas:
        for c, q in _quotas(n, parts).items():
            if not q:
                continue
            sub = ok[ok["classe_longueur"] == c]
            k = remplir(sub[sub["rarete"] > med], math.ceil(q / 2), f"{c} · distance élevée")
            k += remplir(sub[sub["rarete"] <= med], q - k, f"{c} · plus commune")
            remplir(sub, q - k, f"{c} · complément")
        prioritaires = pos["classe_longueur"].isin(CLASSES[:2])
        complements = [(ok[prioritaires.loc[ok.index]], "complément (courte ou moyenne)"),
                       (ok[~prioritaires.loc[ok.index]], "complément (longue)"),
                       (pos[prioritaires], "complément (courte ou moyenne, hors garde-fous)"),
                       (pos[~prioritaires], "complément (longue, hors garde-fous)")]
    else:
        q_ext = math.ceil(n / 2)
        k = remplir(ok[ok["rarete"] > med], q_ext, "distance élevée")
        remplir(ok[ok["rarete"] <= med], n - k, "plus commune")
        complements = [(ok, "complément (meilleur score)"), (pos, "complément (hors garde-fous)")]
    # places vides : dans l'ordre de priorité ; la limite par ECO n'est relâchée qu'en dernier recours
    for relacher in (False, True):
        for sous, profil in complements:
            remplir(sous, n - len(choix), profil, relacher)
    sel = pos.loc[[i for i, _ in choix]].copy()
    sel["profil"] = [p for _, p in choix]
    sel["_hors"] = sel["garde_fous"] != ""                          # les parties hors garde-fous en dernier
    return sel.sort_values(ordre, ascending=[True, True, False]).drop(columns=["_hors", "_classe"])


def abandons_non_justifies(aug, seuil=SEUIL_ABANDON):
    """Sites des candidates gagnées par abandon dont la position finale, évaluée par Stockfish à l'étape 3c
    (colonne Evals_sf), ne donne pas au vainqueur au moins +seuil centipions (ou sans évaluation)."""
    c = aug[aug["source"] == "candidat"]
    if not {"Site", "Result", "Moves_clean", "Evals_sf"} <= set(c.columns):
        return set()
    return {site for site, r, m, e in zip(c["Site"], c["Result"], c["Moves_clean"], c["Evals_sf"])
            if isinstance(m, str) and est_abandon(r, m)
            and not abandon_conserve(derniere_eval(e if isinstance(e, bytes) else None, m), r, seuil)}


def main(argv=None):
    a = argparse.ArgumentParser(description="Choisit les 20 parties finales parmi les positives du PU learning.")
    a.add_argument("--dossier", default=DOSSIER, help="dossier des données (défaut : %(default)s)")
    a.add_argument("--entree", default="pu/pu_candidats.parquet")
    a.add_argument("--reference", default="pu/features_augmentees.parquet",
                   help="features des parties du mois (calibrage des seuils)")
    a.add_argument("--sortie", default="pu/echantillon_final.csv")
    a.add_argument("--n", type=int, default=N_FINAL, help="taille de l'échantillon (défaut : %(default)s)")
    a.add_argument("--max-par-eco", type=int, default=MAX_PAR_ECO, help="0 = pas de limite (défaut : %(default)s)")
    a.add_argument("--sans-quotas", action="store_true", help="pas de quotas de longueur")
    a.add_argument("--parts", default=",".join(f"{x:g}" for x in PARTS),
                   help="parts de l'échantillon pour les classes courte,moyenne,longue (défaut : %(default)s)")
    a.add_argument("--seuil-abandon", type=int, default=SEUIL_ABANDON,
                   help="avance minimale du vainqueur (centipions) dans la position finale d'un abandon (défaut : 300)")
    o = a.parse_args(argv)

    entree = chemin(o.dossier, o.entree)
    if not os.path.exists(entree):
        sys.exit(f"Fichier introuvable : {entree}\nLancez d'abord src/pu_learning.py.")
    cand = pd.read_parquet(entree)
    p_ref = chemin(o.dossier, o.reference)
    ref, refus = None, set()
    if os.path.exists(p_ref):
        aug = pd.read_parquet(p_ref)
        ref = aug[(aug["source"] == "positif") & aug["acpl_gagnant"].notna()]
        refus = abandons_non_justifies(aug, o.seuil_abandon)
    cal = calibrer(ref, cand)
    pos = scorer(cand[cand["positif"]], cal).reset_index(drop=True)

    print(f"{len(pos)} candidates étiquetées positives sur {len(cand):,}")
    douteux = pos["Site"].isin(refus)
    print(f"Contrôle des abandons (Stockfish, étape 3c) : {int(douteux.sum())} positive(s) gagnée(s) par abandon "
          f"sans avance d'au moins {o.seuil_abandon / 100:+g} pour le vainqueur : exclue(s)")
    if douteux.any():
        print("   " + ", ".join(pos.loc[douteux, "Site"].astype(str)))
    pos = pos[~douteux].reset_index(drop=True)
    if cal["reference"]:
        print(f"Calibrage sur {cal['n_reference']} parties du mois :")
        if cal["precision_min"] is not None:
            print(f"  précision de la partie >= {cal['precision_min']:.1f}")
        print(f"  durée de conversion <= {cal['duree_conversion_max']:.0f} demi-coups (référence D = {cal['D']:.0f})"
              f" | retard au mat <= {cal['retard_mat_max']:.0f} coups"
              f" | écart matériel final <= {cal['ecart_materiel_final_max']:.0f}")
        b1, b2 = cal["bornes_longueur"]
        print(f"  classes de longueur : courte <= {b1:.0f} demi-coups < moyenne <= {b2:.0f} < longue ; "
              f"parts courte/moyenne/longue : {o.parts} (les longues ne font que compléter)")
    else:
        print("  Parties du mois introuvables ou trop peu nombreuses : seuils par défaut, classes de longueur "
              "tirées des candidates.")
    exclues = pos["garde_fous"] != ""
    if exclues.any():
        print(f"  {int(exclues.sum())} positives ne passent pas les garde-fous :")
        print("   " + pos.loc[exclues, "garde_fous"].str.split(" ; ").explode().value_counts().to_string()
              .replace("\n", "\n   "))

    parts = tuple(float(x) for x in o.parts.split(","))
    if len(parts) != 3:
        sys.exit("--parts attend trois nombres : courte,moyenne,longue (ex. 0.5,0.5,0)")
    sel = choisir(pos, o.n, o.max_par_eco or None, quotas=not o.sans_quotas, parts=parts).reset_index(drop=True)
    sel.insert(0, "rang", range(1, len(sel) + 1))
    sortie = chemin(o.dossier, o.sortie)
    os.makedirs(os.path.dirname(sortie), exist_ok=True)
    sel.to_csv(sortie, index=False)
    sel.to_parquet(sortie.replace(".csv", ".parquet"))
    pd.set_option("display.width", 240, "display.max_colwidth", 60)
    cols = [c for c in ["rang", "profil", "Site", "ECO", "n_plies", "score", "p_pu", "precision_partie",
                        "duree_conversion", "mat_final", "rarete"] if c in sel]
    print(sel[cols].round(3).to_string(index=False))
    if "classe_longueur" in sel:
        print("\nRépartition par classe de longueur : "
              + ", ".join(f"{c} {int((sel['classe_longueur'] == c).sum())}" for c in CLASSES))
    print(f"\n{len(sel)} parties écrites dans {sortie}")


if __name__ == "__main__":
    main()
