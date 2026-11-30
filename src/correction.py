"""
Correction de l'effet de la longueur, partagée par selection_pot.py (étape 2) et pu_learning.py (étape 3d).

Une partie longue accumule mécaniquement plus d'événements (captures, échecs, coups « meilleurs »…) : sans
correction, elle paraît atypique par son seul volume. Plutôt que de diviser chaque compteur par le nombre de coups
(ce qui ne convient pas aux maxima ni aux indicateurs 0/1, et rend les parties courtes très instables), on retire
de chaque indicateur, après transformation logarithmique, sa TENDANCE MOYENNE en fonction de la longueur :

    x_corrigé = x - ( b1 · (L - L̄) + b2 · (L - L̄)² ),      L = log(n_plies_utile)

b1 et b2 sont estimés par moindres carrés sur une population de référence (les parties du même code ECO à
l'étape 2, le groupe témoin à l'étape 3). La valeur corrigée se lit comme « la valeur qu'aurait cet indicateur
pour une partie de longueur moyenne » : une partie n'est plus atypique que si elle l'est À LONGUEUR ÉGALE.
"""
import numpy as np

N_MIN_LIGNES = 30           # en dessous, pas de correction pour cette colonne (tendance mal estimée)


def log_signe(X):
    """log1p signé : atténue les queues lourdes des compteurs, conserve le signe (min_bal_gagnant < 0…)."""
    return np.sign(X) * np.log1p(np.abs(X))


def log_longueur(n):
    """Covariable de longueur : log du nombre de demi-coups (NaN conservés)."""
    return np.log(np.maximum(np.asarray(n, dtype=np.float64), 1.0))


def ajuster_longueur(T, L):
    """Tendance de chaque colonne de T (n x q, déjà transformée, NaN possibles) en fonction de L (n).
    Renvoie dict(Lm=moyenne de L, B=coefficients 2 x q des termes (L - Lm) et (L - Lm)²)."""
    T = np.asarray(T, dtype=np.float64)
    L = np.asarray(L, dtype=np.float64)
    okL = np.isfinite(L)
    Lm = float(L[okL].mean()) if okL.any() else 0.0
    z = np.where(okL, L - Lm, 0.0)
    Z = np.column_stack([np.ones_like(z), z, z * z])
    q = T.shape[1]
    B = np.zeros((2, q))
    if okL.sum() < N_MIN_LIGNES or np.ptp(z[okL]) <= 0:
        return dict(Lm=Lm, B=B)
    fin = np.isfinite(T) & okL[:, None]
    pleines = fin.all(axis=0)
    if pleines.any():                                                   # colonnes complètes : un seul calcul
        B[:, pleines] = np.linalg.lstsq(Z, T[:, pleines], rcond=None)[0][1:]
    for j in np.flatnonzero(~pleines):                                  # colonnes avec valeurs manquantes
        r = fin[:, j]
        if r.sum() >= N_MIN_LIGNES and np.ptp(z[r]) > 0:
            B[:, j] = np.linalg.lstsq(Z[r], T[r, j], rcond=None)[0][1:]
    return dict(Lm=Lm, B=B)


def appliquer_longueur(T, L, modele, colonnes=None):
    """Retire de T la tendance estimée par ajuster_longueur (colonnes : sous-ensemble des colonnes du modèle)."""
    B = modele["B"] if colonnes is None else modele["B"][:, colonnes]
    z = np.nan_to_num(np.asarray(L, dtype=np.float64) - modele["Lm"])  # longueur inconnue : pas de correction
    return T - np.outer(z, B[0]) - np.outer(z * z, B[1])
