"""Baseline de Machine Learning classique : régression linéaire régularisée.

On compare quatre modèles linéaires sur la même chaîne de préprocessing :

* **OLS** (sans régularisation) — point de référence, sujet au surapprentissage
  en présence de features one-hot nombreuses et corrélées.
* **Ridge** (pénalité L2) — réduit la variance en rétrécissant les coefficients.
* **Lasso** (pénalité L1) — produit une solution *parcimonieuse* (sélection de
  variables, coefficients exactement nuls).
* **ElasticNet** (L1 + L2) — compromis entre les deux.

Les variantes ``*CV`` sélectionnent automatiquement la force de régularisation
``alpha`` (et ``l1_ratio`` pour ElasticNet) par validation croisée : c'est la
recherche d'hyperparamètres de la partie ML.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import (
    ElasticNetCV,
    LassoCV,
    LinearRegression,
    RidgeCV,
)
from sklearn.pipeline import Pipeline

from . import config
from .features import make_preprocessor

# Grille de régularisation partagée (échelle logarithmique).
ALPHAS = np.logspace(-3, 3, 60)
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]


def build_models(preprocessor: ColumnTransformer | None = None) -> dict[str, Pipeline]:
    """Construit les quatre pipelines (préprocessing + estimateur linéaire).

    Chaque pipeline applique exactement le même préprocessing, garantissant
    une comparaison équitable. Les modèles régularisés intègrent une
    validation croisée 5-fold pour choisir ``alpha``.
    """
    if preprocessor is None:
        preprocessor = make_preprocessor()

    estimators = {
        "OLS": LinearRegression(),
        "Ridge": RidgeCV(alphas=ALPHAS),
        "Lasso": LassoCV(
            alphas=ALPHAS, cv=5, max_iter=20000, random_state=config.RANDOM_STATE
        ),
        "ElasticNet": ElasticNetCV(
            alphas=ALPHAS,
            l1_ratio=L1_RATIOS,
            cv=5,
            max_iter=20000,
            random_state=config.RANDOM_STATE,
        ),
    }
    return {
        name: Pipeline(
            steps=[("preprocess", clone_preprocessor(preprocessor)), ("model", est)]
        )
        for name, est in estimators.items()
    }


def clone_preprocessor(preprocessor: ColumnTransformer) -> ColumnTransformer:
    """Clone le préprocesseur pour que chaque pipeline soit indépendant."""
    from sklearn.base import clone

    return clone(preprocessor)


def fit_models(
    models: dict[str, Pipeline], X_train: pd.DataFrame, y_train: np.ndarray
) -> dict[str, Pipeline]:
    """Entraîne tous les modèles et les renvoie ajustés (in place)."""
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def selected_hyperparameters(models: dict[str, Pipeline]) -> pd.DataFrame:
    """Récapitule les hyperparamètres choisis par CV (alpha, l1_ratio).

    Permet de montrer concrètement quel niveau de régularisation a été retenu
    pour chaque modèle.
    """
    rows = []
    for name, pipe in models.items():
        est = pipe.named_steps["model"]
        rows.append(
            {
                "modèle": name,
                "alpha": round(float(getattr(est, "alpha_", np.nan)), 5)
                if hasattr(est, "alpha_")
                else None,
                "l1_ratio": getattr(est, "l1_ratio_", None),
            }
        )
    return pd.DataFrame(rows)


def coefficient_table(
    pipe: Pipeline, top: int = 15
) -> pd.DataFrame:
    """Renvoie les coefficients d'un modèle linéaire, triés par amplitude.

    Sert à interpréter le modèle (variables les plus influentes) et à
    illustrer la parcimonie induite par le Lasso (coefficients nuls).
    """
    pre = pipe.named_steps["preprocess"]
    est = pipe.named_steps["model"]
    names = pre.get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coef": est.coef_})
    coefs["abs"] = coefs["coef"].abs()
    n_zero = int((coefs["coef"] == 0).sum())
    out = coefs.sort_values("abs", ascending=False).head(top).drop(columns="abs")
    out.attrs["n_coef_nuls"] = n_zero
    out.attrs["n_coef_total"] = len(coefs)
    return out.reset_index(drop=True)
