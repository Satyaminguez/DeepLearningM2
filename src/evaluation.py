"""Évaluation des modèles de régression et diagnostic biais/variance.

Les fonctions de calcul de métriques prennent des **tableaux** (et non des
modèles), ce qui les rend utilisables aussi bien pour la baseline ML que pour
les réseaux de neurones. La cible étant ``log1p(prix)``, on distingue :

* ``R2_log`` : qualité sur l'échelle d'apprentissage (ce que le modèle optimise) ;
* ``RMSE_usd`` / ``MAE_usd`` / ``MAPE`` : métriques métier en dollars, après
  retour à l'échelle d'origine (``expm1``).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve

from . import config


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    y_true_log: np.ndarray | None = None,
    y_pred_log: np.ndarray | None = None,
) -> dict[str, float]:
    """Calcule les métriques de régression sur l'échelle dollars (+ R2 log)."""
    y_true_raw = np.asarray(y_true_raw, dtype=float)
    y_pred_raw = np.clip(np.asarray(y_pred_raw, dtype=float), 0, None)
    metrics = {
        "R2_usd": r2_score(y_true_raw, y_pred_raw),
        "RMSE_usd": float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw))),
        "MAE_usd": float(mean_absolute_error(y_true_raw, y_pred_raw)),
        "MAPE_%": float(
            np.mean(np.abs((y_true_raw - y_pred_raw) / y_true_raw)) * 100
        ),
    }
    if y_true_log is not None and y_pred_log is not None:
        metrics["R2_log"] = r2_score(y_true_log, y_pred_log)
    return metrics


def sklearn_predict_raw(model, X, log_target: bool = True) -> np.ndarray:
    """Prédit le prix en dollars avec un pipeline scikit-learn.

    Si la cible est en log, on applique ``expm1`` pour revenir aux dollars.
    """
    pred = model.predict(X)
    return np.expm1(pred) if log_target else pred


def metrics_frame(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Transforme un dict {modèle: métriques} en tableau trié par R2 log."""
    df = pd.DataFrame(results).T
    sort_col = "R2_log" if "R2_log" in df.columns else "R2_usd"
    return df.sort_values(sort_col, ascending=False)


def evaluate_sklearn_models(
    models: dict,
    X: pd.DataFrame,
    y_raw: np.ndarray,
    y_log: np.ndarray,
    log_target: bool = True,
) -> pd.DataFrame:
    """Évalue plusieurs pipelines scikit-learn sur un même jeu."""
    results = {}
    for name, model in models.items():
        pred_log = model.predict(X)
        pred_raw = np.expm1(pred_log) if log_target else pred_log
        results[name] = compute_metrics(y_raw, pred_raw, y_log, pred_log)
    return metrics_frame(results)


# --------------------------------------------------------------------------- #
# Diagnostic biais / variance
# --------------------------------------------------------------------------- #
def train_vs_test_table(
    models: dict,
    X_train: pd.DataFrame,
    y_log_train: np.ndarray,
    X_test: pd.DataFrame,
    y_log_test: np.ndarray,
) -> pd.DataFrame:
    """Compare le R2 (log) en apprentissage et en test pour chaque modèle.

    Un écart important train ≫ test signale du **surapprentissage** (variance
    élevée) ; des scores tous deux faibles signalent du **sous-apprentissage**
    (biais élevé).
    """
    rows = []
    for name, model in models.items():
        r2_tr = r2_score(y_log_train, model.predict(X_train))
        r2_te = r2_score(y_log_test, model.predict(X_test))
        rows.append(
            {
                "modèle": name,
                "R2_train": round(r2_tr, 4),
                "R2_test": round(r2_te, 4),
                "écart (overfitting)": round(r2_tr - r2_te, 4),
            }
        )
    return pd.DataFrame(rows)


def plot_learning_curve(
    estimator,
    X: pd.DataFrame,
    y: np.ndarray,
    title: str = "Courbe d'apprentissage",
    cv: int = 5,
    scoring: str = "r2",
) -> plt.Figure:
    """Trace la courbe d'apprentissage (score train vs validation croisée).

    Outil central du diagnostic biais/variance : l'écart entre les deux
    courbes mesure la variance, leur niveau asymptotique mesure le biais.
    """
    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 8),
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    train_mean, train_std = train_scores.mean(1), train_scores.std(1)
    val_mean, val_std = val_scores.mean(1), val_scores.std(1)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(train_sizes, train_mean, "o-", color="#4C72B0", label="Apprentissage")
    ax.fill_between(
        train_sizes, train_mean - train_std, train_mean + train_std,
        alpha=0.15, color="#4C72B0",
    )
    ax.plot(train_sizes, val_mean, "o-", color="#C44E52", label="Validation croisée")
    ax.fill_between(
        train_sizes, val_mean - val_std, val_mean + val_std,
        alpha=0.15, color="#C44E52",
    )
    ax.set_title(title)
    ax.set_xlabel("Taille de l'échantillon d'apprentissage")
    ax.set_ylabel(f"Score ({scoring})")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Diagnostics graphiques des prédictions
# --------------------------------------------------------------------------- #
def plot_predicted_vs_actual(
    y_true_raw: np.ndarray, y_pred_raw: np.ndarray, title: str = "Prédit vs Réel"
) -> plt.Figure:
    """Nuage prédit vs réel (échelle log) avec la diagonale idéale."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true_raw, y_pred_raw, alpha=0.4, color="#4C72B0", edgecolor="none")
    lims = [
        min(np.min(y_true_raw), np.min(y_pred_raw)),
        max(np.max(y_true_raw), np.max(y_pred_raw)),
    ]
    ax.plot(lims, lims, "--", color="black", linewidth=1, label="Prédiction parfaite")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Prix réel (USD)")
    ax.set_ylabel("Prix prédit (USD)")
    ax.set_title(title)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_residuals(
    y_true_raw: np.ndarray, y_pred_raw: np.ndarray, title: str = "Résidus"
) -> plt.Figure:
    """Résidus en échelle log (erreur relative) vs prix prédit."""
    y_true_raw = np.asarray(y_true_raw, dtype=float)
    y_pred_raw = np.clip(np.asarray(y_pred_raw, dtype=float), 1, None)
    resid_log = np.log1p(y_true_raw) - np.log1p(y_pred_raw)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred_raw, resid_log, alpha=0.4, color="#55A868", edgecolor="none")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Prix prédit (USD)")
    ax.set_ylabel("Résidu (log réel − log prédit)")
    ax.set_title(title)
    fig.tight_layout()
    return fig
