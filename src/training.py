"""Boucle d'entraînement, callbacks et recherche d'hyperparamètres (Keras).

Regroupe l'« optimisation » de la partie Deep Learning (Jalon 6) :
* callbacks ``EarlyStopping`` (restaure les meilleurs poids) et
  ``ReduceLROnPlateau`` (diminue le pas quand la validation stagne) ;
* recherche d'hyperparamètres légère mais explicite ;
* comparaison empirique d'optimiseurs pour justifier le choix d'Adam.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from . import config  # noqa: E402
from .dl_models import build_mlp  # noqa: E402


def make_callbacks(
    patience: int = 20, monitor: str = "val_loss", min_lr: float = 1e-5
) -> list[keras.callbacks.Callback]:
    """Callbacks standards : stop sur NaN + arrêt anticipé + réduction du LR.

    ``TerminateOnNaN`` stoppe immédiatement un entraînement qui diverge
    (gradient explosif) au lieu de tourner dans le vide.
    """
    return [
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.EarlyStopping(
            monitor=monitor, patience=patience, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, factor=0.5, patience=max(patience // 3, 3),
            min_lr=min_lr,
        ),
    ]


def train_model(
    model: keras.Model,
    X_train,
    y_train: np.ndarray,
    validation_data: tuple,
    epochs: int = 200,
    batch_size: int = 32,
    patience: int = 20,
    verbose: int = 0,
) -> tuple[keras.callbacks.History, float]:
    """Entraîne un modèle Keras et renvoie (history, temps d'entraînement s)."""
    config.set_seed()
    start = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=make_callbacks(patience=patience),
        verbose=verbose,
    )
    elapsed = time.perf_counter() - start
    return history, elapsed


def search_mlp_hyperparameters(
    input_dim: int,
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    grid: list[dict] | None = None,
    epochs: int = 150,
    batch_size: int = 32,
) -> tuple[dict, pd.DataFrame]:
    """Recherche d'hyperparamètres par grille légère (val_loss = MSE log).

    Renvoie le meilleur jeu d'hyperparamètres et le tableau complet des essais.
    """
    if grid is None:
        # La grille compare aussi explicitement BatchNorm vs sans-BatchNorm
        # (stratégie de normalisation, Jalon 6).
        grid = [
            {"hidden_units": (128, 64), "dropout": 0.0, "l2": 1e-4, "learning_rate": 1e-3, "use_batchnorm": False},
            {"hidden_units": (256, 128), "dropout": 0.1, "l2": 1e-4, "learning_rate": 1e-3, "use_batchnorm": False},
            {"hidden_units": (256, 128, 64), "dropout": 0.1, "l2": 1e-4, "learning_rate": 1e-3, "use_batchnorm": False},
            {"hidden_units": (128, 64, 32), "dropout": 0.2, "l2": 1e-4, "learning_rate": 1e-3, "use_batchnorm": False},
            {"hidden_units": (256, 128), "dropout": 0.2, "l2": 1e-4, "learning_rate": 1e-3, "use_batchnorm": True},
        ]

    hp_keys = ("hidden_units", "dropout", "l2", "learning_rate", "use_batchnorm")
    rows, best = [], None
    for params in grid:
        config.set_seed()
        model = build_mlp(input_dim=input_dim, **params)
        history, elapsed = train_model(
            model, X_train, y_train, (X_val, y_val),
            epochs=epochs, batch_size=batch_size, patience=20,
        )
        val_loss = float(np.min(history.history["val_loss"]))
        n_epochs = int(np.argmin(history.history["val_loss"]) + 1)
        row = {**params, "val_loss": round(val_loss, 5),
               "epochs_best": n_epochs, "temps_s": round(elapsed, 1)}
        rows.append(row)
        if best is None or val_loss < best["val_loss"]:
            best = row
    results = pd.DataFrame(rows).sort_values("val_loss").reset_index(drop=True)
    best_params = {k: best[k] for k in hp_keys}
    return best_params, results


def compare_optimizers(
    input_dim: int,
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    epochs: int = 250,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Compare des optimiseurs (même architecture) pour justifier le choix.

    Adam, RMSprop et SGD+momentum sont entraînés à pas (LR) raisonnable. Sur ce
    jeu standardisé, ils convergent vers des `val_loss` proches : on retient
    **Adam** pour sa **robustesse** (convergence fiable sans réglage fin du LR).
    """
    specs = [
        ("Adam (lr=1e-3)", lambda: keras.optimizers.Adam(1e-3)),
        ("RMSprop (lr=1e-3)", lambda: keras.optimizers.RMSprop(1e-3)),
        ("SGD+momentum (lr=1e-2)", lambda: keras.optimizers.SGD(1e-2, momentum=0.9)),
    ]
    rows = []
    for label, make_opt in specs:
        config.set_seed()
        model = build_mlp(input_dim=input_dim, hidden_units=(128, 64), dropout=0.0)
        model.compile(optimizer=make_opt(), loss="mse",
                      metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
        history, elapsed = train_model(
            model, X_train, y_train, (X_val, y_val),
            epochs=epochs, batch_size=batch_size, patience=30,
        )
        val = np.asarray(history.history["val_loss"], dtype=float)
        val_min = float(np.nanmin(val)) if np.any(np.isfinite(val)) else float("nan")
        rows.append(
            {
                "optimiseur": label,
                "val_loss_min": round(val_min, 4) if np.isfinite(val_min) else None,
                "epochs": len(val),
                "temps_s": round(elapsed, 1),
            }
        )
    return pd.DataFrame(rows).sort_values("val_loss_min").reset_index(drop=True)


def demonstrate_exploding_gradient(
    input_dim: int,
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    high_lr: float = 5.0,
    epochs: int = 40,
) -> pd.DataFrame:
    """Illustre concrètement le **gradient explosif** et sa correction.

    On entraîne volontairement le même MLP avec un pas (LR) **excessif** :
    * sans gradient clipping -> la perte devient **NaN** (explosion) ;
    * avec ``clipnorm`` -> la norme du gradient est bornée, la perte reste
      **finie** (l'entraînement ne diverge plus).

    C'est la démonstration explicite de la stratégie anti-explosion exigée par
    le sujet (le pas reste trop grand pour *bien* converger, mais ne diverge plus).
    """
    rows = []
    for label, clip in [
        (f"SGD lr={high_lr} (sans clipping)", None),
        (f"SGD lr={high_lr} + clipnorm=1.0", 1.0),
    ]:
        config.set_seed()
        model = build_mlp(input_dim=input_dim, hidden_units=(128, 64), dropout=0.0)
        opt = (
            keras.optimizers.SGD(high_lr, momentum=0.9, clipnorm=clip)
            if clip
            else keras.optimizers.SGD(high_lr, momentum=0.9)
        )
        model.compile(optimizer=opt, loss="mse")
        history = model.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            epochs=epochs, batch_size=32, verbose=0,
            callbacks=[keras.callbacks.TerminateOnNaN()],
        )
        val = np.asarray(history.history["val_loss"], dtype=float)
        diverged = bool(np.any(~np.isfinite(val)))
        rows.append(
            {
                "configuration": label,
                "diverge (gradient explosif)": "⚠️ OUI (NaN)" if diverged else "non",
                "val_loss finale": "NaN" if not np.isfinite(val[-1]) else round(float(val[-1]), 3),
                "epochs avant arrêt": len(val),
            }
        )
    return pd.DataFrame(rows)


def plot_training_history(
    history: keras.callbacks.History, title: str = "Apprentissage"
) -> plt.Figure:
    """Trace les courbes de perte (MSE) et de MAE : apprentissage vs validation."""
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h["loss"], label="train")
    axes[0].plot(h["val_loss"], label="val")
    axes[0].set_title(f"{title} — Perte (MSE log)")
    axes[0].set_xlabel("Époque")
    axes[0].legend()
    if "mae" in h:
        axes[1].plot(h["mae"], label="train")
        axes[1].plot(h["val_mae"], label="val")
        axes[1].set_title(f"{title} — MAE (log)")
        axes[1].set_xlabel("Époque")
        axes[1].legend()
    fig.tight_layout()
    return fig
