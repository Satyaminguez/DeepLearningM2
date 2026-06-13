"""Réseau de neurones fondamental : un MLP (perceptron multicouche).

**Pourquoi un MLP et pas un CNN/RNN ?** Les données sont *tabulaires* : chaque
colonne est une caractéristique sans structure spatiale (qui justifierait un
CNN) ni séquentielle/temporelle (qui justifierait un RNN). Le MLP, qui apprend
des combinaisons non linéaires arbitraires de toutes les features, est
l'architecture de référence pour ce type de données.

Stratégies anti-gradient (vanishing/exploding), exigées par le sujet :
* **Initialisation He** adaptée aux activations ReLU (préserve la variance) ;
* **ReLU** (gradient constant pour x>0, pas de saturation comme sigmoïde/tanh) ;
* **standardisation des entrées** (StandardScaler) qui joue le rôle de
  normalisation d'entrée et stabilise les premières couches ;
* régularisation **L2 + Dropout** contre le surapprentissage.

À propos de la **Batch Normalization** : elle est disponible (``use_batchnorm``)
mais **désactivée par défaut**. Nos expériences (cf. notebook, Jalon 6) montrent
qu'elle *dégrade* nettement les performances sur ces entrées tabulaires
**creuses** (one-hot) — un phénomène documenté : la BN, pensée pour les CNN,
estime des statistiques de mini-lot instables sur des colonnes binaires rares.
Le Transformer (Jalon 8) utilise quant à lui la **LayerNorm**, mieux adaptée.
"""

from __future__ import annotations

import os

# Réduit le bruit de log TensorFlow avant l'import.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

from . import config  # noqa: E402


def build_mlp(
    input_dim: int,
    hidden_units: tuple[int, ...] = (128, 64, 32),
    dropout: float = 0.1,
    l2: float = 1e-4,
    learning_rate: float = 1e-3,
    use_batchnorm: bool = False,
    activation: str = "relu",
) -> keras.Model:
    """Construit et compile un MLP de régression (sortie linéaire scalaire).

    Parameters
    ----------
    input_dim:
        Nombre de features après préprocessing one-hot (entrée dense).
    hidden_units:
        Tailles des couches cachées.
    dropout, l2:
        Intensités de régularisation.
    use_batchnorm:
        Active la Batch Normalization (stabilité du gradient).
    """
    reg = keras.regularizers.l2(l2) if l2 else None
    initializer = "he_normal" if activation == "relu" else "glorot_uniform"

    model = keras.Sequential(name="MLP")
    model.add(keras.layers.Input(shape=(input_dim,)))
    for units in hidden_units:
        model.add(
            keras.layers.Dense(
                units, kernel_initializer=initializer, kernel_regularizer=reg
            )
        )
        if use_batchnorm:
            # BatchNorm avant l'activation : normalise les pré-activations.
            model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.Activation(activation))
        if dropout:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1, name="price_log"))  # régression -> linéaire

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def count_params(model: keras.Model) -> int:
    """Nombre de paramètres entraînables (pour la comparaison ML vs DL)."""
    return int(sum(tf.size(w).numpy() for w in model.trainable_weights))
