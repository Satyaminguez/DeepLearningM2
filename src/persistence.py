"""Sauvegarde et chargement des artefacts entraînés.

Sépare clairement les deux phases du projet :
* le **notebook** entraîne les modèles puis les sérialise dans ``models/`` ;
* le **dashboard Streamlit** se contente de les recharger (pas de
  réentraînement à chaque lancement).

Le FT-Transformer contient des couches personnalisées : on sauvegarde donc ses
**poids** + sa configuration, et on reconstruit l'architecture au chargement
(plus robuste que la sérialisation complète d'un modèle à couches custom).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from . import config

# Noms de fichiers des artefacts (dans models/).
ML_MODELS_FILE = "ml_models.joblib"
MLP_MODEL_FILE = "mlp_model.keras"
MLP_PREPROCESSOR_FILE = "mlp_preprocessor.joblib"
FT_WEIGHTS_FILE = "ft_transformer.weights.h5"
FT_CONFIG_FILE = "ft_transformer_config.joblib"
FT_ENCODER_FILE = "tabular_encoder.joblib"
METRICS_FILE = "model_comparison.csv"
FEATURE_META_FILE = "feature_metadata.joblib"


# --------------------------------------------------------------------------- #
# Génériques
# --------------------------------------------------------------------------- #
def _path(name: str) -> Path:
    config.ensure_dirs()
    return config.MODELS_DIR / name


# --------------------------------------------------------------------------- #
# ML classique
# --------------------------------------------------------------------------- #
def save_ml_models(models: dict) -> Path:
    """Sérialise le dictionnaire des pipelines scikit-learn ajustés."""
    path = _path(ML_MODELS_FILE)
    joblib.dump(models, path)
    return path


def load_ml_models() -> dict:
    return joblib.load(_path(ML_MODELS_FILE))


# --------------------------------------------------------------------------- #
# MLP (modèle Keras standard -> sauvegarde native)
# --------------------------------------------------------------------------- #
def save_mlp(model, preprocessor) -> None:
    model.save(_path(MLP_MODEL_FILE))
    joblib.dump(preprocessor, _path(MLP_PREPROCESSOR_FILE))


def load_mlp():
    """Charge (modèle MLP, préprocesseur dense). Import paresseux de Keras."""
    from tensorflow import keras

    model = keras.models.load_model(_path(MLP_MODEL_FILE))
    preprocessor = joblib.load(_path(MLP_PREPROCESSOR_FILE))
    return model, preprocessor


# --------------------------------------------------------------------------- #
# FT-Transformer (couches custom -> poids + reconstruction)
# --------------------------------------------------------------------------- #
def save_ft_transformer(model, build_config: dict, encoder) -> None:
    """Sauvegarde poids + config de reconstruction + encodeur tabulaire."""
    model.save_weights(_path(FT_WEIGHTS_FILE))
    joblib.dump(build_config, _path(FT_CONFIG_FILE))
    joblib.dump(encoder, _path(FT_ENCODER_FILE))


def load_ft_transformer():
    """Reconstruit l'architecture, recharge les poids et l'encodeur.

    Returns
    -------
    (model, encoder)
    """
    from .transformer_model import build_ft_transformer

    build_config = joblib.load(_path(FT_CONFIG_FILE))
    encoder = joblib.load(_path(FT_ENCODER_FILE))
    model = build_ft_transformer(**build_config)
    model.load_weights(_path(FT_WEIGHTS_FILE))
    return model, encoder


# --------------------------------------------------------------------------- #
# Métriques et métadonnées de features (pour le dashboard)
# --------------------------------------------------------------------------- #
def save_metrics(df: pd.DataFrame) -> None:
    df.to_csv(_path(METRICS_FILE))


def load_metrics() -> pd.DataFrame:
    return pd.read_csv(_path(METRICS_FILE), index_col=0)


def build_feature_metadata(clean_df: pd.DataFrame) -> dict:
    """Résume les plages numériques et modalités catégorielles.

    Permet au dashboard de construire ses widgets (sliders, listes
    déroulantes) sans dépendre du dataset brut non versionné.
    """
    meta: dict = {"numeric": {}, "categorical": {}}
    for col in config.NUMERIC_FEATURES:
        s = clean_df[col].dropna()
        meta["numeric"][col] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "median": float(s.median()),
        }
    for col in config.CATEGORICAL_FEATURES:
        meta["categorical"][col] = sorted(clean_df[col].dropna().unique().tolist())
    return meta


def save_feature_metadata(clean_df: pd.DataFrame) -> None:
    joblib.dump(build_feature_metadata(clean_df), _path(FEATURE_META_FILE))


def load_feature_metadata() -> dict:
    return joblib.load(_path(FEATURE_META_FILE))


def all_artifacts_exist() -> bool:
    """Vrai si tous les artefacts nécessaires au dashboard sont présents."""
    names = [
        ML_MODELS_FILE, MLP_MODEL_FILE, MLP_PREPROCESSOR_FILE,
        FT_WEIGHTS_FILE, FT_CONFIG_FILE, FT_ENCODER_FILE,
        METRICS_FILE, FEATURE_META_FILE,
    ]
    return all((config.MODELS_DIR / n).exists() for n in names)
