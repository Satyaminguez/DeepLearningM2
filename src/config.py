"""Configuration centrale : chemins, constantes et reproductibilité.

Regrouper les chemins et les constantes ici évite les valeurs « en dur »
dispersées dans le code et garantit que le notebook, les tests et le
dashboard partagent exactement la même configuration.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Reproductibilité
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Fixe les graines aléatoires (Python, NumPy, TensorFlow) si disponible.

    Appelée en début de notebook et d'entraînement pour que les résultats
    soient reproductibles d'une exécution à l'autre.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # TensorFlow est optionnel (non requis pour la partie ML classique)
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:  # pragma: no cover - dépend de l'environnement
        pass


# --------------------------------------------------------------------------- #
# Arborescence du projet
# --------------------------------------------------------------------------- #
# config.py est dans src/ ; la racine du projet est donc le parent de src/.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Nom du fichier brut tel que téléchargé depuis Kaggle.
RAW_CSV_NAME: str = "Cars Datasets 2025.csv"
RAW_CSV_PATH: Path = RAW_DATA_DIR / RAW_CSV_NAME

# --------------------------------------------------------------------------- #
# Schéma des données
# --------------------------------------------------------------------------- #
# Colonnes du CSV brut (telles quelles, avec leurs noms d'origine bruités).
RAW_COLUMNS: list[str] = [
    "Company Names",
    "Cars Names",
    "Engines",
    "CC/Battery Capacity",
    "HorsePower",
    "Total Speed",
    "Performance(0 - 100 )KM/H",
    "Cars Prices",
    "Fuel Types",
    "Seats",
    "Torque",
]

# Cible de régression.
TARGET: str = "price_usd"

# Variables numériques après nettoyage.
NUMERIC_FEATURES: list[str] = [
    "engine_cc",
    "battery_kwh",
    "horsepower_hp",
    "top_speed_kmh",
    "acceleration_s",
    "torque_nm",
    "seats",
]

# Variables catégorielles après nettoyage.
CATEGORICAL_FEATURES: list[str] = [
    "brand",
    "fuel_type",
    "engine_config",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def ensure_dirs() -> None:
    """Crée les dossiers de sortie (modèles, figures) s'ils n'existent pas."""
    for d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
