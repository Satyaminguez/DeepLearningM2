"""Chargement du dataset brut.

Le dataset n'est volontairement **pas** versionné dans le dépôt Git
(cf. README et .gitignore). Ce module se charge de le lire depuis
``data/raw/`` et lève une erreur explicite, avec la marche à suivre,
s'il est absent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config

_DOWNLOAD_HINT = (
    "Dataset introuvable : '{path}'.\n"
    "Le dataset n'est pas versionné dans Git (cf. critères du projet).\n"
    "Téléchargez-le depuis Kaggle puis placez le CSV dans data/raw/ :\n"
    "  https://www.kaggle.com/datasets/ayushparwal2026/cars-dataset\n"
    "Nom de fichier attendu : '{name}'."
)


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Charge le CSV brut des voitures dans un ``DataFrame``.

    Le fichier contient des caractères accentués (marques, etc.) ; on tente
    donc l'UTF-8 puis on bascule sur Latin-1 qui couvre l'ensemble du fichier.

    Parameters
    ----------
    path:
        Chemin du CSV. Par défaut ``data/raw/Cars Datasets 2025.csv``.

    Returns
    -------
    pandas.DataFrame
        Données brutes, toutes colonnes en ``object`` (texte non parsé).
    """
    csv_path = Path(path) if path is not None else config.RAW_CSV_PATH

    if not csv_path.exists():
        raise FileNotFoundError(
            _DOWNLOAD_HINT.format(path=csv_path, name=config.RAW_CSV_NAME)
        )

    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    # Dernier recours : on force Latin-1 (jamais d'échec de décodage).
    return pd.read_csv(csv_path, encoding="latin-1")
