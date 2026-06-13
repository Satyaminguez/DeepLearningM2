"""Construction des matrices de features pour la modélisation.

Deux chemins d'encodage sont fournis, car les modèles n'attendent pas la
même représentation :

* ``make_preprocessor`` : ``ColumnTransformer`` scikit-learn (imputation +
  standardisation + one-hot). Utilisé par la baseline ML **et** le MLP, qui
  consomment tous deux une matrice dense.
* ``TabularEncoder`` : sépare les numériques (standardisées) des
  catégorielles (encodées en **indices entiers**), comme l'exige le
  FT-Transformer qui apprend une *embedding* par modalité.

La cible (prix) est très asymétrique : on modélise ``log1p(prix)`` afin de
stabiliser la variance et d'éviter que les hypercars (> 1 M$) n'écrasent
l'apprentissage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config


# --------------------------------------------------------------------------- #
# Cible et séparation train/test
# --------------------------------------------------------------------------- #
def get_xy(
    df_clean: pd.DataFrame, log_target: bool = True
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Sépare features et cible, en retirant les lignes sans prix.

    Returns
    -------
    X : DataFrame des features (``config.ALL_FEATURES``).
    y : cible utilisée pour l'entraînement (log1p du prix si ``log_target``).
    y_raw : prix en dollars (échelle d'origine), pour l'évaluation métier.
    """
    df = df_clean.dropna(subset=[config.TARGET]).copy()
    X = df[config.ALL_FEATURES].copy()
    y_raw = df[config.TARGET].to_numpy(dtype=float)
    y = np.log1p(y_raw) if log_target else y_raw
    return X, y, y_raw


def split_data(
    X: pd.DataFrame,
    y: np.ndarray,
    y_raw: np.ndarray,
    test_size: float = 0.2,
    seed: int = config.RANDOM_STATE,
):
    """Découpe train/test en conservant l'alignement avec le prix brut."""
    return train_test_split(X, y, y_raw, test_size=test_size, random_state=seed)


# --------------------------------------------------------------------------- #
# Chemin scikit-learn : ML classique + MLP
# --------------------------------------------------------------------------- #
def make_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Crée le préprocesseur scikit-learn (imputation, scaling, one-hot).

    * Numériques : imputation médiane (robuste aux valeurs extrêmes) puis
      standardisation (indispensable pour les modèles régularisés et le MLP).
    * Catégorielles : imputation par le mode puis one-hot encoding, avec
      ``handle_unknown='ignore'`` pour ne pas planter sur une marque inédite.
    """
    numeric_features = numeric_features or config.NUMERIC_FEATURES
    categorical_features = categorical_features or config.CATEGORICAL_FEATURES

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # sparse_output=False : sortie dense, directement consommable par
            # les modèles linéaires ET le MLP Keras (jeu de petite taille).
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Renvoie les noms de colonnes après transformation (pour l'analyse des
    coefficients de la régression régularisée)."""
    return list(preprocessor.get_feature_names_out())


def prepare_dense_matrices(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, ColumnTransformer]:
    """Ajuste le préprocesseur sur le train et renvoie des matrices ``float32``.

    Utilisé par le MLP (entrée dense). Le préprocesseur est ajusté **uniquement**
    sur le train pour éviter toute fuite de données.
    """
    preprocessor = make_preprocessor()
    X_tr = preprocessor.fit_transform(X_train).astype("float32")
    X_te = preprocessor.transform(X_test).astype("float32")
    return X_tr, X_te, preprocessor


# --------------------------------------------------------------------------- #
# Chemin FT-Transformer : numériques + indices catégoriels
# --------------------------------------------------------------------------- #
class TabularEncoder:
    """Encode un tableau pour le FT-Transformer.

    - Numériques : imputation médiane + standardisation (``float32``).
    - Catégorielles : encodage ordinal en indices entiers ; l'indice 0 est
      réservé aux modalités inconnues (jamais vues à l'entraînement), ce qui
      permet une *embedding* dédiée « inconnu ».

    L'attribut ``cardinalities`` (taille de vocabulaire par colonne
    catégorielle, +1 pour l'inconnu) est passé aux couches d'embedding.
    """

    def __init__(
        self,
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
    ) -> None:
        self.numeric_features = numeric_features or config.NUMERIC_FEATURES
        self.categorical_features = categorical_features or config.CATEGORICAL_FEATURES
        self._imputer = SimpleImputer(strategy="median")
        self._scaler = StandardScaler()
        self._ordinal = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
        self.cardinalities: list[int] = []

    def fit(self, X: pd.DataFrame) -> "TabularEncoder":
        num = self._imputer.fit_transform(X[self.numeric_features])
        self._scaler.fit(num)
        self._ordinal.fit(X[self.categorical_features].astype(str))
        # +1 : on décale les indices pour réserver 0 à l'inconnu.
        self.cardinalities = [len(c) + 1 for c in self._ordinal.categories_]
        return self

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        num = self._imputer.transform(X[self.numeric_features])
        num = self._scaler.transform(num).astype("float32")
        cat = self._ordinal.transform(X[self.categorical_features].astype(str))
        cat = (cat + 1).astype("int64")  # -1 (inconnu) -> 0
        return num, cat

    def fit_transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(X).transform(X)
