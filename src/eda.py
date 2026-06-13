"""Analyse exploratoire : visualisations et détection d'anomalies.

Toutes les fonctions renvoient un objet ``matplotlib.figure.Figure`` afin de
pouvoir être affichées dans le notebook **et** réutilisées dans le dashboard
Streamlit, sans dupliquer la logique de tracé.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config


def set_plot_style() -> None:
    """Applique un style homogène et lisible à toutes les figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["axes.titleweight"] = "bold"


# --------------------------------------------------------------------------- #
# Distributions
# --------------------------------------------------------------------------- #
def plot_target_distribution(df: pd.DataFrame) -> plt.Figure:
    """Distribution du prix en échelle brute et en échelle log.

    Illustre la forte asymétrie à droite (hypercars) qui motive la
    modélisation de ``log1p(prix)``.
    """
    price = df[config.TARGET].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(price, bins=50, ax=axes[0], color="#4C72B0")
    axes[0].set_title("Prix (échelle brute)")
    axes[0].set_xlabel("Prix (USD)")
    sns.histplot(np.log1p(price), bins=50, ax=axes[1], color="#55A868")
    axes[1].set_title("log1p(Prix) — variance stabilisée")
    axes[1].set_xlabel("log1p(Prix)")
    fig.tight_layout()
    return fig


def plot_numeric_distributions(df: pd.DataFrame) -> plt.Figure:
    """Histogrammes de toutes les variables numériques nettoyées."""
    cols = config.NUMERIC_FEATURES
    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(df[col].dropna(), bins=40, ax=ax, color="#4C72B0")
        ax.set_title(col)
        ax.set_xlabel("")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_missingness(df: pd.DataFrame) -> plt.Figure:
    """Diagramme du pourcentage de valeurs manquantes par colonne."""
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=miss.values, y=miss.index, ax=ax, color="#C44E52")
    ax.set_title("Valeurs manquantes par colonne (%)")
    ax.set_xlabel("% manquant")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Relations
# --------------------------------------------------------------------------- #
def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Matrice de corrélation (Spearman) des numériques et du prix.

    Spearman plutôt que Pearson car les relations sont monotones mais non
    linéaires (effets de puissance, asymétrie des prix).
    """
    cols = config.NUMERIC_FEATURES + [config.TARGET]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Corrélations de Spearman")
    fig.tight_layout()
    return fig


def plot_price_by_category(
    df: pd.DataFrame, column: str, top: int = 12, log_scale: bool = True
) -> plt.Figure:
    """Boxplots du prix par modalité d'une variable catégorielle.

    On limite aux ``top`` modalités les plus fréquentes pour la lisibilité.
    """
    order = df[column].value_counts().head(top).index
    sub = df[df[column].isin(order)]
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=sub, x=column, y=config.TARGET, order=order, ax=ax)
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylabel("Prix (USD, échelle log)")
    ax.set_title(f"Prix par {column}")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.tight_layout()
    return fig


def plot_scatter_vs_price(df: pd.DataFrame, column: str) -> plt.Figure:
    """Nuage de points variable ↔ prix (prix en log) avec tendance."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(
        data=df, x=column, y=config.TARGET, alpha=0.4, ax=ax, color="#4C72B0"
    )
    ax.set_yscale("log")
    ax.set_ylabel("Prix (USD, échelle log)")
    ax.set_title(f"{column} ↔ Prix")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Détection d'anomalies
# --------------------------------------------------------------------------- #
def detect_outliers_iqr(
    series: pd.Series, k: float = 1.5
) -> tuple[pd.Series, float, float]:
    """Détecte les valeurs hors de [Q1 - k·IQR, Q3 + k·IQR].

    Returns
    -------
    mask : Série booléenne (True = valeur aberrante).
    lower, upper : bornes de l'intervalle de Tukey.
    """
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    mask = (series < lower) | (series > upper)
    return mask, lower, upper


def outlier_summary(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Tableau récapitulatif des valeurs aberrantes (méthode IQR) par colonne."""
    columns = columns or config.NUMERIC_FEATURES + [config.TARGET]
    rows = []
    for col in columns:
        mask, lower, upper = detect_outliers_iqr(df[col].dropna())
        rows.append(
            {
                "colonne": col,
                "n_aberrants": int(mask.sum()),
                "pct": round(100 * mask.sum() / df[col].notna().sum(), 2),
                "borne_basse": round(float(lower), 1),
                "borne_haute": round(float(upper), 1),
                "max_observe": round(float(df[col].max()), 1),
            }
        )
    return pd.DataFrame(rows)
