"""Nettoyage et parsing du dataset brut.

Le CSV d'origine stocke **toutes** les colonnes sous forme de texte bruité :
unités collées aux nombres (``"963 hp"``, ``"3,982 cc"``), fourchettes
(``"70-85 hp"``, ``"$12,000-$15,000"``), séparateurs de milliers, libellés
de carburant incohérents (``"plug in hyrbrid"``)... Ce module transforme ce
texte en un ``DataFrame`` propre, typé et prêt pour l'EDA et la modélisation.

Principe de conception : chaque transformation est une petite fonction pure
et testée unitairement (cf. ``tests/test_preprocessing.py``), ce qui rend le
nettoyage robuste, lisible et reproductible.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Regex partagée : capture un entier ou un décimal (point décimal).
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


# --------------------------------------------------------------------------- #
# Briques de parsing numérique
# --------------------------------------------------------------------------- #
def _extract_numbers(text: object) -> list[float]:
    """Extrait tous les nombres d'une chaîne, séparateurs de milliers ignorés.

    >>> _extract_numbers("$12,000-$15,000")
    [12000.0, 15000.0]
    >>> _extract_numbers("100 - 140 Nm")
    [100.0, 140.0]
    >>> _extract_numbers(None)
    []
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    s = str(text).replace(",", "")  # retire les séparateurs de milliers
    return [float(m) for m in _NUM_RE.findall(s)]


def parse_numeric(text: object) -> float:
    """Parse une grandeur physique avec unité en flottant.

    Les fourchettes (``"70-85 hp"``) sont résumées par leur **moyenne**, ce qui
    est un estimateur central neutre. Renvoie ``NaN`` si aucun nombre n'est
    présent (valeur manquante ou texte non numérique).
    """
    nums = _extract_numbers(text)
    return float(np.mean(nums)) if nums else np.nan


def parse_price(text: object) -> float:
    """Parse un prix en dollars vers un flottant.

    Gère le symbole ``$``, les séparateurs de milliers et les fourchettes
    (``"$12,000-$15,000"`` -> 13500). La moyenne de la fourchette est utilisée
    comme valeur ponctuelle. Renvoie ``NaN`` si le prix est illisible.
    """
    return parse_numeric(text)


_CC_RE = re.compile(r"([\d.,]+)\s*cc", re.IGNORECASE)
_KWH_RE = re.compile(r"([\d.,]+)\s*kwh", re.IGNORECASE)


def _to_float(token: str) -> float:
    """Convertit un token numérique (avec séparateurs) en flottant."""
    return float(token.replace(",", "").strip(" ."))


def parse_displacement_and_battery(text: object) -> tuple[float, float]:
    """Sépare cylindrée (cc) et capacité batterie (kWh) d'une même cellule.

    La colonne brute ``CC/Battery Capacity`` mélange deux grandeurs de nature
    différente : la cylindrée des moteurs thermiques (``"3,982 cc"``) et la
    capacité batterie des véhicules électrifiés (``"95 kwh"``), parfois les
    deux pour les hybrides (``"1,600 cc / 13.8 kwh"``).

    On renvoie ``(engine_cc, battery_kwh)`` où **0 encode une absence réelle**
    (un véhicule 100 % électrique a 0 cc de cylindrée ; un thermique pur a
    0 kWh de batterie). ``(NaN, NaN)`` si la cellule est vide/illisible.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return np.nan, np.nan
    s = str(text)
    cc_vals = [_to_float(m) for m in _CC_RE.findall(s)]
    kwh_vals = [_to_float(m) for m in _KWH_RE.findall(s)]
    if not cc_vals and not kwh_vals:
        return np.nan, np.nan
    engine_cc = float(np.mean(cc_vals)) if cc_vals else 0.0
    battery_kwh = float(np.mean(kwh_vals)) if kwh_vals else 0.0
    return engine_cc, battery_kwh


def parse_seats(text: object) -> float:
    """Parse le nombre de places.

    - ``"2+2"`` (configuration sportive) -> 4 places (somme).
    - ``"2-6"`` / fourchette -> capacité **maximale** (6).
    - Valeurs aberrantes hors [1, 20] -> ``NaN`` (seront imputées).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return np.nan
    s = str(text).strip()
    nums = _extract_numbers(s)
    if not nums:
        return np.nan
    value = float(sum(nums)) if "+" in s else float(max(nums))
    return value if 1 <= value <= 20 else np.nan


# --------------------------------------------------------------------------- #
# Briques de normalisation catégorielle
# --------------------------------------------------------------------------- #
def normalize_brand(text: object) -> str:
    """Normalise le nom de marque (majuscules, espaces compactés)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "UNKNOWN"
    return re.sub(r"\s+", " ", str(text).strip().upper())


def normalize_fuel(text: object) -> str:
    """Range un libellé de carburant bruité dans une catégorie canonique.

    L'ordre de priorité gère les combinaisons (``"Petrol/Hybrid"`` -> Hybrid,
    ``"Hybrid / Plug-in"`` -> Plug-in Hybrid) et les fautes de frappe
    (``"plug in hyrbrid"``).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "Other"
    s = str(text).strip().lower()
    has_hybrid = "hybrid" in s or "hyrbrid" in s  # tolère la faute de frappe
    if "plug" in s and has_hybrid:
        return "Plug-in Hybrid"
    if has_hybrid:
        return "Hybrid"
    if "hydrogen" in s:
        return "Hydrogen"
    if "electric" in s or "ev" in s:
        return "Electric"
    if "diesel" in s:
        return "Diesel"
    if "petrol" in s or "gasoline" in s or "gas" in s:
        return "Petrol"
    return "Other"


def normalize_engine_config(text: object) -> str:
    """Déduit la configuration moteur (V8, Inline, Electric...) du texte libre.

    On privilégie l'architecture mécanique (V/W/Flat/Inline), la plus
    corrélée au prix, avant les étiquettes d'énergie (Electric/Hybrid).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "Other"
    s = str(text).strip().upper()

    m = re.search(r"\bV(\d{1,2})\b", s)
    if m:
        return f"V{m.group(1)}"
    if re.search(r"\bW\d{1,2}\b", s):
        return "W"
    if "BOXER" in s or "FLAT" in s:
        return "Flat"
    if re.search(r"\bI\d\b", s) or "INLINE" in s or "CYLINDER" in s:
        return "Inline"
    if "ELECTRIC" in s:
        return "Electric"
    return "Other"


# --------------------------------------------------------------------------- #
# Pipeline de nettoyage complet
# --------------------------------------------------------------------------- #
# Correspondance colonne brute -> (colonne propre, fonction de parsing).
_NUMERIC_PARSERS: dict[str, tuple[str, callable]] = {
    "HorsePower": ("horsepower_hp", parse_numeric),
    "Total Speed": ("top_speed_kmh", parse_numeric),
    "Performance(0 - 100 )KM/H": ("acceleration_s", parse_numeric),
    "Torque": ("torque_nm", parse_numeric),
    "Cars Prices": ("price_usd", parse_price),
}


def clean_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Transforme le ``DataFrame`` brut en table propre et typée.

    Colonnes de sortie : ``brand, model, engine_config, fuel_type,
    engine_cc, horsepower_hp, top_speed_kmh, acceleration_s, torque_nm,
    seats, price_usd``.

    Aucune ligne n'est supprimée ici (hormis les doublons exacts) : la
    gestion des valeurs manquantes/aberrantes est laissée au pipeline de
    features et à l'étape EDA, qui la documentent explicitement.
    """
    df = df_raw.copy()
    out = pd.DataFrame(index=df.index)

    # Catégorielles
    out["brand"] = df["Company Names"].map(normalize_brand)
    out["model"] = df["Cars Names"].astype(str).str.strip()
    out["engine_config"] = df["Engines"].map(normalize_engine_config)
    out["fuel_type"] = df["Fuel Types"].map(normalize_fuel)

    # Numériques (unités parsées)
    for raw_col, (clean_col, fn) in _NUMERIC_PARSERS.items():
        out[clean_col] = df[raw_col].map(fn)

    # Cylindrée + batterie : deux grandeurs séparées depuis une même colonne
    cc_kwh = df["CC/Battery Capacity"].map(parse_displacement_and_battery)
    out["engine_cc"] = [v[0] for v in cc_kwh]
    out["battery_kwh"] = [v[1] for v in cc_kwh]

    # Places (logique dédiée)
    out["seats"] = df["Seats"].map(parse_seats)

    # Doublons exacts (même voiture saisie deux fois)
    out = out.drop_duplicates().reset_index(drop=True)
    return out


def parsing_report(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> pd.DataFrame:
    """Construit un tableau de diagnostic du parsing (taux de NaN par colonne).

    Utile dans le notebook pour montrer que le nettoyage est maîtrisé et
    quantifier ce qui n'a pas pu être parsé.
    """
    rows = []
    for col in df_clean.columns:
        n_missing = int(df_clean[col].isna().sum())
        rows.append(
            {
                "colonne": col,
                "type": str(df_clean[col].dtype),
                "n_manquants": n_missing,
                "pct_manquants": round(100 * n_missing / len(df_clean), 2),
                "n_uniques": int(df_clean[col].nunique(dropna=True)),
            }
        )
    report = pd.DataFrame(rows)
    report.attrs["n_lignes_brut"] = len(df_raw)
    report.attrs["n_lignes_propre"] = len(df_clean)
    report.attrs["n_doublons_retires"] = len(df_raw) - len(df_clean)
    return report
