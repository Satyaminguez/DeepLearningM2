# -*- coding: utf-8 -*-
"""Tests unitaires des fonctions de parsing/nettoyage.

Ces tests ne dépendent **pas** du dataset (non versionné) : ils valident la
logique de parsing sur des entrées contrôlées. Ils s'exécutent donc en CI.

Lancer :  pytest -q
"""

import math

import numpy as np
import pandas as pd
import pytest

from src import preprocessing as pp


# --------------------------------------------------------------------------- #
# Extraction de nombres
# --------------------------------------------------------------------------- #
def test_extract_numbers_basic():
    assert pp._extract_numbers("963 hp") == [963.0]
    assert pp._extract_numbers("100 - 140 Nm") == [100.0, 140.0]
    assert pp._extract_numbers("$12,000-$15,000") == [12000.0, 15000.0]


def test_extract_numbers_empty():
    assert pp._extract_numbers(None) == []
    assert pp._extract_numbers(float("nan")) == []
    assert pp._extract_numbers("Electric") == []


# --------------------------------------------------------------------------- #
# Prix
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$1,100,000 ", 1_100_000.0),
        ("$460,000 ", 460_000.0),
        ("$12,000-$15,000", 13_500.0),   # moyenne de la fourchette
        ("$253,290 ", 253_290.0),
    ],
)
def test_parse_price(raw, expected):
    assert pp.parse_price(raw) == pytest.approx(expected)


def test_parse_price_missing():
    assert math.isnan(pp.parse_price(None))


# --------------------------------------------------------------------------- #
# Grandeurs numériques avec unités / fourchettes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw, expected",
    [("963 hp", 963.0), ("70-85 hp", 77.5), ("340 km/h", 340.0), ("2.5 sec", 2.5)],
)
def test_parse_numeric(raw, expected):
    assert pp.parse_numeric(raw) == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# Places
# --------------------------------------------------------------------------- #
def test_parse_seats_variants():
    assert pp.parse_seats("5") == 5.0
    assert pp.parse_seats("2+2") == 4.0          # 2+2 = 4 places (somme)
    assert pp.parse_seats("7-8") == 8.0          # fourchette -> capacité max
    assert math.isnan(pp.parse_seats("99"))      # aberrant -> NaN
    assert math.isnan(pp.parse_seats(None))


# --------------------------------------------------------------------------- #
# Cylindrée vs batterie
# --------------------------------------------------------------------------- #
def test_displacement_and_battery():
    cc, kwh = pp.parse_displacement_and_battery("3,982 cc")
    assert cc == pytest.approx(3982.0) and kwh == 0.0       # thermique pur
    cc, kwh = pp.parse_displacement_and_battery("95 kwh")
    assert cc == 0.0 and kwh == pytest.approx(95.0)         # 100% électrique
    cc, kwh = pp.parse_displacement_and_battery("1,600 cc / 13.8 kwh")
    assert cc == pytest.approx(1600.0) and kwh == pytest.approx(13.8)   # hybride


def test_displacement_missing():
    cc, kwh = pp.parse_displacement_and_battery("-")
    assert math.isnan(cc) and math.isnan(kwh)


# --------------------------------------------------------------------------- #
# Normalisation catégorielle
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("plug in hyrbrid", "Plug-in Hybrid"),   # tolère la faute de frappe
        ("Petrol/Hybrid", "Hybrid"),
        ("Hybrid / Plug-in", "Plug-in Hybrid"),
        ("Diesel", "Diesel"),
        ("Electric", "Electric"),
        ("Petrol", "Petrol"),
        ("Hydrogen", "Hydrogen"),
    ],
)
def test_normalize_fuel(raw, expected):
    assert pp.normalize_fuel(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("V8", "V8"),
        ("V12", "V12"),
        ("3.3L,V6,TWIN TURBO DIESEL", "V6"),
        ("BOXER-4", "Flat"),
        ("I4 + ELECTRIC", "Inline"),
        ("ELECTRIC MOTOR", "Electric"),
        ("2.0L HYBRID", "Other"),
    ],
)
def test_normalize_engine_config(raw, expected):
    assert pp.normalize_engine_config(raw) == expected


def test_normalize_brand():
    assert pp.normalize_brand("  rolls   royce ") == "ROLLS ROYCE"
    assert pp.normalize_brand(None) == "UNKNOWN"


# --------------------------------------------------------------------------- #
# Nettoyage complet d'un mini-DataFrame
# --------------------------------------------------------------------------- #
def test_clean_dataframe_end_to_end():
    raw = pd.DataFrame(
        {
            "Company Names": ["FERRARI", "tesla"],
            "Cars Names": ["SF90", "Model 3"],
            "Engines": ["V8", "ELECTRIC MOTOR"],
            "CC/Battery Capacity": ["3,990 cc", "75 kwh"],
            "HorsePower": ["963 hp", "283 hp"],
            "Total Speed": ["340 km/h", "225 km/h"],
            "Performance(0 - 100 )KM/H": ["2.5 sec", "5.8 sec"],
            "Cars Prices": ["$1,100,000 ", "$40,000-$50,000"],
            "Fuel Types": ["plug in hyrbrid", "Electric"],
            "Seats": ["2", "5"],
            "Torque": ["800 Nm", "420 Nm"],
        }
    )
    clean = pp.clean_dataframe(raw)
    assert list(clean.columns) == [
        "brand", "model", "engine_config", "fuel_type",
        "horsepower_hp", "top_speed_kmh", "acceleration_s", "torque_nm",
        "price_usd", "engine_cc", "battery_kwh", "seats",
    ]
    assert clean.loc[0, "brand"] == "FERRARI"
    assert clean.loc[0, "engine_cc"] == pytest.approx(3990.0)
    assert clean.loc[1, "battery_kwh"] == pytest.approx(75.0)
    assert clean.loc[1, "engine_cc"] == 0.0          # EV -> 0 cc
    assert clean.loc[1, "price_usd"] == pytest.approx(45000.0)  # moyenne fourchette
    assert clean.loc[0, "fuel_type"] == "Plug-in Hybrid"
