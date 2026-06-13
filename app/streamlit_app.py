# -*- coding: utf-8 -*-
"""Dashboard Streamlit — Estimation du prix d'une voiture (MINGUEZ Satya).

Lancement :  ``streamlit run app/streamlit_app.py``

Le dashboard **recharge** les modèles entraînés et sérialisés par le notebook
(dossier ``models/``) : il ne réentraîne rien. Trois onglets :
1. **Prédiction** : saisie interactive des caractéristiques -> prix estimé par
   les trois modèles (ML, MLP, FT-Transformer) ;
2. **Exploration** : visualisations clés du dataset ;
3. **Comparaison** : performances des modèles sur le jeu de test.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
from pathlib import Path

# Rendre le paquet src/ importable (l'app est dans app/).
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src import config, data_loading, persistence, eda

st.set_page_config(page_title="Estimation prix voitures", page_icon="🚗", layout="wide")


# --------------------------------------------------------------------------- #
# Chargement (mis en cache)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_clean_data() -> pd.DataFrame | None:
    """Charge et nettoie le dataset si présent (sinon None)."""
    try:
        from src import preprocessing

        return preprocessing.clean_dataframe(data_loading.load_raw_data())
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=True)
def load_models():
    """Recharge tous les artefacts entraînés."""
    ml = persistence.load_ml_models()
    mlp, mlp_pre = persistence.load_mlp()
    ft, encoder = persistence.load_ft_transformer()
    meta = persistence.load_feature_metadata()
    metrics = persistence.load_metrics()
    return ml, mlp, mlp_pre, ft, encoder, meta, metrics


# --------------------------------------------------------------------------- #
# Prédiction
# --------------------------------------------------------------------------- #
def predict_all(row: pd.DataFrame, ml, mlp, mlp_pre, ft, encoder) -> dict[str, float]:
    """Prédit le prix (USD) avec les trois familles de modèles."""
    preds: dict[str, float] = {}

    # Meilleur modèle linéaire (R2 log le plus élevé déjà trié dans metrics).
    for name in ("ElasticNet", "Ridge", "Lasso", "OLS"):
        if name in ml:
            preds[f"ML · {name}"] = float(np.expm1(ml[name].predict(row)[0]))
            break

    # MLP
    x_dense = mlp_pre.transform(row).astype("float32")
    preds["MLP"] = float(np.expm1(mlp.predict(x_dense, verbose=0).ravel()[0]))

    # FT-Transformer
    x_num, x_cat = encoder.transform(row)
    preds["FT-Transformer"] = float(
        np.expm1(ft.predict([x_num, x_cat], verbose=0).ravel()[0])
    )
    return preds


def prediction_tab(meta, ml, mlp, mlp_pre, ft, encoder) -> None:
    st.subheader("🎯 Estimer le prix d'une voiture")
    st.caption("Renseignez les caractéristiques techniques ; les trois modèles estiment le prix.")

    cats = meta["categorical"]
    nums = meta["numeric"]
    col1, col2, col3 = st.columns(3)

    with col1:
        brand = st.selectbox("Marque", cats["brand"],
                             index=min(cats["brand"].index("PORSCHE") if "PORSCHE" in cats["brand"] else 0,
                                       len(cats["brand"]) - 1))
        fuel = st.selectbox("Carburant", cats["fuel_type"])
        engine = st.selectbox("Configuration moteur", cats["engine_config"])
        seats = st.slider("Places", int(nums["seats"]["min"]), int(nums["seats"]["max"]),
                          int(nums["seats"]["median"]))

    def num_input(label, key, step):
        m = nums[key]
        return st.number_input(label, min_value=float(m["min"]), max_value=float(m["max"]),
                               value=float(m["median"]), step=step)

    with col2:
        hp = num_input("Puissance (hp)", "horsepower_hp", 10.0)
        torque = num_input("Couple (Nm)", "torque_nm", 10.0)
        cc = num_input("Cylindrée (cc, 0 si électrique)", "engine_cc", 100.0)

    with col3:
        speed = num_input("Vitesse max (km/h)", "top_speed_kmh", 5.0)
        accel = num_input("0-100 km/h (s)", "acceleration_s", 0.1)
        battery = num_input("Batterie (kWh, 0 si thermique)", "battery_kwh", 1.0)

    row = pd.DataFrame([{
        "brand": brand, "fuel_type": fuel, "engine_config": engine, "seats": seats,
        "horsepower_hp": hp, "torque_nm": torque, "engine_cc": cc,
        "top_speed_kmh": speed, "acceleration_s": accel, "battery_kwh": battery,
    }])[config.ALL_FEATURES]

    if st.button("Estimer le prix", type="primary"):
        preds = predict_all(row, ml, mlp, mlp_pre, ft, encoder)
        st.markdown("### Prix estimés")
        cols = st.columns(len(preds))
        for c, (name, value) in zip(cols, preds.items()):
            c.metric(name, f"$ {value:,.0f}")
        st.info(f"**Estimation moyenne (ensemble) : $ {np.mean(list(preds.values())):,.0f}**")


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
def eda_tab(clean: pd.DataFrame | None) -> None:
    st.subheader("📊 Exploration du dataset")
    if clean is None:
        st.warning(
            "Dataset introuvable. Placez le CSV Kaggle dans `data/raw/` "
            "pour activer cet onglet (le dataset n'est pas versionné)."
        )
        return
    eda.set_plot_style()
    st.write(f"**{len(clean)} voitures**, {clean['brand'].nunique()} marques.")
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(eda.plot_target_distribution(clean))
        st.pyplot(eda.plot_price_by_category(clean, "brand", top=10))
    with c2:
        st.pyplot(eda.plot_correlation_heatmap(clean))
        st.pyplot(eda.plot_scatter_vs_price(clean, "horsepower_hp"))


# --------------------------------------------------------------------------- #
# Comparaison
# --------------------------------------------------------------------------- #
def comparison_tab(metrics: pd.DataFrame) -> None:
    st.subheader("🏁 Comparaison des modèles (jeu de test)")
    st.dataframe(metrics.style.format("{:.3f}"), use_container_width=True)
    st.bar_chart(metrics["R2_log"])
    st.caption("R² sur l'échelle log : plus c'est haut, mieux c'est.")


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("🚗 Estimation du prix des voitures")
    st.caption("Projet ML / Deep Learning — **MINGUEZ Satya** · baseline ML · MLP · FT-Transformer")

    if not persistence.all_artifacts_exist():
        st.error(
            "⚠️ Modèles non trouvés dans `models/`.\n\n"
            "Exécutez d'abord le notebook `notebooks/projet_voitures.ipynb` "
            "(il entraîne les modèles puis les sauvegarde)."
        )
        st.stop()

    clean = load_clean_data()
    ml, mlp, mlp_pre, ft, encoder, meta, metrics = load_models()

    tab1, tab2, tab3 = st.tabs(["🎯 Prédiction", "📊 Exploration", "🏁 Comparaison"])
    with tab1:
        prediction_tab(meta, ml, mlp, mlp_pre, ft, encoder)
    with tab2:
        eda_tab(clean)
    with tab3:
        comparison_tab(metrics)


if __name__ == "__main__":
    main()
