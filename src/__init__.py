"""Code métier du projet de prédiction du prix des voitures.

Tous les traitements (chargement, nettoyage, EDA, modèles ML/DL, évaluation)
sont implémentés ici sous forme de modules importables depuis le notebook
et le dashboard Streamlit. Aucun calcul lourd n'est défini dans le notebook
lui-même : il se contente d'orchestrer ces fonctions.
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "MINGUEZ Satya"
