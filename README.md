# 🚗 Prédiction du prix des voitures — Machine Learning & Deep Learning

> **Auteur : MINGUEZ Satya**
> Projet d'ingénierie IA / Data Science de bout en bout (ML classique → Deep
> Learning fondamental → Deep Learning avancé → déploiement).

---

## 1. Présentation

À partir d'un jeu de données de ~1 200 voitures (caractéristiques techniques),
on construit une chaîne complète pour **estimer le prix d'un véhicule** (régression) :

1. **Data engineering** : nettoyage robuste d'un CSV très bruité.
2. **Baseline ML** : régression linéaire **régularisée** (Ridge / Lasso / ElasticNet).
3. **Deep Learning fondamental** : un **MLP** (justifié pour le tabulaire) optimisé.
4. **Deep Learning avancé** : un **FT-Transformer** (état de l'art tabulaire).
5. **Déploiement** : un **dashboard Streamlit** interactif.

Le tout est **100 % modulaire** : toute la logique métier vit dans `src/`, le
notebook ne fait qu'**orchestrer** ces modules.

---

## 2. Jeu de données — ⚠️ non versionné

* **Source** : [Cars Datasets 2025 — Kaggle](https://www.kaggle.com/datasets/ayushparwal2026/cars-dataset)
* **Conformément aux consignes, le dataset n'est PAS inclus dans le dépôt Git**
  (cf. [`.gitignore`](.gitignore)).

**Pour exécuter le projet**, téléchargez le CSV depuis Kaggle et placez-le dans :

```
data/raw/Cars Datasets 2025.csv
```

Le dataset comporte 11 colonnes texte à parser (prix avec `$` et fourchettes,
puissance `70-85 hp`, colonne mixte `cc / kWh`, libellés de carburant
incohérents…). La cible est `Cars Prices`, fortement asymétrique
(de 4 000 \$ à 18 M\$) → modélisée en `log1p`.

---

## 3. Structure du projet

```
ProjetDeepLearning/
├── README.md                  ← ce fichier
├── requirements.txt           ← dépendances (reproductibilité)
├── .gitignore                 ← exclut data/ et models/
├── data/raw/                  ← (dataset à déposer ici, non versionné)
├── src/                       ← CODE MÉTIER MODULAIRE
│   ├── config.py              ← chemins, graines, schéma des features
│   ├── data_loading.py        ← chargement du CSV
│   ├── preprocessing.py       ← parsing & nettoyage (fonctions pures testées)
│   ├── features.py            ← pipelines sklearn + encodeur Transformer
│   ├── eda.py                 ← visualisations + détection d'anomalies
│   ├── ml_models.py           ← Ridge / Lasso / ElasticNet
│   ├── evaluation.py          ← métriques, biais/variance, learning curves
│   ├── dl_models.py           ← architecture MLP (Keras)
│   ├── transformer_model.py   ← FT-Transformer (Keras, couches custom)
│   ├── training.py            ← callbacks, recherche d'hyperparamètres
│   └── persistence.py         ← sauvegarde/chargement des artefacts
├── notebooks/
│   └── projet_voitures.ipynb  ← NOTEBOOK PRINCIPAL (orchestration, jalons 1-8)
├── app/
│   └── streamlit_app.py       ← DASHBOARD interactif
├── tests/
│   └── test_preprocessing.py  ← tests unitaires (CI, sans dataset)
├── models/                    ← artefacts entraînés (régénérés, non versionnés)
└── .github/workflows/ci.yml   ← intégration continue
```

---

## 4. Installation (reproductibilité)

```bash
# 1. (optionnel) environnement virtuel
python -m venv .venv
# Windows :  .venv\Scripts\activate     |  Linux/Mac :  source .venv/bin/activate

# 2. dépendances
pip install -r requirements.txt
```

> Testé avec **Python 3.13**, TensorFlow ≥ 2.18 (Keras 3), scikit-learn ≥ 1.5.

---

## 5. Utilisation

```bash
# 1) Déposer le dataset dans data/raw/ (cf. §2)

# 2) Exécuter le notebook (entraîne TOUS les modèles puis les sauvegarde dans models/)
jupyter notebook notebooks/projet_voitures.ipynb
#   ... ou en ligne de commande :
python -c "import nbformat;from nbclient import NotebookClient as C;\
nb=nbformat.read('notebooks/projet_voitures.ipynb',4);\
C(nb,kernel_name='python3',resources={'metadata':{'path':'notebooks/'}}).execute();\
nbformat.write(nb,'notebooks/projet_voitures.ipynb')"

# 3) Lancer le dashboard (recharge les modèles entraînés)
streamlit run app/streamlit_app.py

# 4) Lancer les tests
pytest tests/ -v
```

---

## 6. Démarche & résultats

### Partie 1 — Data Science & Baseline ML
* **EDA** : rapport de parsing, valeurs manquantes (< 0,5 %), distributions,
  corrélations de Spearman, prix par marque/moteur, **détection d'anomalies**
  (les extrêmes — Bugatti 18 M\$, couple Hummer EV — sont **réels**, conservés).
* **Séparation cylindrée / batterie** : la colonne `CC/Battery Capacity` mélange
  cc (thermique) et kWh (électrique) → scindée en deux features (`0` = absence).
* **ML régularisé** : Ridge / Lasso / ElasticNet, `alpha` choisi par **CV 5-fold**.
  Le **Lasso** annule une partie des coefficients (**sélection de variables**).
* **Biais/Variance** : écart train/test très faible → **pas de sur-apprentissage** ;
  léger biais résiduel du modèle linéaire → motive le Deep Learning.

### Partie 2 — Deep Learning fondamental
* **Architecture MLP** justifiée : données **tabulaires** (ni spatialité → CNN,
  ni séquence → RNN).
* **Optimisation** : recherche d'hyperparamètres + comparaison d'optimiseurs
  (**Adam** retenu). Stratégie anti-gradient : **init He**, **ReLU**,
  **standardisation des entrées**, EarlyStopping + ReduceLROnPlateau.
* **Découverte expérimentale** : la **BatchNorm dégrade** les performances sur
  des entrées tabulaires creuses (one-hot) → désactivée (preuve dans le notebook).

### Partie 3 — Deep Learning avancé
* **FT-Transformer** (Gorishniy et al., 2021) : chaque feature devient un *token*,
  l'**auto-attention** modélise explicitement les **interactions** entre features,
  un token **[CLS]** agrège pour la régression. **LayerNorm** (adaptée au tabulaire).

### 📊 Comparaison finale (jeu de test)

<!-- RESULTS_TABLE -->
| Modèle | R²_log ↑ | R²_usd ↑ | RMSE (USD) ↓ | MAE (USD) ↓ | MAPE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FT-Transformer** (DL avancé) | **0,916** | 0,790 | 152 907 | 38 857 | **20,3 %** |
| Régression linéaire / OLS (ML) | 0,901 | **0,919** | **94 853** | **28 744** | 22,1 % |
| MLP (DL fondamental) | 0,881 | 0,854 | 127 543 | 35 373 | 23,1 % |

*(Valeurs sur le jeu de test, issues de `models/model_comparison.csv`. Triées
par `R2_log`. Le **FT-Transformer** obtient le meilleur `R2_log` et la meilleure
**MAPE** — meilleure précision **relative** ; la régression linéaire domine sur
les métriques en **dollars**, plus sensibles aux quelques hypercars extrêmes.)*
<!-- /RESULTS_TABLE -->

* `R2_log` : qualité sur l'échelle d'apprentissage (log), métrique de référence.
* `RMSE_usd` / `MAE_usd` / `MAPE` : erreurs en dollars (interprétation métier).

**Analyse critique (ML vs DL).** Sur ce jeu **petit** (~970 exemples
d'entraînement), une régression linéaire bien régularisée est une **baseline
très solide** et quasi instantanée. Le MLP atteint un niveau comparable en
capturant des non-linéarités. Le **FT-Transformer** tire le meilleur parti des
**interactions** et des **embeddings** de catégories, au prix d'un temps
d'entraînement supérieur. Le choix d'un modèle relève donc d'un compromis
**performance / coût de calcul / interprétabilité**.

---

## 7. 🤖 Transparence IA

Ce projet a été développé **avec l'aide d'un assistant IA**, dans une démarche
de *pair-programming* assumée et documentée.

* **Outil utilisé** : **Claude (Anthropic)** via l'interface *Claude Code*.
* **Usages concrets** :
  * échafaudage de l'architecture du projet (organisation `src/`, notebook, app) ;
  * écriture des fonctions de parsing/nettoyage et des modèles (ML, MLP,
    FT-Transformer) ;
  * aide au **débogage** et à l'**analyse** (p. ex. mise en évidence du fait que
    la BatchNorm dégradait le MLP sur des entrées one-hot creuses) ;
  * rédaction de la documentation (docstrings, README) et des tests.
* **Validation humaine** : chaque brique a été **exécutée et vérifiée** — tests
  unitaires (`pytest`), exécution complète du notebook (sorties réelles),
  contrôle de cohérence des métriques et des coefficients (sémantique métier).
  Les choix de modélisation et l'interprétation des résultats relèvent de l'auteur.

### Limites rencontrées
* **Taille du dataset** (~1 200 lignes) : limite le gain potentiel du Deep
  Learning ; risque de variance sur les estimations.
* **Hétérogénéité des prix** (4 k\$ → 18 M\$) : forte asymétrie traitée par la
  cible log, mais le R² en dollars reste dominé par quelques hypercars.
* **Données déclaratives Kaggle** : quelques incohérences d'unités (cc vs kWh,
  couple « à la roue ») nécessitant des hypothèses de nettoyage explicites.
* **TensorFlow sur Windows/Python 3.13** : environnement récent ; entraînement
  **CPU** uniquement (suffisant vu la taille des données).
* **Pas de réglage exhaustif** des hyperparamètres DL (recherche volontairement
  légère pour rester reproductible en quelques minutes).

---

## 8. Labels Git

Le découpage du travail suit les **labels** demandés par le sujet, matérialisés
par des **tags Git** posés sur les commits correspondants :

| Partie 1 | Partie 2 |
|---|---|
| `data`, `eda`, `ml`, `eval-ml` | `dl`, `opti-dl`, `eval-dl` |

```bash
git tag            # liste les labels/jalons
git log --oneline --decorate
```

---

## 9. CI/CD (bonus)

[![CI](https://github.com/Satyaminguez/DeepLearningM2/actions/workflows/ci.yml/badge.svg)](https://github.com/Satyaminguez/DeepLearningM2/actions)

Le workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) exécute les
**tests unitaires** (parsing/nettoyage) à chaque *push* / *pull request*, sur
Python 3.11 et 3.12. Ces tests ne dépendent ni du dataset ni de TensorFlow :
la CI est rapide et reproductible.

> Dépôt : <https://github.com/Satyaminguez/DeepLearningM2>
