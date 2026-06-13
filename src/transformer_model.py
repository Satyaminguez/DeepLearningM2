"""FT-Transformer : un Transformer pour données tabulaires (Jalon 8, état de l'art).

Référence : Gorishniy et al., *"Revisiting Deep Learning Models for Tabular
Data"* (NeurIPS 2021). L'idée clé est de transformer **chaque caractéristique**
(numérique ou catégorielle) en un *token* vectoriel, puis de laisser des
couches d'auto-attention modéliser explicitement les **interactions entre
features** — ce qu'un MLP ne capture qu'implicitement.

Besoin technique justifié ici :
* données hétérogènes (numériques + catégorielles à cardinalité variable) ;
* le prix dépend d'interactions fortes (p. ex. marque × puissance × type de
  moteur) que l'attention apprend de façon ciblée ;
* un token [CLS] agrège l'information de tous les tokens pour la régression.

Implémentation Keras (couches personnalisées) :
1. ``NumericalFeatureTokenizer`` : chaque scalaire -> vecteur de dimension d.
2. ``CategoricalEmbedding`` : une *embedding* apprise par modalité.
3. ``CLSToken`` : token agrégateur ajouté en tête de séquence.
4. Blocs Transformer *pre-norm* (LayerNorm -> MultiHeadAttention/FFN -> résidu).
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402


# --------------------------------------------------------------------------- #
# Couches personnalisées
# --------------------------------------------------------------------------- #
class NumericalFeatureTokenizer(keras.layers.Layer):
    """Transforme un vecteur de n scalaires en n tokens de dimension ``d_model``.

    Chaque feature j possède son propre vecteur de poids ``W[j]`` et biais
    ``b[j]`` : ``token_j = x_j · W[j] + b[j]``.
    """

    def __init__(self, n_features: int, d_model: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_features = n_features
        self.d_model = d_model

    def build(self, input_shape) -> None:
        self.weight = self.add_weight(
            name="weight",
            shape=(self.n_features, self.d_model),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.n_features, self.d_model),
            initializer="zeros",
            trainable=True,
        )

    def call(self, x):  # x: (B, n_features)
        x = tf.expand_dims(x, axis=-1)  # (B, n, 1)
        return x * self.weight + self.bias  # (B, n, d_model)


class CategoricalEmbedding(keras.layers.Layer):
    """Empile une *embedding* apprise par variable catégorielle.

    Sortie : ``(B, n_cat, d_model)``. Chaque colonne possède sa propre table
    d'embedding dimensionnée par sa cardinalité (indice 0 = modalité inconnue).
    """

    def __init__(self, cardinalities: list[int], d_model: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.cardinalities = list(cardinalities)
        self.d_model = d_model
        self.embeddings = [
            keras.layers.Embedding(card, d_model, name=f"emb_{i}")
            for i, card in enumerate(self.cardinalities)
        ]

    def call(self, x):  # x: (B, n_cat) entiers
        tokens = [emb(x[:, i]) for i, emb in enumerate(self.embeddings)]
        return tf.stack(tokens, axis=1)  # (B, n_cat, d_model)


class CLSToken(keras.layers.Layer):
    """Ajoute un token [CLS] apprenable en tête de la séquence de tokens."""

    def __init__(self, d_model: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.d_model = d_model

    def build(self, input_shape) -> None:
        self.cls = self.add_weight(
            name="cls",
            shape=(1, 1, self.d_model),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, x):  # x: (B, T, d_model)
        batch = tf.shape(x)[0]
        cls = tf.tile(self.cls, [batch, 1, 1])  # (B, 1, d_model)
        return tf.concat([cls, x], axis=1)  # (B, T+1, d_model)


def _transformer_block(
    x, d_model: int, n_heads: int, ff_dim: int, dropout: float, idx: int
):
    """Bloc Transformer *pre-norm* : LN -> MHA -> résidu -> LN -> FFN -> résidu."""
    h = keras.layers.LayerNormalization(epsilon=1e-6, name=f"ln_attn_{idx}")(x)
    attn = keras.layers.MultiHeadAttention(
        num_heads=n_heads,
        key_dim=max(d_model // n_heads, 1),
        dropout=dropout,
        name=f"mha_{idx}",
    )(h, h)
    x = keras.layers.Add(name=f"res_attn_{idx}")([x, attn])

    h = keras.layers.LayerNormalization(epsilon=1e-6, name=f"ln_ffn_{idx}")(x)
    h = keras.layers.Dense(ff_dim, activation="gelu", name=f"ffn1_{idx}")(h)
    h = keras.layers.Dropout(dropout, name=f"drop_ffn_{idx}")(h)
    h = keras.layers.Dense(d_model, name=f"ffn2_{idx}")(h)
    return keras.layers.Add(name=f"res_ffn_{idx}")([x, h])


def build_ft_transformer(
    n_numeric: int,
    cat_cardinalities: list[int],
    d_model: int = 32,
    n_heads: int = 4,
    n_blocks: int = 2,
    ff_dim: int = 64,
    dropout: float = 0.1,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Assemble et compile le FT-Transformer pour la régression du prix.

    Entrées du modèle : ``[numeric (B, n_numeric), categorical (B, n_cat)]``.
    Sortie : prix en log (scalaire).
    """
    num_in = keras.Input(shape=(n_numeric,), name="numeric")
    cat_in = keras.Input(shape=(len(cat_cardinalities),), dtype="int64", name="categorical")

    num_tokens = NumericalFeatureTokenizer(n_numeric, d_model, name="num_tokenizer")(num_in)
    cat_tokens = CategoricalEmbedding(cat_cardinalities, d_model, name="cat_embedding")(cat_in)

    tokens = keras.layers.Concatenate(axis=1, name="tokens")([num_tokens, cat_tokens])
    tokens = CLSToken(d_model, name="cls")(tokens)

    for i in range(n_blocks):
        tokens = _transformer_block(tokens, d_model, n_heads, ff_dim, dropout, i)

    # Représentation du token [CLS] (position 0) -> tête de régression.
    cls_repr = keras.layers.Lambda(lambda t: t[:, 0], name="take_cls")(tokens)
    h = keras.layers.LayerNormalization(epsilon=1e-6, name="ln_head")(cls_repr)
    h = keras.layers.Dense(ff_dim, activation="relu", name="head_hidden")(h)
    out = keras.layers.Dense(1, name="price_log")(h)

    model = keras.Model(inputs=[num_in, cat_in], outputs=out, name="FT_Transformer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model
