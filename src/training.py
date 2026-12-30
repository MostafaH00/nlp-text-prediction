"""Construct estimators and train models with reproducible settings."""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn import config_context
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from embeddings import average_embeddings, matrice_embedding
from prediction import arrondir_notes
from preprocessing import PUBMED_LABELS, preprocess

if TYPE_CHECKING:
    from gensim.models import KeyedVectors
    from tensorflow import keras


def get_models(random_state: int = 42) -> dict[str, RegressorMixin]:
    """Créer trois régresseurs neufs pour chaque représentation du texte."""
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=20, max_features=0.30, random_state=random_state, n_jobs=4
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(32, 16),
            max_iter=300,
            early_stopping=True,
            random_state=random_state,
        ),
        "KNN": KNeighborsRegressor(n_neighbors=5, metric="cosine", algorithm="brute", n_jobs=1),
    }


def run_models(
    X_train: spmatrix | np.ndarray,
    X_test: spmatrix | np.ndarray,
    y_train: pd.Series | pd.DataFrame,
    y_test: pd.Series | pd.DataFrame,
    random_state: int = 42,
    *,
    model_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Comparer les modèles sur des matrices numériques déjà vectorisées.

    Les durées en secondes couvrent fit et predict séparément, sur la totalité
    de leurs ensembles respectifs. Le calcul de la MAE est exclu des mesures.
    """
    models = get_models(random_state)
    if model_names is not None:
        models = {name: models[name] for name in model_names}
    results = []
    for name, model in models.items():
        print(f"{name} — fitting…", flush=True)
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start

        print(f"{name} — predicting…", flush=True)
        # Limiter la taille des blocs de distances calculés par KNN.
        with config_context(working_memory=32):
            start = perf_counter()
            predictions = model.predict(X_test)
            predict_seconds = perf_counter() - start

        notes_arrondies = arrondir_notes(predictions)
        mae = mean_absolute_error(y_test, notes_arrondies)
        print(
            f"{name} | MAE {mae:.4f} | training {fit_seconds:.2f} s | "
            f"prediction {predict_seconds:.2f} s",
            flush=True,
        )
        results.append(
            {
                "Model": name,
                "MAE": mae,
                "Training (s)": fit_seconds,
                "Prediction (s)": predict_seconds,
            }
        )

    return pd.DataFrame(results).sort_values("MAE", ignore_index=True)


def _couches_lstm(
    poids: np.ndarray,
    longueur: int,
    unites: int,
    dropout: float,
) -> list[keras.KerasTensor | keras.layers.Layer]:
    """Construire les couches communes aux modèles Yelp et PubMed."""
    from tensorflow import keras

    embedding = keras.layers.Embedding(
        input_dim=len(poids),
        output_dim=poids.shape[1],
        weights=[poids],
        mask_zero=True,
        trainable=False,
        name="embedding",
    )
    lstm = keras.layers.LSTM(unites, dropout=dropout, name="lstm")
    # Keras 3.16 désactive ce drapeau malgré la gestion du masque par RNN.
    lstm.supports_masking = True
    return [keras.Input(shape=(longueur,), dtype="int32"), embedding, lstm]


def construire_lstm_yelp(
    vecteurs: KeyedVectors,
    longueur: int = 50,
    random_state: int = 42,
) -> keras.Model:
    """Créer le régresseur Yelp avec des vecteurs fixes de dimension variable."""
    from tensorflow import keras

    keras.utils.set_random_seed(random_state)
    modele = keras.Sequential(
        [
            *_couches_lstm(matrice_embedding(vecteurs), longueur, 100, 0.2),
            keras.layers.Dense(1, name="dense"),
        ]
    )
    modele.compile(optimizer="adam", loss="mean_absolute_error")
    return modele


def construire_lstm_pubmed(
    poids: np.ndarray,
    longueur: int,
    *,
    unites: int = 100,
    dropout: float = 0.2,
    seuil: float = 0.5,
    random_state: int = 42,
) -> keras.Model:
    """Prédire les catégories PubMed dans l'ordre de PUBMED_LABELS."""
    from tensorflow import keras

    keras.utils.set_random_seed(random_state)
    modele = keras.Sequential(
        [
            *_couches_lstm(poids, longueur, unites, dropout),
            keras.layers.Dense(len(PUBMED_LABELS), activation="sigmoid", name="categories"),
        ],
        name="lstm_pubmed",
    )
    modele.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[keras.metrics.F1Score(average="macro", threshold=seuil, name="f1_macro")],
    )
    return modele


def entrainer_lstm(
    modele: keras.Model,
    seq_fit: np.ndarray,
    y_fit: pd.Series | pd.DataFrame,
    seq_val: np.ndarray,
    y_val: pd.Series | pd.DataFrame,
    *,
    epochs: int,
    batch_size: int,
    patience: int,
    monitor: str,
    mode: str,
) -> tuple[keras.callbacks.History, float]:
    """Chronométrer fit en restaurant les poids de la meilleure époque de validation."""
    from tensorflow import keras

    arret = keras.callbacks.EarlyStopping(
        monitor=monitor, mode=mode, patience=patience, restore_best_weights=True
    )
    debut = perf_counter()
    historique = modele.fit(
        seq_fit,
        y_fit.to_numpy(dtype="float32"),
        validation_data=(seq_val, y_val.to_numpy(dtype="float32")),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[arret],
        verbose=2,
    )
    return historique, perf_counter() - debut


def entrainer_lstm_yelp(
    modele: keras.Model,
    seq_fit: np.ndarray,
    y_fit: pd.Series | pd.DataFrame,
    seq_val: np.ndarray,
    y_val: pd.Series | pd.DataFrame,
    *,
    epochs: int,
    batch_size: int,
    patience: int,
) -> tuple[keras.callbacks.History, float]:
    """Pour Yelp, retenir la MAE de validation minimale."""
    return entrainer_lstm(
        modele,
        seq_fit,
        y_fit,
        seq_val,
        y_val,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        monitor="val_loss",
        mode="min",
    )


def build_yelp_pipeline(wv: KeyedVectors, random_state: int = 42) -> Pipeline:
    """Prédire les notes depuis les textes bruts avec les vecteurs Yelp déjà appris."""
    # L'indice de colonne de chaque mot correspond à sa ligne dans wv.vectors.
    counts = CountVectorizer(
        analyzer=preprocess, vocabulary=wv.key_to_index.copy(), dtype=np.float32
    )
    average = FunctionTransformer(
        average_embeddings, kw_args={"vectors": wv.vectors}, validate=False
    )
    return Pipeline(
        [
            ("comptage", counts),
            ("moyenne_word2vec", average),
            ("mlp", get_models(random_state)["MLP"]),
        ]
    )
