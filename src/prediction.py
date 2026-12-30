"""Load trained models, preserve padding masks and apply decision rules."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from preprocessing import PUBMED_LABELS

if TYPE_CHECKING:
    from tensorflow import keras


def arrondir_notes(predictions: np.ndarray) -> np.ndarray:
    """Arrondir à l'entier pair en cas d'égalité, puis borner entre 1 et 5."""
    return np.clip(np.round(predictions), 1, 5)


def verifier_masque_lstm(modele: keras.Model, sequences: np.ndarray) -> None:
    """Comparer la sortie du LSTM pour les mêmes mots avec et sans padding."""
    exemple = next((ligne for ligne in sequences if ligne.any()), None)
    if exemple is None:
        raise ValueError("Aucun mot du corpus ne possède de vecteur.")
    court = exemple[exemple != 0][:5].reshape(1, -1)
    complet = np.pad(court, ((0, 0), (0, sequences.shape[1] - court.shape[1])))
    embedding = modele.get_layer("embedding")
    lstm = modele.get_layer("lstm")
    np.testing.assert_allclose(
        lstm(embedding(complet), training=False).numpy(),
        lstm(embedding(court), training=False).numpy(),
        rtol=1e-5,
        atol=1e-6,
        err_msg="Le padding modifie la sortie du LSTM.",
    )


def _load_lstm(chemin: str | Path, outputs: int) -> keras.Model:
    """Recharger le LSTM pour l'inférence et contrôler le masque après désérialisation."""
    import warnings

    from tensorflow import keras

    # Keras 3.16 réinitialise supports_masking pendant la reconstruction du LSTM.
    # Seul cet avertissement de reconstruction est filtré, pendant load_model.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module=r"keras\.src\.layers\.layer$",
            message=r"Layer 'lstm' \(of type LSTM\) was passed an input with a mask "
            r"attached to it\. However, this layer does not support masking.*",
        )
        modele = keras.models.load_model(chemin, compile=False)
    if not modele.get_layer("embedding").mask_zero or modele.output_shape[-1] != outputs:
        raise ValueError("Unexpected LSTM mask or output size.")
    modele.get_layer("lstm").supports_masking = True
    exemple = np.zeros((1, modele.input_shape[1]), dtype=np.int32)
    exemple[0, :3] = [1, 2, 3]
    verifier_masque_lstm(modele, exemple)
    return modele


def _save_lstm(modele: keras.Model, chemin: str | Path, controle: np.ndarray, outputs: int) -> None:
    """Sauvegarder le réseau entraîné et comparer les sorties après relecture."""
    if modele.output_shape[-1] != outputs:
        raise ValueError("Unexpected LSTM output width.")
    if getattr(modele, "optimizer", None) is None or int(modele.optimizer.iterations.numpy()) == 0:
        raise ValueError("Le réseau courant n'a pas été entraîné. Sauvegarde annulée.")
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    modele.save(chemin)
    recharge = _load_lstm(chemin, outputs)
    np.testing.assert_allclose(
        recharge(controle, training=False).numpy(),
        modele(controle, training=False).numpy(),
        rtol=1e-5,
        atol=1e-6,
    )


def predire_pubmed(
    modele: keras.Model,
    sequences: np.ndarray,
    *,
    seuil: float | np.ndarray = 0.5,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Appliquer le même seuil strict que le F1 macro de Keras."""
    debut = perf_counter()
    probabilites = modele.predict(sequences, batch_size=batch_size, verbose=0)
    duree = perf_counter() - debut
    assert probabilites.shape == (len(sequences), len(PUBMED_LABELS))
    assert np.isfinite(probabilites).all() and ((0 <= probabilites) & (probabilites <= 1)).all()
    return probabilites, (probabilites > seuil).astype(np.int8), duree


def sauvegarder_seuils_pubmed(seuils: pd.Series, chemin: str | Path) -> np.ndarray:
    """Enregistrer les seuils par code de catégorie et vérifier la relecture."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    valeurs = seuils.loc[list(PUBMED_LABELS)].astype(float)
    if not valeurs.between(0, 1).all():
        raise ValueError("Les seuils doivent être compris entre 0 et 1.")
    chemin.write_text(json.dumps(valeurs.to_dict(), indent=2), encoding="utf-8")
    relus = charger_seuils_pubmed(chemin)
    np.testing.assert_array_equal(relus, valeurs.to_numpy(dtype=np.float32))
    return relus


def charger_seuils_pubmed(chemin: str | Path) -> np.ndarray:
    """Restituer les seuils dans l'ordre des sorties du réseau, même si le JSON est trié."""
    valeurs = json.loads(Path(chemin).read_text(encoding="utf-8"))
    if set(valeurs) != set(PUBMED_LABELS):
        raise ValueError("Les 14 catégories PubMed sont attendues.")
    seuils = np.array([valeurs[code] for code in PUBMED_LABELS], dtype=np.float32)
    if seuils.shape != (14,) or not np.all((seuils >= 0) & (seuils <= 1)):
        raise ValueError("Seuils PubMed invalides.")
    return seuils


def charger_lstm_pubmed(chemin: str | Path) -> keras.Model:
    """Load a 14-output PubMed classifier for inference."""
    return _load_lstm(chemin, len(PUBMED_LABELS))


def load_yelp_lstm(path: str | Path) -> keras.Model:
    """Load a single-output rating model with its original frozen embeddings."""
    return _load_lstm(path, 1)


def sauvegarder_lstm_pubmed(modele: keras.Model, chemin: str | Path, controle: np.ndarray) -> None:
    """Save the trained PubMed classifier and verify the restored predictions."""
    _save_lstm(modele, chemin, controle, len(PUBMED_LABELS))


def save_yelp_lstm(model: keras.Model, path: str | Path, sample: np.ndarray) -> None:
    """Save the trained rating regressor and verify it on validation inputs."""
    _save_lstm(model, path, sample, 1)
