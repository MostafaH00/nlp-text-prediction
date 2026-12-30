"""Measure prediction quality and tune multilabel decisions on validation data."""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, precision_recall_fscore_support

from prediction import arrondir_notes
from preprocessing import PUBMED_CATEGORIES, PUBMED_LABELS

if TYPE_CHECKING:
    from tensorflow import keras


def meilleure_mae(mae: pd.DataFrame) -> tuple[str, str, float]:
    """Retrouver le modèle, la représentation et le minimum d'un tableau de MAE."""
    modele, methode = mae.stack().idxmin()
    return modele, methode, mae.loc[modele, methode]


def scores_pubmed(cibles: pd.DataFrame, predictions: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Calculer le F1 macro et contrôler sa cohérence avec les 14 scores individuels."""
    assert tuple(cibles.columns) == PUBMED_LABELS and cibles.shape == predictions.shape
    precision, rappel, f1, effectifs = precision_recall_fscore_support(
        cibles, predictions, average=None, zero_division=0
    )
    macro = f1_score(cibles, predictions, average="macro", zero_division=0)
    np.testing.assert_allclose(macro, f1.mean())
    tableau = pd.DataFrame(
        {
            "Category": [PUBMED_CATEGORIES[code] for code in cibles.columns],
            "Actual positives": effectifs,
            "Predicted positives": predictions.sum(axis=0),
            "Precision": precision,
            "Recall": rappel,
            "F1": f1,
        },
        index=cibles.columns,
    )
    return macro, tableau


def optimiser_seuils_pubmed(
    y_val: pd.DataFrame,
    probas_val: np.ndarray,
) -> tuple[pd.Series, pd.DataFrame]:
    """Maximiser séparément chaque F1 sur la grille de validation."""
    if tuple(y_val.columns) != PUBMED_LABELS or probas_val.shape != y_val.shape:
        raise ValueError("Vérifier la forme et l'ordre des catégories de validation.")
    if not np.all((probas_val >= 0) & (probas_val <= 1)):
        raise ValueError("Probabilités de validation invalides.")
    grille = pd.Index(range(5, 100, 5), name="Threshold") / 100
    scores = pd.DataFrame(
        [
            f1_score(y_val, probas_val > float(seuil), average=None, zero_division=0)
            for seuil in grille
        ],
        index=grille,
        columns=PUBMED_LABELS,
    )
    # En cas d'égalité, privilégier la proximité de 0,50, puis le plus petit seuil.
    ordre = sorted(grille, key=lambda s: (abs(round(100 * s) - 50), s))
    seuils = scores.loc[ordre].idxmax().rename("Threshold")
    return seuils, scores


def exemples_predictions_pubmed(
    resumes: pd.Series,
    cibles: pd.DataFrame,
    predictions: np.ndarray,
    n: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Associer les sorties du réseau aux résumés de test par leur indice initial."""
    pred = pd.DataFrame(predictions, index=cibles.index, columns=cibles.columns)
    lignes = []
    for indice, ligne in cibles.sample(n=n, random_state=random_state).iterrows():
        vrais = ligne.eq(1)
        retenus = pred.loc[indice].eq(1)
        lignes.append(
            {
                "Article": indice,
                "Excerpt": resumes.loc[indice][:110],
                "Actual": ", ".join(cibles.columns[vrais]) or "—",
                "Predicted": ", ".join(cibles.columns[retenus]) or "—",
                "Missed": ", ".join(cibles.columns[vrais & ~retenus]) or "—",
                "Extra": ", ".join(cibles.columns[retenus & ~vrais]) or "—",
            }
        )
    return pd.DataFrame(lignes).set_index("Article")


def evaluer_lstm_yelp(
    modele: keras.Model,
    sequences: np.ndarray,
    notes: pd.Series,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Mesurer la prédiction seule et comparer les deux règles de notation."""
    debut = perf_counter()
    predictions = modele.predict(sequences, batch_size=batch_size, verbose=0).ravel()
    duree = perf_counter() - debut
    reelles = np.asarray(notes)
    assert predictions.shape == reelles.shape and np.isfinite(predictions).all()
    arrondies = arrondir_notes(predictions).astype(int)
    return (
        predictions,
        arrondies,
        mean_absolute_error(reelles, predictions),
        mean_absolute_error(reelles, arrondies),
        duree,
    )


def exemples_lstm_yelp(
    textes: pd.Series,
    notes: pd.Series,
    predictions: np.ndarray,
    arrondies: np.ndarray,
    random_state: int = 42,
    *,
    extrait: str = "Excerpt",
    erreur: str = "Absolute error",
) -> pd.DataFrame:
    """Tirer les mêmes deux avis par note pour chaque LSTM."""
    assert textes.index.equals(notes.index)
    comparaison = pd.DataFrame(
        {
            extrait: textes.str.slice(0, 120),
            "Actual rating": notes.to_numpy(),
            "Raw prediction": predictions,
            "Rounded rating": arrondies,
            erreur: np.abs(notes.to_numpy() - arrondies),
        },
        index=notes.index,
    )
    exemples = comparaison.groupby("Actual rating").sample(n=2, random_state=random_state)
    return exemples.sort_values("Actual rating")


def comparer_mae(score: float, reference: float, nom: str) -> str:
    """Compare two MAEs at the precision of the published scores."""
    ecart = round(round(score, 4) - round(reference, 4), 4)
    if ecart == 0:
        return f"MAE matches {nom} to four decimal places."
    sens = "lower" if ecart < 0 else "higher"
    return f"MAE is {abs(ecart):.4f} stars {sens} than {nom}."


def compare_results(results: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Aligner les scores et les temps par modèle, quel que soit leur classement."""
    return pd.concat(
        {name: frame.set_index("Model", verify_integrity=True) for name, frame in results.items()},
        axis=1,
    )
