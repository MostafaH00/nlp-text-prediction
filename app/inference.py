"""Read local artifacts only. Never fit a model or download vectors from the app."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from embeddings import preparer_sequences_lstm
from prediction import arrondir_notes, charger_lstm_pubmed, charger_seuils_pubmed, load_yelp_lstm
from preprocessing import PUBMED_CATEGORIES, PUBMED_LABELS, preprocess, preprocess_pubmed

MODELS = ROOT / "models"
FILES = {
    "MLP": ("pipeline_yelp.joblib",),
    "LSTM": ("lstm_yelp.keras", "Word2vec_entraine.h5"),
    "PubMed": ("lstm_pubmed.keras", "word2vec_pubmed.model", "seuils_pubmed.json"),
}


def revision(kind: str) -> tuple[tuple[int, int], ...]:
    """Invalidate cached models when a notebook replaces an artifact."""
    stats = [(MODELS / filename).stat() for filename in FILES[kind]]
    return tuple((item.st_mtime_ns, item.st_size) for item in stats)


def load(kind: str) -> tuple:
    """Load a trusted local pipeline or validate the network's index-to-vector mapping."""
    paths = [MODELS / name for name in FILES[kind]]
    if kind == "MLP":
        import joblib

        return (joblib.load(paths[0]),)

    from gensim.models import Word2Vec

    model = load_yelp_lstm(paths[0]) if kind == "LSTM" else charger_lstm_pubmed(paths[0])
    vectors = Word2Vec.load(str(paths[1])).wv
    frozen = model.get_layer("embedding").get_weights()[0]
    if not np.array_equal(frozen[1:], vectors.vectors):
        raise ValueError(
            "The vocabulary and network come from different runs. Finish the notebook first."
        )
    thresholds = charger_seuils_pubmed(paths[2]) if kind == "PubMed" else None
    return model, vectors, thresholds


def sequence(text: str, bundle: tuple, medical: bool) -> tuple[np.ndarray, int, int]:
    """Apply the exact notebook tokenizer, truncation direction and padding."""
    model, vectors, _ = bundle
    tokens = preprocess_pubmed(text) if medical else preprocess(text)
    count = sum(token in vectors for token in tokens)
    if not count:
        raise ValueError("No recognized words. Try a longer text in English.")
    matrix, _ = preparer_sequences_lstm(pd.Series([tokens]), vectors, model.input_shape[1])
    output = model(matrix, training=False).numpy()[0]
    if not np.isfinite(output).all():
        raise ValueError("The network produced an invalid score.")
    return output, count, len(tokens)


def rating(text: str, bundle: tuple) -> tuple[int, float, int, int]:
    """Use the benchmark rounding rule and retain the original regression output."""
    if len(bundle) == 1:
        (pipeline,) = bundle
        counts = pipeline.named_steps["comptage"].transform([text])
        if not counts.nnz:
            raise ValueError("No recognized words. Try a longer review in English.")
        known, total = int(counts.sum()), len(preprocess(text))
        score = pipeline.predict([text])[0]
    else:
        output, known, total = sequence(text, bundle, medical=False)
        score = output[0]
    if not np.isfinite(score):
        raise ValueError("The model produced an invalid score.")
    return int(arrondir_notes(np.asarray([score]))[0]), float(score), known, total


def classify(text: str, bundle: tuple, tuned: bool) -> pd.DataFrame:
    """Apply the strict decision rule before rounding any displayed probability."""
    probabilities, _, _ = sequence(text, bundle, medical=True)
    thresholds = bundle[2] if tuned else np.full(len(PUBMED_LABELS), 0.5)
    return pd.DataFrame(
        {
            "Subject": [PUBMED_CATEGORIES[k] for k in PUBMED_LABELS],
            "Probability": probabilities,
            "Threshold": thresholds,
            "Selected": probabilities > thresholds,
        }
    ).sort_values("Probability", ascending=False)
