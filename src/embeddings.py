"""Build sparse text features, word vectors and padded sequences."""

from __future__ import annotations

import gzip
import io
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline

if TYPE_CHECKING:
    from gensim.models import KeyedVectors, Word2Vec


def identity_analyzer(tokens: list[str]) -> list[str]:
    """Conserver les tokens déjà préparés, y compris ceux d'un seul caractère."""
    return tokens


def vectorize_bow(
    X_train: pd.Series,
    X_test: pd.Series,
) -> tuple[spmatrix, spmatrix, CountVectorizer]:
    """Compter les occurrences avec le seul vocabulaire d'apprentissage."""
    bow = CountVectorizer(analyzer=identity_analyzer, dtype=np.float32)
    train = bow.fit_transform(X_train)
    test = bow.transform(X_test)
    return train, test, bow


def bow_statistics(train: spmatrix, test: spmatrix) -> pd.DataFrame:
    """Décrire les matrices de comptage sans les convertir en tableaux denses."""
    rows = {}
    for name, matrix in [("Training", train), ("Test", test)]:
        n, p = matrix.shape
        rows[name] = {
            "Reviews": n,
            "Distinct training words": p,
            "Nonzero entries": matrix.nnz,
            "Zeros (%)": round(100 * (1 - matrix.nnz / (n * p)), 3),
            "Reviews without known words": int((matrix.getnnz(axis=1) == 0).sum()),
        }
    return pd.DataFrame(rows).T.convert_dtypes()


def bow_example(
    matrix: spmatrix, bow: CountVectorizer, index: int = 0, top: int = 10
) -> pd.DataFrame:
    """Afficher les mots les plus fréquents d'un seul avis."""
    row = matrix.getrow(index)
    counts = pd.Series(row.data.astype(int), index=bow.get_feature_names_out()[row.indices])
    return counts.sort_index().nlargest(top).rename_axis("Word").to_frame("Occurrences")


def frequences_corpus(corpus: Sequence[Sequence[str]]) -> Counter[str]:
    """Compter toutes les occurrences dans une suite d'avis tokenisés."""
    return Counter(mot for avis in corpus for mot in avis)


def verifier_word2vec_yelp(modele: Word2Vec, corpus: Sequence[Sequence[str]]) -> None:
    """Vérifier le modèle CBOW du notebook 02 à partir des fréquences du train."""
    wv = modele.wv
    attendus = {m: n for m, n in frequences_corpus(corpus).items() if n >= 2}
    if (
        modele.corpus_count != len(corpus)
        or (modele.sg, modele.min_count, wv.vector_size) != (0, 2, 100)
        or set(wv.index_to_key) != set(attendus)
        or any(wv.get_vecattr(m, "count") != n for m, n in attendus.items())
    ):
        raise ValueError(
            "Modèle incompatible avec le corpus du notebook 02. Vérifier le fichier Word2Vec."
        )


def couverture_vecteurs(
    vocabulaire: Sequence[str],
    frequences: np.ndarray,
    modeles: Mapping[str, KeyedVectors],
) -> pd.DataFrame:
    """Comparer la couverture des mots distincts et des occurrences du train."""
    couverture = []
    for nom, vecteurs in modeles.items():
        masque = np.array([mot in vecteurs for mot in vocabulaire])
        couverture.append(
            {
                "Model": nom,
                "Distinct known words": int(masque.sum()),
                "Vocabulary coverage (%)": 100 * masque.mean(),
                "Training token coverage (%)": 100 * frequences[masque].sum() / frequences.sum(),
            }
        )
    return pd.DataFrame(couverture).set_index("Model")


def vectoriser_avis_word2vec(
    train: spmatrix,
    test: spmatrix,
    vocabulaire: Sequence[str],
    vecteurs: KeyedVectors,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Calculer et contrôler les moyennes simples ou pondérées des deux ensembles."""
    x_train, n_train = mean_word_vectors(train, vocabulaire, vecteurs)
    x_test, n_test = mean_word_vectors(test, vocabulaire, vecteurs)
    for poids, valeurs in [(train, x_train), (test, x_test)]:
        assert valeurs.shape == (poids.shape[0], vecteurs.vector_size)
        assert np.isfinite(valeurs).all()
    return x_train, x_test, n_train, n_test


def verifier_projection_yelp(
    pipeline: Pipeline,
    textes: pd.Series,
    tokens: pd.Series,
    wv: KeyedVectors,
) -> None:
    """Contrôler les moyennes du pipeline sur les avis fournis et un texte vide."""
    projection = pipeline[:-1]
    assert textes.index.equals(tokens.index)
    for vecteur, avis in zip(projection.transform(textes), tokens):
        connus = [mot for mot in avis if mot in wv]
        attendu = wv[connus].mean(axis=0) if connus else np.zeros(wv.vector_size)
        np.testing.assert_allclose(vecteur, attendu, atol=1e-5)
    assert not projection.transform(["!!!"]).any()


def indexer_avis(avis: Sequence[str], vecteurs: KeyedVectors) -> list[int]:
    """Associer un indice positif à chaque mot connu, dans son ordre d'apparition."""
    indices = vecteurs.key_to_index
    return [indices[mot] + 1 for mot in avis if mot in indices]


def longueurs_word2vec(textes: pd.Series, vecteurs: KeyedVectors) -> pd.Series:
    """Compter les tokens connus de chaque texte avant toute troncature."""
    indices = vecteurs.key_to_index
    return textes.map(lambda mots: sum(mot in indices for mot in mots))


def preparer_sequences_lstm(
    textes: pd.Series,
    vecteurs: KeyedVectors,
    longueur: int = 50,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Indexer les mots connus, garder la fin des textes et réserver 0 au padding."""
    from tensorflow import keras

    sequences = [indexer_avis(avis, vecteurs) for avis in textes]
    tailles = np.array([len(seq) for seq in sequences])
    total = sum(len(avis) for avis in textes)
    matrice = keras.utils.pad_sequences(
        sequences, maxlen=longueur, truncating="pre", padding="post", value=0
    )
    bilan = {
        "Reviews": len(sequences),
        "Known tokens (%)": 100 * tailles.sum() / max(total, 1),
        "No known words": int((tailles == 0).sum()),
        "Truncated (%)": 100 * (tailles > longueur).mean(),
        "Maximum length before truncation": int(tailles.max()),
    }
    return matrice, bilan


def matrice_embedding(vecteurs: KeyedVectors) -> np.ndarray:
    """Décaler les indices Word2Vec d'une ligne pour réserver le zéro au padding."""
    poids = np.zeros((len(vecteurs) + 1, vecteurs.vector_size), dtype=np.float32)
    poids[1:] = vecteurs.vectors
    return poids


def verifier_sequences_lstm(
    sequences: np.ndarray,
    tailles: pd.Series,
    cibles: pd.DataFrame,
    longueur: int,
    taille_vocabulaire: int,
) -> None:
    """Contrôler les indices, le nombre de mots retenus et le remplissage à droite."""
    assert tailles.index.equals(cibles.index)
    assert sequences.shape == (len(cibles), longueur)
    assert np.issubdtype(sequences.dtype, np.integer)
    assert 0 <= sequences.min() and sequences.max() <= taille_vocabulaire
    attendues = np.minimum(tailles.to_numpy(), longueur)
    np.testing.assert_array_equal(np.count_nonzero(sequences, axis=1), attendues)
    assert not np.any((sequences[:, :-1] == 0) & (sequences[:, 1:] != 0))


def google_news_vectors(vocabulary: Sequence[str], cache_path: str | Path) -> KeyedVectors:
    """Extraire les vecteurs Google News des seuls mots du train, dans leur casse exacte."""
    import gensim.downloader as api
    from gensim.models import KeyedVectors

    cache_path = Path(cache_path)
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            if np.array_equal(cache["vocabulary"], vocabulary):
                result = KeyedVectors(vector_size=300)
                result.add_vectors(cache["words"].tolist(), cache["vectors"])
                return result

    name = "word2vec-google-news-300"
    archive = Path(api.BASE_DIR) / name / (name + ".gz")
    if not archive.is_file():
        archive = Path(api.load(name, return_path=True))

    wanted = {word.encode("utf-8") for word in vocabulary}
    words, vectors = [], []
    with gzip.open(archive, "rb") as source, io.BufferedReader(source) as stream:
        count, dim = map(int, stream.readline().split())
        if dim != 300:
            raise ValueError("Le fichier Google News attendu contient des vecteurs de taille 300.")
        for _ in range(count):
            # Format binaire Word2Vec : mot, espace, puis dim valeurs float32.
            word = bytearray()
            char = stream.read(1)
            while char != b" ":
                if not char:
                    raise EOFError("Archive Google News incomplète.")
                if char not in (b"\n", b"\r"):
                    word.extend(char)
                char = stream.read(1)
            raw = stream.read(4 * dim)
            if len(raw) != 4 * dim:
                raise EOFError("Vecteur Google News incomplet.")
            key = bytes(word)
            if key in wanted:
                words.append(key.decode("utf-8"))
                vectors.append(np.frombuffer(raw, dtype="<f4"))
                wanted.remove(key)

    if not words:
        raise ValueError("Aucun mot du train trouvé dans Google News.")
    matrix = np.stack(vectors)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, vocabulary=np.asarray(vocabulary, dtype=str), words=words, vectors=matrix)
    result = KeyedVectors(vector_size=dim)
    result.add_vectors(words, matrix)
    return result


def mean_word_vectors(
    weights: spmatrix,
    vocabulary: Sequence[str],
    wv: KeyedVectors,
) -> tuple[np.ndarray, int]:
    """Calculer une moyenne par avis à partir de comptages ou de poids TF-IDF.

    Les colonnes de weights suivent l'ordre de vocabulary. Un avis sans
    mot couvert par Word2Vec conserve sa ligne et reçoit un vecteur nul.
    """
    if weights.shape[1] != len(vocabulary):
        raise ValueError("Le vocabulaire ne correspond pas aux colonnes des poids.")
    known = np.fromiter((word in wv for word in vocabulary), dtype=bool)
    if not known.any():
        raise ValueError("Aucun mot du vocabulaire ne figure dans Word2Vec.")
    words = np.asarray(vocabulary)[known]
    vectors = wv[words.tolist()]
    covered = weights[:, known]
    empty = int((covered.getnnz(axis=1) == 0).sum())
    return average_embeddings(covered, vectors=vectors), empty


def average_embeddings(counts: spmatrix, *, vectors: np.ndarray) -> np.ndarray:
    """Calculer la moyenne des vecteurs connus, répétitions comprises."""
    totals = np.asarray(counts.sum(axis=1)).ravel()
    sums = counts @ vectors
    np.divide(sums, totals[:, None], out=sums, where=totals[:, None] > 0)
    return sums


def vectorize_tfidf(
    X_train_bow: spmatrix,
    X_test_bow: spmatrix,
) -> tuple[spmatrix, spmatrix, TfidfTransformer]:
    """Apprendre les poids IDF sur le train et conserver les matrices creuses."""
    transformer = TfidfTransformer(norm="l2", smooth_idf=True)
    train = transformer.fit_transform(X_train_bow)
    test = transformer.transform(X_test_bow)
    return train, test, transformer


def tfidf_example(
    counts: spmatrix,
    weights: spmatrix,
    bow: CountVectorizer,
    index: int = 0,
    top: int = 10,
) -> pd.DataFrame:
    """Comparer occurrences et poids pour les mots d'un seul avis."""
    words = counts.getrow(index)
    scores = weights.getrow(index)
    table = pd.DataFrame(
        {
            "Word": bow.get_feature_names_out()[words.indices],
            "Occurrences": words.data.astype(int),
            "TF-IDF weight": scores[:, words.indices].toarray().ravel(),
        }
    )
    return table.nlargest(top, "TF-IDF weight").set_index("Word")


def select_features(
    X_train: spmatrix,
    X_test: spmatrix,
    y_train: pd.Series | pd.DataFrame,
    k: int = 5000,
) -> tuple[spmatrix, spmatrix, SelectKBest]:
    """Sélectionner les k colonnes les plus liées à la note sur le train."""
    selector = SelectKBest(score_func=f_regression, k=k)
    train = selector.fit_transform(X_train, y_train)
    test = selector.transform(X_test)
    return train, test, selector


def get_top_keywords(selector: SelectKBest, bow: CountVectorizer, top: int = 20) -> pd.DataFrame:
    """Associer les scores F des variables retenues aux mots du vocabulaire."""
    indices = selector.get_support(indices=True)
    keywords = pd.DataFrame(
        {
            "Word": bow.get_feature_names_out()[indices],
            "F-score": selector.scores_[indices],
        }
    )
    return keywords.nlargest(top, "F-score").set_index("Word")


def reduce_dimensions_svd(
    X_train: spmatrix,
    X_test: spmatrix,
    n_components: int = 100,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, TruncatedSVD]:
    """Apprendre les axes latents sur le train et y projeter les avis de test."""
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    train = svd.fit_transform(X_train)
    test = svd.transform(X_test)
    return train, test, svd


def svd_summary(
    model: TruncatedSVD,
    train: np.ndarray,
    test: np.ndarray,
    vocabulary: Sequence[str],
) -> None:
    """Vérifier le vocabulaire et décrire la projection obtenue."""
    assert model.components_.shape == (train.shape[1], len(vocabulary))
    assert train.shape[1] == test.shape[1]
    print("Original features", len(vocabulary))
    print("Training after SVD", train.shape)
    print("Test after SVD", test.shape)
    print(f"Cumulative explained variance {model.explained_variance_ratio_.sum():.2%}")


def print_top_words(
    model: TruncatedSVD,
    feature_names: Sequence[str],
    n_top_words: int = 10,
    n_concepts: int | None = None,
) -> None:
    """Afficher les coefficients les plus élevés de chaque axe, par composante."""
    names = np.asarray(feature_names)
    if len(names) != model.components_.shape[1]:
        raise ValueError("Le vocabulaire doit correspondre aux colonnes de la matrice SVD.")
    for i, component in enumerate(model.components_[:n_concepts], start=1):
        indices = component.argsort()[::-1][:n_top_words]
        print(f"Concept #{i} : {' '.join(names[indices])}")


def show_concept_reviews(
    X_svd: np.ndarray,
    texts: pd.Series,
    concept: int = 1,
    n_reviews: int = 3,
) -> None:
    """Afficher des extraits des avis les plus proches du pôle positif d'un axe."""
    if len(texts) != X_svd.shape[0] or not 1 <= concept <= X_svd.shape[1]:
        raise ValueError("Vérifier le nombre d'avis et le numéro du concept.")
    scores = X_svd[:, concept - 1]
    for index in scores.argsort()[::-1][:n_reviews]:
        excerpt = " ".join(texts.iloc[index].split())[:250]
        print(f"Coordinate {scores[index]:.3f} | {excerpt}\n")


def train_word2vec(
    corpus: Sequence[Sequence[str]],
    *,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    sg: int = 0,
    epochs: int = 10,
    random_state: int = 42,
) -> Word2Vec:
    """Entraîner un nouveau Word2Vec sur des avis déjà tokenisés."""
    from gensim.models import Word2Vec

    return Word2Vec(
        sentences=corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        seed=random_state,
        workers=1,
    )


def save_and_check_word2vec(model: Word2Vec, path: str | Path) -> Word2Vec:
    """Sauvegarder au format Gensim et comparer les vecteurs après relecture."""
    from gensim.models import Word2Vec

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    restored = Word2Vec.load(str(path))
    if restored.wv.index_to_key != model.wv.index_to_key:
        raise ValueError("Le vocabulaire a changé après relecture.")
    np.testing.assert_array_equal(restored.wv.vectors, model.wv.vectors)
    return restored


def word_similarities(wv: KeyedVectors, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Calculer les cosinus dans l'espace original des embeddings."""
    rows = []
    for a, b in pairs:
        score = float(wv.similarity(a, b)) if a in wv and b in wv else np.nan
        rows.append((a, b, score))
    return pd.DataFrame(rows, columns=["Word A", "Word B", "Cosine"])


def nearest_words(wv: KeyedVectors, keywords: Sequence[str], topn: int = 5) -> pd.DataFrame:
    """Chercher les voisins de chaque mot dans tout le vocabulaire appris."""
    rows = []
    for word in keywords:
        if word in wv:
            for rank, (neighbor, score) in enumerate(wv.most_similar(word, topn=topn), 1):
                rows.append((word, rank, neighbor, score))
    return pd.DataFrame(rows, columns=["Word", "Rank", "Neighbor", "Cosine"])


def odd_words(wv: KeyedVectors, exercises: Sequence[tuple[list[str], str]]) -> pd.DataFrame:
    """Comparer l'intrus trouvé par Gensim à celui attendu pour chaque liste."""
    rows = []
    for words, expected in exercises:
        missing = [word for word in words if word not in wv]
        found = wv.doesnt_match(words) if not missing else None
        rows.append((", ".join(words), expected, found, ", ".join(missing)))
    return pd.DataFrame(rows, columns=["Group", "Expected", "Detected", "Missing words"])
