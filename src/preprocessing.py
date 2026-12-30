"""Load, clean and split Yelp reviews and PubMed abstracts."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.tokenize import RegexpTokenizer
from sklearn.model_selection import train_test_split

PUBMED_LABELS = tuple("ABCDEFGHIJLMNZ")


def charger_pubmed(racine: str | Path) -> pd.DataFrame:
    """Charger uniquement les résumés et les 14 catégories du fichier PubMed."""
    chemin = Path(racine) / "data/PubMed-multi-label-dataset.csv"
    colonnes = ["abstractText", *PUBMED_LABELS]
    df = pd.read_csv(
        chemin, usecols=colonnes, encoding="utf-8-sig", dtype={"abstractText": "string"}
    )
    return df[colonnes].rename(columns={"abstractText": "Abstract"})


def bilan_pubmed(df: pd.DataFrame) -> pd.Series:
    """Compter les anomalies sans retirer de résumés ni modifier les cibles."""
    textes = df["Abstract"].str.strip()
    cibles = df[list(PUBMED_LABELS)]
    return pd.Series(
        {
            "Missing or empty abstracts": textes.fillna("").eq("").sum(),
            "Repeated nonempty abstracts": textes[textes.fillna("").ne("")].duplicated().sum(),
            "Duplicate abstracts and labels": df.duplicated().sum(),
            "Rows with missing targets": cibles.isna().any(axis=1).sum(),
            "Rows with nonbinary targets": (cibles.notna() & ~cibles.isin([0, 1]))
            .any(axis=1)
            .sum(),
            "Rows with 14 zeros": cibles.eq(0).all(axis=1).sum(),
        },
        name="Count",
    )


PUBMED_CATEGORIES = {
    "A": "Anatomy",
    "B": "Organisms",
    "C": "Diseases",
    "D": "Chemicals and drugs",
    "E": "Diagnostic and therapeutic techniques and equipment",
    "F": "Psychiatry and psychology",
    "G": "Phenomena and processes",
    "H": "Disciplines and occupations",
    "I": "Anthropology, education and society",
    "J": "Technology, industry and agriculture",
    "L": "Information science",
    "M": "People",
    "N": "Health care",
    "Z": "Geographical locations",
}


def dedoublonner_pubmed(df: pd.DataFrame) -> pd.DataFrame:
    """Conserver une ligne par couple résumé-cibles, y compris les cibles nulles."""
    colonnes = ["Abstract", *PUBMED_LABELS]
    return df.drop_duplicates(subset=colonnes, ignore_index=True).copy()


def distribution_pubmed(cibles: pd.DataFrame) -> pd.DataFrame:
    """Calculer la fréquence de chaque catégorie sur les articles distincts."""
    effectifs = cibles.sum().astype("int64")
    return pd.DataFrame(
        {
            "Category": [PUBMED_CATEGORIES[code] for code in effectifs.index],
            "Articles": effectifs,
            "Share (%)": 100 * effectifs / len(cibles),
        }
    ).sort_values("Articles", ascending=False)


def cooccurrences_pubmed(cibles: pd.DataFrame) -> pd.DataFrame:
    """Compter les articles communs à chaque paire sans débordement des entiers."""
    indicateurs = cibles.astype("int64")
    return indicateurs.T @ indicateurs


def split_pubmed(
    tokens: pd.Series,
    cibles: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Stratifier les groupes de résumés identiques sans modifier leurs cibles."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    if not tokens.index.is_unique or not tokens.index.equals(cibles.index):
        raise ValueError("Les résumés et les cibles doivent partager un index unique.")
    if not cibles.isin([0, 1]).all().all():
        raise ValueError("Les cibles doivent être des indicateurs binaires.")

    # Deux résumés différents peuvent partager exactement la même suite de tokens.
    groupes, _ = pd.factorize(tokens.map(tuple), sort=False)
    indicateurs = cibles.assign(sans_etiquette=cibles.eq(0).all(axis=1))
    par_groupe = indicateurs.groupby(groupes, sort=True).max().to_numpy(dtype=np.int8)
    separateur = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train, test = next(separateur.split(np.arange(len(par_groupe)), par_groupe))
    dans_train = np.isin(groupes, train)
    dans_test = np.isin(groupes, test)
    assert np.all(dans_train ^ dans_test)
    X_train, X_test = tokens.iloc[dans_train], tokens.iloc[dans_test]
    y_train, y_test = cibles.iloc[dans_train], cibles.iloc[dans_test]
    verifier_decoupage(tokens, X_train, X_test, y_train, y_test)
    return X_train, X_test, y_train, y_test


def repartition_pubmed(y_train: pd.DataFrame, y_test: pd.DataFrame) -> pd.DataFrame:
    """Comparer les fréquences par article et calculer les écarts en points."""
    train = y_train.sum().astype(int)
    test = y_test.sum().astype(int)
    bilan = pd.DataFrame(
        {
            "Train (n)": train,
            "Test (n)": test,
            "Train (%)": 100 * train / len(y_train),
            "Test (%)": 100 * test / len(y_test),
        }
    )
    bilan["Absolute gap (pp)"] = (bilan["Train (%)"] - bilan["Test (%)"]).abs()
    return bilan


def check_data_quality(df: pd.DataFrame) -> pd.Series:
    """Compter les anomalies sans modifier les avis."""
    notes_par_texte = df.groupby("Text")["Stars"].nunique()
    return pd.Series(
        {
            "Missing texts": df["Text"].isna().sum(),
            "Missing ratings": df["Stars"].isna().sum(),
            "Blank texts": df["Text"].str.strip().eq("").sum(),
            "Duplicate reviews and ratings": df.duplicated().sum(),
            "Repeated texts": df["Text"].duplicated().sum(),
            "Texts with multiple ratings": (notes_par_texte > 1).sum(),
        },
        name="Count",
    )


def target_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Afficher les effectifs et pourcentages par note, dans l'ordre des étoiles."""
    effectifs = df["Stars"].value_counts().sort_index()
    return pd.DataFrame(
        {
            "Review count": effectifs,
            "Share (%)": (100 * effectifs / effectifs.sum()).round(2),
        }
    )


def text_lengths(df: pd.DataFrame) -> pd.Series:
    """Compter les mots séparés par des espaces, avant tout nettoyage."""
    return df["Text"].str.split().str.len()


def clean_yelp(df: pd.DataFrame) -> pd.DataFrame:
    """Conserver une copie de chaque avis valide avec sa note."""
    data = df.dropna(subset=["Text", "Stars"])
    valide = ~data["Text"].str.strip().isin(["", "#NAME?"])
    return data.loc[valide].drop_duplicates(subset=["Text", "Stars"]).reset_index(drop=True)


def normalize_text(text: str) -> str:
    """Uniformiser la casse et développer les négations avant la tokenisation."""
    text = text.lower().replace("’", "'").replace("\x92", "'")
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan(?:not|'t)\b", "can not", text)
    return re.sub(r"n't\b", " not", text)


_TOKENIZER = RegexpTokenizer(r"[^\W_]+")


def tokenize_text(text: str) -> list[str]:
    """Extraire les suites de lettres et de chiffres en ignorant la ponctuation."""
    return _TOKENIZER.tokenize(text)


@lru_cache(maxsize=1)
def english_stopwords() -> frozenset[str]:
    """Retirer les mots vides anglais de NLTK en conservant les négations."""
    mots = """
    a about above after again against ain all am an and any are aren aren't as at be
    because been before being below between both but by can couldn couldn't d did didn
    didn't do does doesn doesn't doing don don't down during each few for from further had
    hadn hadn't has hasn hasn't have haven haven't having he he'd he'll her here hers
    herself he's him himself his how i i'd if i'll i'm in into is isn isn't it it'd it'll
    it's its itself i've just ll m ma me mightn mightn't more most mustn mustn't my myself
    needn needn't no nor not now o of off on once only or other our ours ourselves out
    over own re s same shan shan't she she'd she'll she's should shouldn shouldn't
    should've so some such t than that that'll the their theirs them themselves then there
    these they they'd they'll they're they've this those through to too under until up ve
    very was wasn wasn't we we'd we'll we're were weren weren't we've what when where
    which while who whom why will with won won't wouldn wouldn't y you you'd you'll your
    you're yours yourself yourselves you've
    """
    return frozenset(mots.split()) - {"no", "nor", "not", "never"}


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter English stop words while keeping negations."""
    ignored = english_stopwords()
    return [word for word in tokens if word not in ignored]


def preprocess(text: str) -> list[str]:
    """Produire les tokens d'un avis sans modifier les formes grammaticales."""
    return remove_stopwords(tokenize_text(normalize_text(text)))


_TIRETS_PUBMED = str.maketrans("‐‑‒–", "----")


_TOKENIZER_PUBMED = RegexpTokenizer(r"[^\W_]+(?:-[^\W_]+|(?<=\d)\.(?=\d)[^\W_]+)*")


def preprocess_pubmed(texte: str) -> list[str]:
    """Conserver les termes alphanumériques, les tirets internes et les décimales."""
    normalise = normalize_text(texte).translate(_TIRETS_PUBMED)
    # La liste anglaise contient « d », utile notamment dans « vitamin D ».
    ignores = english_stopwords()
    return [
        mot for mot in _TOKENIZER_PUBMED.tokenize(normalise) if mot == "d" or mot not in ignores
    ]


def exemples_pubmed(resumes: pd.Series, n: int = 3, limite: int = 240) -> pd.DataFrame:
    """Comparer chaque extrait avec les tokens issus de ce même extrait."""
    extraits = resumes.head(n).str.slice(0, limite)
    # Couper au dernier espace pour ne pas afficher de mot incomplet.
    extraits = extraits.where(resumes.head(n).str.len() <= limite, extraits.str.rsplit(n=1).str[0])
    return pd.DataFrame(
        {
            "Original excerpt": extraits,
            "Processed excerpt": extraits.map(lambda texte: " ".join(preprocess_pubmed(texte))),
        }
    )


def token_statistics(documents: pd.Series) -> pd.Series:
    """Résumer les listes de tokens des avis retenus."""
    lengths = documents.str.len()
    vocabulary = {word for tokens in documents for word in tokens}
    return pd.Series(
        {
            "Reviews retained": len(documents),
            "Total tokens": lengths.sum(),
            "Distinct tokens": len(vocabulary),
            "Mean tokens per review": round(lengths.mean(), 2),
            "Median tokens per review": lengths.median(),
        },
        name="Value",
    )


def split_yelp(
    X: pd.Series,
    y: pd.Series,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> list[pd.Series]:
    """Séparer les avis en conservant les proportions des cinq notes."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def prepare_yelp_tokens(df: pd.DataFrame) -> pd.DataFrame:
    """Reprendre le nettoyage et l'ordre des avis du premier notebook."""
    reviews = clean_yelp(df)
    reviews["Tokens"] = reviews["Text"].apply(preprocess)
    return reviews.loc[reviews["Tokens"].str.len().gt(0)].reset_index(drop=True)


def rating_percentages(
    y: pd.Series,
    y_train: pd.Series | pd.DataFrame,
    y_test: pd.Series | pd.DataFrame,
) -> pd.DataFrame:
    """Calculer la part de chaque note dans chaque ensemble."""
    ensembles = {"Corpus": y, "Training": y_train, "Test": y_test}
    return (
        pd.DataFrame(
            {nom: notes.value_counts(normalize=True) * 100 for nom, notes in ensembles.items()}
        )
        .sort_index()
        .rename_axis("Rating")
    )


def charger_yelp(racine: str | Path) -> pd.DataFrame:
    """Lire le fichier brut avec les mêmes conventions dans chaque notebook."""
    return pd.read_csv(Path(racine) / "data/yelp-text-by-stars.csv", sep=";", encoding="ISO-8859-1")


def verifier_decoupage(
    textes: pd.Series,
    train: pd.Series,
    test: pd.Series,
    y_train: pd.Series | pd.DataFrame,
    y_test: pd.Series | pd.DataFrame,
) -> None:
    """Contrôler l'alignement des notes et la partition des indices."""
    assert train.index.equals(y_train.index) and test.index.equals(y_test.index)
    assert train.index.intersection(test.index).empty
    assert train.index.union(test.index).equals(textes.index.sort_values())
    assert len(train) + len(test) == len(textes)


def decouper_yelp_lstm(
    df_yelp: pd.DataFrame,
    random_state: int = 42,
    test_size: float = 0.2,
    validation_size: float = 0.1,
) -> tuple[pd.Series, ...]:
    """Réserver le test, puis la validation au sein du train Word2Vec."""
    train, test, y_train, y_test = split_yelp(
        df_yelp["Tokens"], df_yelp["Stars"], test_size=test_size, random_state=random_state
    )
    fit, val, y_fit, y_val = split_yelp(
        train, y_train, test_size=validation_size, random_state=random_state
    )
    verifier_decoupage(df_yelp["Tokens"], train, test, y_train, y_test)
    verifier_decoupage(train, fit, val, y_fit, y_val)
    return train, test, y_train, y_test, fit, val, y_fit, y_val


def validation_pubmed(
    sequences: np.ndarray,
    cibles: pd.DataFrame,
    *,
    taille: float = 0.1,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Stratifier les séquences du train en regroupant les entrées LSTM identiques."""
    if sequences.ndim != 2 or len(sequences) != len(cibles):
        raise ValueError("Chaque séquence doit correspondre à une ligne de cibles.")
    if tuple(cibles.columns) != PUBMED_LABELS:
        raise ValueError("Vérifier l'ordre des 14 catégories PubMed.")
    # Les indices pandas du train ne sont plus consécutifs après le premier découpage.
    # Une clé par ligne évite de convertir tous les tokens en objets Python.
    cles = pd.Series([(ligne.tobytes(),) for ligne in sequences], index=cibles.index)
    fit, val, y_fit, y_val = split_pubmed(cles, cibles, test_size=taille, random_state=random_state)
    assert set(fit).isdisjoint(val)
    positions_fit = cibles.index.get_indexer(y_fit.index)
    positions_val = cibles.index.get_indexer(y_val.index)
    assert (positions_fit >= 0).all() and (positions_val >= 0).all()
    return sequences[positions_fit], sequences[positions_val], y_fit, y_val
