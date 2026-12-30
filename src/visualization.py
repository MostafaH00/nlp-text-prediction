"""Visualize corpus statistics, embedding neighborhoods and validation curves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import PUBMED_LABELS, target_distribution

if TYPE_CHECKING:
    from gensim.models import KeyedVectors
    from tensorflow import keras


def _epoch_table(historique: keras.callbacks.History | pd.DataFrame) -> pd.DataFrame:
    """Use one-based epoch numbers for all Keras learning curves."""
    table = (
        historique.copy()
        if isinstance(historique, pd.DataFrame)
        else pd.DataFrame(historique.history)
    )
    table.index = pd.RangeIndex(1, len(table) + 1, name="Epoch")
    return table


def configure_plots() -> None:
    """Set legible defaults for notebook figures and exported charts."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.titlecolor": "#18334B",
            "axes.labelcolor": "#18334B",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def tracer_distribution_pubmed(distribution: pd.DataFrame) -> None:
    """Afficher les pourcentages et les effectifs des 14 catégories."""
    fig, ax = plt.subplots(figsize=(12, 7.5))
    noms = [f"{code} · {nom}" for code, nom in distribution["Category"].items()]
    barres = ax.barh(noms, distribution["Share (%)"], color="#32658A")
    valeurs = [
        f"{p:.1f} % ({n:,})".replace(",", " ")
        for p, n in zip(distribution["Share (%)"], distribution["Articles"])
    ]
    ax.bar_label(barres, labels=valeurs, padding=4, fontsize=9)
    ax.invert_yaxis()
    ax.set(
        xlim=(0, 120),
        xticks=range(0, 101, 20),
        xlabel="Share of articles (%)",
        title="Subject prevalence in PubMed abstracts",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def tracer_cardinalite_pubmed(cibles: pd.DataFrame) -> None:
    """Inclure les articles sans étiquette dans la distribution du nombre de labels."""
    nombres = cibles.sum(axis=1).astype(int)
    effectifs = nombres.value_counts().reindex(range(cibles.shape[1] + 1), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    couleurs = ["#BB622D"] + ["#167D75"] * cibles.shape[1]
    barres = ax.bar(effectifs.index, effectifs.values, color=couleurs)
    ax.bar_label(barres, padding=3, fontsize=9)
    ax.set(
        xticks=effectifs.index,
        xlabel="Active labels",
        ylabel="Articles",
        title="Labels per article",
    )
    ax.margins(y=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def tracer_cooccurrences_pubmed(matrice: pd.DataFrame) -> None:
    """Afficher les effectifs communs dans un seul triangle de la matrice symétrique."""
    valeurs = matrice.to_numpy()
    masque = np.triu(np.ones_like(valeurs, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(np.ma.array(valeurs, mask=masque), cmap="Blues", vmin=0)
    for i, j in zip(*np.tril_indices(len(matrice))):
        valeur = valeurs[i, j]
        ax.text(
            j,
            i,
            str(valeur),
            ha="center",
            va="center",
            fontsize=8,
            color="white" if image.norm(valeur) > 0.6 else "#142D46",
        )
    positions = range(len(matrice))
    ax.set(
        xticks=positions,
        xticklabels=matrice.columns,
        yticks=positions,
        yticklabels=matrice.index,
        title="Articles shared by pairs of PubMed categories",
    )
    fig.colorbar(image, ax=ax, shrink=0.75, label="Articles")
    fig.tight_layout()
    plt.show()


def tracer_longueurs_pubmed(longueurs: pd.Series) -> None:
    """Montrer toute la distribution et situer la médiane et le 95e centile."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(longueurs.to_numpy(dtype=int), bins=60, color="#32658A", edgecolor="white")
    for q, nom, couleur in [(0.5, "Median", "#A33C21"), (0.95, "95th percentile", "#137367")]:
        seuil = longueurs.quantile(q)
        ax.axvline(seuil, color=couleur, linestyle="--", label=f"{nom} ({seuil:.0f} words)")
    ax.set(xlabel="Words before preprocessing", ylabel="Abstracts", title="PubMed abstract length")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def tracer_repartition_pubmed(bilan: pd.DataFrame) -> None:
    """Comparer les proportions dans les deux ensembles sur une échelle commune."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    positions = np.arange(len(bilan))
    ax.bar(positions - 0.19, bilan["Train (%)"], width=0.38, color="#32658A", label="Training")
    ax.bar(positions + 0.19, bilan["Test (%)"], width=0.38, color="#AD5028", label="Test")
    ax.set(
        xticks=positions,
        xticklabels=bilan.index,
        ylim=(0, 100),
        xlabel="PubMed category",
        ylabel="Share of articles (%)",
        title="Category prevalence after multilabel stratification",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    fig.tight_layout()
    plt.show()


def _graphique(titre: str, axe_x: str, axe_y: str) -> plt.Axes:
    """Préparer des axes communs aux quatre graphiques."""
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.set_title(titre, loc="left", fontweight="bold", pad=14, color="#18334B")
    ax.set(xlabel=axe_x, ylabel=axe_y)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E9ED")
    return ax


def plot_target_distribution(df: pd.DataFrame) -> None:
    """Comparer les effectifs et les proportions de chaque note."""
    notes = target_distribution(df)
    ax = _graphique("Yelp ratings", "Rating (stars)", "Reviews")
    barres = ax.bar(notes.index, notes["Review count"], width=0.65, color="#236792")
    ax.bar_label(barres, labels=[f"{p:.1f} %" for p in notes["Share (%)"]], padding=4)
    ax.set_xticks(notes.index)
    ax.margins(y=0.15)
    plt.show()


def plot_text_lengths(longueurs: pd.Series) -> None:
    """Visualiser toutes les longueurs par tranches de 20 mots."""
    ax = _graphique("Review length", "Words", "Reviews")
    bornes = range(0, int(longueurs.max()) + 21, 20)
    ax.hist(longueurs, bins=bornes, color="#237F79", edgecolor="white")
    ax.set_xlim(0, bornes[-1])
    ax.axvline(
        longueurs.median(),
        color="#18334B",
        linewidth=2,
        label=f"Median {longueurs.median():.0f} words",
    )
    ax.axvline(
        longueurs.mean(),
        color="#B74617",
        linestyle="--",
        linewidth=2,
        label=f"Mean {longueurs.mean():.1f} words",
    )
    ax.legend(frameon=False)
    plt.show()


def plot_lengths_by_rating(notes: pd.Series, longueurs: pd.Series) -> None:
    """Comparer les quartiles par note sans afficher les points extrêmes."""
    groupes = longueurs.groupby(notes, sort=True)
    ax = _graphique("Review length by star rating", "Rating (stars)", "Words")
    ax.boxplot(
        [valeurs for _, valeurs in groupes],
        tick_labels=list(groupes.groups),
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#B3DFDA", "edgecolor": "#237F79"},
        medianprops={"color": "#18334B", "linewidth": 2},
    )
    plt.show()


def plot_mean_length_by_rating(notes: pd.Series, longueurs: pd.Series) -> None:
    """Comparer la longueur moyenne des avis pour chaque note."""
    moyennes = longueurs.groupby(notes).mean()
    ax = _graphique("Mean review length by star rating", "Rating (stars)", "Mean word count")
    barres = ax.bar(moyennes.index, moyennes, width=0.65, color="#237F79")
    ax.bar_label(barres, fmt="%.1f", padding=4)
    ax.set_xticks(moyennes.index)
    ax.margins(y=0.15)
    plt.show()


def tracer_pretraitement_pubmed(avant: pd.Series, apres: pd.Series) -> None:
    """Comparer les longueurs avec les mêmes intervalles sur les deux courbes."""
    assert avant.index.equals(apres.index)
    bornes = np.linspace(0, max(avant.max(), apres.max(), 1), 61)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for valeurs, nom, couleur in [
        (avant, "Before · whitespace-separated words", "#32658A"),
        (apres, "After · retained tokens", "#AD5028"),
    ]:
        ax.hist(
            valeurs.to_numpy(dtype=int),
            bins=bornes,
            histtype="step",
            linewidth=2,
            color=couleur,
            label=f"{nom} (median {valeurs.median():.0f})",
        )
    ax.set(
        title="Abstract length before and after preprocessing",
        xlabel="Words or tokens per abstract",
        ylabel="Abstracts",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    fig.tight_layout()
    plt.show()


def plot_rating_percentages(proportions: pd.DataFrame) -> None:
    """Comparer les distributions sur la même échelle."""
    ax = _graphique("Rating distribution by split", "Rating (stars)", "Share of reviews (%)")
    proportions.plot.bar(ax=ax, rot=0, width=0.78, color=["#91A5B6", "#236792", "#237F79"])
    ax.set_xlabel("Rating (stars)")
    ax.legend(frameon=False, loc="upper left")
    plt.show()


def tracer_longueurs_word2vec(tailles: pd.Series, longueur: int) -> None:
    """Montrer la part des textes du train couverts selon la longueur choisie."""
    valeurs, effectifs = np.unique(tailles, return_counts=True)
    cumul = 100 * np.cumsum(effectifs) / len(tailles)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.step(valeurs, cumul, where="post", color="#32658A", linewidth=2)
    ax.axhline(95, color="grey", linestyle=":", label="95% target")
    ax.axvline(longueur, color="#AD5028", linestyle="--", label=f"Selected cap ({longueur} tokens)")
    ax.set(
        xlabel="Sequence length cap (known tokens)",
        ylabel="Untruncated abstracts (%)",
        ylim=(0, 103),
        xlim=(0, valeurs.max()),
        title="Training abstracts retained in full",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    plt.show()


def courbes_pubmed(historique: keras.callbacks.History | pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Afficher la perte et le F1 macro à chaque époque, puis retourner le bilan."""
    courbes = _epoch_table(historique)
    colonnes = ["loss", "val_loss", "f1_macro", "val_f1_macro"]
    courbes = courbes[colonnes]
    if not np.isfinite(courbes.to_numpy()).all():
        raise ValueError("L'historique contient une perte ou une métrique non finie.")
    meilleure = courbes["val_f1_macro"].idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, cle, titre in zip(axes, ["loss", "f1_macro"], ["Binary cross-entropy", "Macro F1"]):
        ax.plot(courbes.index, courbes[cle], "o-", color="#32658A", label="Training")
        ax.plot(courbes.index, courbes["val_" + cle], "o--", color="#AD5028", label="Validation")
        ax.axvline(meilleure, color="#555555", linestyle=":", label="Selected epoch")
        ax.set(title=titre, xlabel="Epoch", xticks=courbes.index)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend()
    plt.show()
    return courbes, meilleure


def tracer_seuils_pubmed(scores: pd.DataFrame, seuils: pd.Series) -> None:
    """Afficher les 14 courbes de validation et leurs points retenus."""
    fig, axes = plt.subplots(4, 4, figsize=(13, 10), sharex=True, sharey=True, layout="constrained")
    for ax, code in zip(axes.flat, PUBMED_LABELS):
        seuil = seuils.loc[code]
        ax.plot(scores.index, scores[code], color="#32658A")
        ax.axvline(0.5, color="grey", linestyle=":", linewidth=1)
        ax.scatter(seuil, scores.loc[seuil, code], color="#AD5028", zorder=3)
        ax.set(title=f"{code} · threshold {seuil:.2f}", ylim=(-0.03, 1.04), xticks=[0.1, 0.5, 0.9])
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(PUBMED_LABELS) :]:
        ax.set_visible(False)
    fig.suptitle("Validation F1 by category · selected thresholds in orange")
    fig.supxlabel("Decision threshold")
    fig.supylabel("F1")
    plt.show()


def tracer_comparaison_seuils_pubmed(comparaison: pd.DataFrame) -> None:
    """Comparer sur le test les deux règles de décision pour chaque catégorie."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    comparaison[["Fixed F1", "Tuned F1"]].plot.bar(
        ax=ax, rot=0, width=0.8, color=["#32658A", "#AD5028"]
    )
    ax.set(title="Test F1 by decision rule", xlabel="PubMed category", ylabel="F1", ylim=(0, 1.13))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, loc="upper right", frameon=False)
    fig.tight_layout()
    plt.show()


def tracer_f1_pubmed(tableau: pd.DataFrame) -> None:
    """Comparer chaque catégorie au F1 macro sur une échelle commune."""
    scores = tableau["F1"].sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    barres = ax.barh(scores.index, scores.values, color="#32658A")
    ax.bar_label(barres, fmt="%.3f", padding=4)
    ax.axvline(
        scores.mean(), color="#AD5028", linestyle="--", label=f"Macro F1 ({scores.mean():.4f})"
    )
    ax.set(
        xlim=(0, 1.1),
        xticks=np.linspace(0, 1, 6),
        xlabel="F1 score",
        ylabel="Category",
        title="Test F1 by PubMed category",
    )
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def tracer_courbes_lstm(
    historique: keras.callbacks.History | pd.DataFrame,
    titre: str,
) -> tuple[pd.DataFrame, int]:
    """Tracer la MAE continue et retrouver le minimum de validation."""
    courbes = _epoch_table(historique)
    epoque = courbes["val_loss"].idxmin()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(courbes.index, courbes["loss"], "o-", label="Training")
    ax.plot(courbes.index, courbes["val_loss"], "o--", label="Validation")
    ax.axvline(epoque, color="grey", linestyle=":", label="Selected epoch")
    ax.set(title=titre, xlabel="Epoch", ylabel="MAE (stars)", xticks=courbes.index)
    ax.legend()
    fig.tight_layout()
    plt.show()
    return courbes, epoque


def tracer_classement_yelp(scores: pd.DataFrame) -> None:
    """Afficher la MAE arrondie de chaque méthode, dans l’ordre croissant."""
    classement = scores.sort_values("Rounded MAE", ignore_index=True)
    erreurs = classement["Rounded MAE"]
    couleurs = ["#087F70" if valeur == erreurs.min() else "#42688C" for valeur in erreurs]

    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.scatter(erreurs, classement.index, s=110, color=couleurs, zorder=3)
    for i, valeur in erreurs.items():
        ax.annotate(
            f"{valeur:.4f}",
            (valeur, i),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            color=couleurs[i],
            fontweight="bold",
        )
    ax.set_yticks(classement.index, classement["Method"])
    ax.set_ylim(len(classement) - 0.5, -0.5)
    marge = max(erreurs.max() - erreurs.min(), 0.01)
    ax.set_xlim(max(0, erreurs.min() - 0.15 * marge), erreurs.max() + 0.35 * marge)
    ax.xaxis.set_major_formatter(lambda x, pos: f"{x:.3f}".replace(".", ","))
    ax.set_xlabel("Rounded MAE (stars)")
    ax.set_title("Yelp test error by method", loc="left", pad=14)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    fig.tight_layout()
    plt.show()


def tracer_comparaison_lstm(scores: pd.DataFrame) -> None:
    """Comparer les MAE continues et arrondies des deux LSTM."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    scores.iloc[:, :2].plot.bar(ax=ax, rot=0, color=["#42688C", "#087F70"], width=0.65)
    for barres in ax.containers:
        ax.bar_label(barres, fmt="%.4f", padding=3)
    ax.set_ylim(0, 1.35 * scores.iloc[:, :2].to_numpy().max())
    ax.set(title="Yelp test error by embedding source", ylabel="MAE (stars)")
    ax.legend(ncol=2, loc="upper center", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def plot_mae_comparison(scores: pd.DataFrame) -> None:
    """Tracer une barre par représentation et par modèle."""
    ax = _graphique("Test MAE by model and representation", "Model", "MAE (stars)")
    ax.figure.set_size_inches(max(9, 3 * len(scores.columns)), 5.2)
    colors = ["#236792", "#237F79", "#C66A26", "#75539B", "#AB4163"]
    scores.plot.bar(ax=ax, rot=0, width=0.8, color=colors)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.margins(y=0.32)
    ax.legend(frameon=False, loc="upper center", ncol=min(3, len(scores.columns)))
    plt.show()


def plot_top_keywords(keywords: pd.DataFrame) -> None:
    """Afficher les scores F les plus élevés en haut du graphique."""
    ax = _graphique("Words most strongly associated with ratings", "F-score", "Word")
    ax.figure.set_size_inches(8, 6)
    ax.grid(False)
    ax.grid(axis="x", color="#E1E9ED")
    ordered = keywords.sort_values("F-score")
    ax.barh(ordered.index, ordered["F-score"], color="#237F79")
    plt.show()


def plot_similarity_matrix(wv: KeyedVectors, words: Sequence[str]) -> None:
    """Afficher les cosinus des vecteurs normalisés, avant projection."""
    vectors = np.stack([wv.get_vector(word, norm=True) for word in words])
    scores = vectors @ vectors.T
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    image = ax.imshow(scores, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(words)), labels=words, rotation=45, ha="right")
    ax.set_yticks(range(len(words)), labels=words)
    for (i, j), score in np.ndenumerate(scores):
        ax.text(
            j,
            i,
            f"{score:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(score) > 0.60 else "#152739",
        )
    ax.set_title("Cosine similarity between selected words", loc="left", fontweight="bold", pad=12)
    fig.colorbar(image, ax=ax, shrink=0.75, label="Cosine similarity")
    plt.show()


def plot_word_projection(
    wv: KeyedVectors,
    themes: Mapping[str, Sequence[str]],
    method: str = "PCA",
    random_state: int = 42,
) -> None:
    """Projeter les mêmes mots normalisés, puis colorer les thèmes définis à la main."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    labels = {word: theme for theme, words in themes.items() for word in words if word in wv}
    if len(labels) < 3:
        raise ValueError("Il faut au moins trois mots présents dans le vocabulaire.")
    vectors = np.stack([wv.get_vector(word, norm=True) for word in labels])
    if method == "PCA":
        projection = PCA(n_components=2, svd_solver="full")
    elif method == "t-SNE":
        projection = TSNE(
            n_components=2,
            perplexity=min(4, len(labels) - 1),
            init="pca",
            random_state=random_state,
            method="exact",
        )
    else:
        raise ValueError("Choisir PCA ou t-SNE.")
    xy = projection.fit_transform(vectors)
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    colors = ["#236792", "#00816D", "#A74C16", "#823B89", "#B32647"]
    for i, theme in enumerate(themes):
        indices = [j for j, value in enumerate(labels.values()) if value == theme]
        if indices:
            ax.scatter(*xy[indices].T, label=theme, color=colors[i % len(colors)], s=55)
    ax.margins(0.18)
    ax.set_title(f"Yelp Word2Vec — {method}", loc="left", fontweight="bold")
    if method == "PCA":
        a, b = projection.explained_variance_ratio_
        ax.set(xlabel=f"Component 1 ({a:.1%})", ylabel=f"Component 2 ({b:.1%})")
    else:
        ax.set(xticks=[], yticks=[])
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied = []
    for word, point in zip(labels, xy):
        for dx, dy in [(6, 6), (6, -13), (-6, 6), (-6, -13), (6, 20), (6, -27)]:
            tag = ax.annotate(
                word,
                point,
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right",
                fontsize=10,
            )
            box = tag.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(box.overlaps(other) for other in occupied) or dy == -27:
                occupied.append(box)
                break
            tag.remove()
    plt.show()
