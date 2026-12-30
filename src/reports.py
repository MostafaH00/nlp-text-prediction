"""Aggregate evaluation results without serializing source text or individual predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix

from preprocessing import PUBMED_LABELS


def save_table(root: Path, name: str, table: pd.DataFrame) -> None:
    """Write aggregate results atomically so an interrupted export leaves the last file intact."""
    folder = root / "reports" / "results"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{name}.csv"
    temporary = target.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(target)


def _figure(root: Path, name: str, fig: plt.Figure) -> None:
    folder = root / "assets" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def benchmark_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """Stack model comparisons while preserving fit and prediction timings."""
    return pd.concat(
        [
            comparison[key].reset_index().assign(Features=key)
            for key in comparison.columns.get_level_values(0).unique()
        ],
        ignore_index=True,
    )


def yelp_table(root: Path, *groups: str) -> pd.DataFrame:
    """Combine the requested experiments. Missing files must never silently become baseline scores."""
    tables = []
    for group in groups:
        path = root / "reports" / "results" / f"yelp_{group}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path.name}. Run the export cell in notebook {group}."
            )
        tables.append(pd.read_csv(path))
    results = pd.concat(tables, ignore_index=True).set_index(
        ["Features", "Model"], verify_integrity=True
    )
    return results.sort_values("MAE")


def yelp_leaderboard(root: Path, results: pd.DataFrame) -> None:
    """Rank the fitted configurations and median baseline on a common scale."""
    save_table(root, "yelp_comparison", results.reset_index())
    fig, ax = plt.subplots(figsize=(10, max(4, 0.32 * len(results) + 1.6)), layout="constrained")
    colors = {
        "MLP": "#186a83",
        "Random Forest": "#a4531d",
        "KNN": "#695495",
        "LSTM": "#087969",
        "Median": "#667786",
    }
    y = np.arange(len(results))
    values = results["MAE"].to_numpy()
    ax.barh(y, values, height=0.66, color=[colors.get(m, "#667786") for _, m in results.index])
    ax.set_yticks(y, [f"{f}  ·  {m}" for f, m in results.index], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.14)
    for row, value in enumerate(values):
        ax.text(value + 0.012, row, f"{value:.4f}", va="center", fontsize=9)
    ax.set_title("Yelp ratings  /  Test error by model and features", loc="left")
    ax.set_xlabel("Mean absolute error after rounding and clipping (stars)  ·  lower is better")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e9ed")
    ax.spines[:].set_visible(False)
    _figure(root, "yelp_comparison", fig)


def pubmed_comparison(root: Path, scores: pd.DataFrame) -> None:
    """Compare fixed and tuned decisions on the same abstracts."""
    data = scores.sort_values("Fixed F1")
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    ax.hlines(y, data["Fixed F1"], data["Tuned F1"], color="#98aeba", linewidth=3)
    ax.scatter(data["Fixed F1"], y, color="#186a83", s=55, label="Fixed (0.5)", zorder=3)
    ax.scatter(
        data["Tuned F1"],
        y,
        color="#bf571a",
        marker="x",
        s=65,
        linewidth=2,
        label="Per-label (exploratory)",
        zorder=4,
    )
    ax.set_yticks(y, data.index)
    ax.set(xlim=(0, 1.02), xlabel="Test F1  ·  higher is better", ylabel="Subject code")
    ax.set_title("PubMed  /  Effect of per-label thresholds", loc="left")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="x", color="#e1e9ed")
    ax.spines[:].set_visible(False)
    _figure(root, "pubmed_comparison", fig)


def yelp_errors(root: Path, group: str, actual: pd.Series, predicted: np.ndarray) -> pd.DataFrame:
    """Compute rating-specific errors after rounding on the full test split."""
    stars = np.arange(1, 6)
    if not np.isin(actual, stars).all() or not np.isin(predicted, stars).all():
        raise ValueError("Both inputs must contain integer ratings in the range 1–5.")
    counts = confusion_matrix(actual, predicted, labels=stars)
    support = counts.sum(axis=1)
    rates = counts / np.where(support == 0, np.nan, support)[:, None]
    delta = stars[None, :] - stars[:, None]
    table = pd.DataFrame(
        {
            "Rating": stars,
            "Reviews": support,
            "MAE": (rates * abs(delta)).sum(axis=1),
            "Bias (predicted - actual)": (rates * delta).sum(axis=1),
            "Exact (%)": 100 * rates.diagonal(),
            "Off by 2+ (%)": 100 * (rates * (abs(delta) >= 2)).sum(axis=1),
        }
    )
    name = f"yelp_{group}_errors"
    save_table(root, name, table)
    save_table(root, name + "_counts", pd.DataFrame(counts, columns=stars).assign(Actual=stars))
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(rates):
        ax.text(
            j,
            i,
            f"{value:.1%}" if support[i] else "–",
            ha="center",
            va="center",
            color="white" if value > 0.55 else "#12344a",
        )
    ax.set_xticks(range(5), stars)
    ax.set_yticks(range(5), stars)
    ax.set(xlabel="Predicted stars", ylabel="Actual stars")
    title = {"03": "MLP pipeline", "04": "Yelp LSTM", "05": "Google News LSTM"}[group]
    ax.set_title(f"{title}  /  Predictions by true rating")
    _figure(root, name, fig)
    return table


def pubmed_errors(
    root: Path, actual: pd.DataFrame, predicted: np.ndarray, rule: str
) -> pd.DataFrame:
    """Return one binary confusion matrix per label, in the network's output order."""
    if tuple(actual.columns) != PUBMED_LABELS or actual.shape != predicted.shape:
        raise ValueError("Expected 14 aligned columns in PubMed label order.")
    matrices = multilabel_confusion_matrix(actual.to_numpy(), predicted)
    table = pd.DataFrame(matrices.reshape(len(PUBMED_LABELS), 4), columns=["TN", "FP", "FN", "TP"])
    table.insert(0, "Label", PUBMED_LABELS)
    name = f"pubmed_{rule}_counts"
    save_table(root, name, table)
    fig, axes = plt.subplots(3, 5, figsize=(13, 8), layout="constrained")
    for ax, label, matrix in zip(axes.flat, PUBMED_LABELS, matrices):
        fractions = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{value:,}",
                ha="center",
                va="center",
                color="white" if fractions[i, j] > 0.55 else "#12344a",
            )
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_title(label)
    key = axes.flat[-1]
    key.axis("off")
    key.text(
        0,
        0.5,
        "Cells show counts.\nColor shows each\nrow's proportion.\n\nTN     FP\nFN     TP",
        va="center",
    )
    fig.supxlabel("Predicted label")
    fig.supylabel("Actual label")
    fig.suptitle(f"PubMed  /  Test confusion matrices  ·  {rule} thresholds", weight="bold")
    _figure(root, name, fig)
    return table
