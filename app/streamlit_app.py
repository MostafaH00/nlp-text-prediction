"""Run with streamlit run app/streamlit_app.py from the project directory."""

import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ.setdefault(name, "1")

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference as api

st.set_page_config(page_title="NLP Text Prediction", page_icon="✦", layout="wide")
st.markdown(
    """
<style>
.block-container {max-width:1060px;padding-top:3rem;padding-bottom:3rem}
[data-testid="stAppViewContainer"] {background:var(--background-color)}
.banner {background:radial-gradient(ellipse at 98% 20%,#195e5e,transparent 58%),#102c3c;
color:#fff;border-radius:22px;padding:2rem 2.2rem;margin:.5rem 0 1rem}
.banner h1 {color:white;font-size:clamp(1.7rem,4vw,2.7rem);letter-spacing:-.04em;padding:.35rem 0}
.banner p {color:#dae9ee;margin:0}
.eyebrow {color:#9eebd8;font-size:.73rem;font-weight:700;letter-spacing:.17em}
.stars {font-size:clamp(1.6rem,3vw,2.2rem);letter-spacing:.09em;color:#ffca66}
.rating {background:#123a46;color:#fff;border-radius:18px;padding:1.25rem 1.5rem;margin-bottom:.6rem}
.rating .raw {font-size:.92rem;color:#c1dfe1;margin-top:.4rem}
.score {font-size:3.6rem;font-weight:700;letter-spacing:-.05em;line-height:1.15;margin-top:.6rem}
.score small {font-size:1.2rem;opacity:.65}
[data-testid="stBaseButton-primary"] {background:#0b7066;border-color:#0b7066;color:white}
[data-testid="stBaseButton-primary"]:hover {background:#095951;border-color:#095951}
</style>
""",
    unsafe_allow_html=True,
)

REVIEWS = {
    "Positive": "Excellent food and very friendly staff!",
    "Mixed": "The food was okay, but the service was slow.",
    "Negative": "Terrible experience. I will never come back.",
}
ABSTRACTS = {
    "Diabetes": "We studied adults with type 2 diabetes who received insulin therapy. "
    "Blood glucose and glycated hemoglobin were measured at baseline and after six months.",
    "Imaging": "Magnetic resonance imaging of the brain was used to compare cortical thickness "
    "in patients with Alzheimer's disease and healthy controls.",
}


@st.cache_resource(max_entries=3, show_spinner=False)
def cached(kind: str, version: tuple) -> tuple:
    """Check that the files stayed unchanged throughout loading."""
    loaded = api.load(kind)
    if api.revision(kind) != version:
        raise ValueError("Model files changed during loading. Please retry.")
    return loaded


def fill(key: str, value: str) -> None:
    st.session_state[key] = value


def editor(key: str, label: str, examples: dict, hint: str) -> str:
    st.caption("Try an example or enter your own text in English.")
    buttons = st.columns(len(examples) + 1)
    for col, (name, sample) in zip(buttons, [*examples.items(), ("Clear", "")]):
        col.button(name, key=key + name, on_click=fill, args=(key, sample), width="stretch")
    return st.text_area(label, key=key, height=150, placeholder=hint, max_chars=12000).strip()


def predict(kind: str, text: str, tuned: bool = False):
    if not text:
        st.warning("Enter a review or an abstract first.")
        return None
    try:
        with st.spinner("Reading the text…"):
            bundle = cached(kind, api.revision(kind))
            if kind == "PubMed":
                return api.classify(text, bundle, tuned)
            return api.rating(text, bundle)
    except ValueError as exc:
        st.warning(str(exc))
    except (OSError, EOFError, KeyError, RuntimeError, ImportError):
        st.warning(
            "Model files are missing or being updated. Wait for the notebook to finish saving and retry."
        )
    return None


def rating_card(kind: str, result: tuple | None) -> None:
    rounded, raw, known, total = result or (0, 0, 0, 0)
    stars = "★" * rounded + "☆" * (5 - rounded)
    detail = f"Raw prediction · {raw:.3f}" if result else "Enter a review to see its score."
    st.markdown(
        f'<div class="rating"><div class="eyebrow">{kind} &nbsp; / &nbsp; PREDICTED RATING</div>'
        f'<div class="score">{rounded or "–"} <small>/ 5</small></div>'
        f'<div class="stars">{stars}</div><div class="raw">{detail}</div></div>',
        unsafe_allow_html=True,
    )
    if result:
        st.caption(f"{known} of {total} processed tokens recognized.")
        if kind == "LSTM" and known > 50:
            st.caption("The LSTM uses the last 50 known words.")


def reviews() -> None:
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.subheader("What rating fits this review?")
        text = editor("review", "Customer review", REVIEWS, "The service was wonderful…")
        available = all((api.MODELS / name).is_file() for name in api.FILES["LSTM"])
        choices = ["LSTM", "MLP", "Compare both"] if available else ["MLP"]
        kind = st.radio("Rating model", choices, horizontal=True)
        if not available:
            st.caption(
                "The LSTM option appears after notebook 04 saves its model. Refresh to check."
            )
        both = kind == "Compare both"
        action = st.button(
            "Compare ratings" if both else "Predict rating", type="primary", width="stretch"
        )
        if action and not text:
            st.warning("Enter a review first.")
        st.caption("LSTM reads a sequence of words. MLP uses the average of their word vectors.")
    with right:
        for model in ["LSTM", "MLP"] if both else [kind]:
            rating_card(model, predict(model, text) if action and text else None)
        st.caption(
            "Stars use the nearest integer from 1 to 5. Raw model outputs can fall outside this range."
        )


def abstracts() -> None:
    st.subheader("Which subjects does this abstract cover?")
    text = editor("abstract", "Abstract", ABSTRACTS, "We investigated the effects of…")
    tuned = st.checkbox("Use per-label thresholds (exploratory)", value=False)
    st.caption(
        "A subject is selected when its probability exceeds its threshold. The default is 50%."
    )
    if st.button("Classify abstract", type="primary"):
        table = predict("PubMed", text, tuned)
        if table is not None:
            labels = table.loc[table["Selected"], "Subject"].tolist()
            st.write("**Selected subjects**")
            st.write(" · ".join(labels) if labels else "No subject exceeded its threshold.")
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                height=530,
                column_config={
                    "Probability": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=1.0, format="percent"
                    ),
                    "Threshold": st.column_config.NumberColumn(format="percent"),
                },
            )
            st.caption(
                "Each category is scored independently. The 14 probabilities do not sum to one."
            )


RESULTS = api.ROOT / "reports" / "results"
FIGURES = api.ROOT / "assets" / "figures"
RUNS = {
    "Yelp LSTM": "lstm_yelp",
    "Google News LSTM": "lstm_google_news",
    "PubMed LSTM": "lstm_pubmed",
}


def training_curves(yelp: bool) -> None:
    name = st.selectbox("Network", list(RUNS)[:2] if yelp else ["PubMed LSTM"])
    path = api.MODELS / f"{RUNS[name]}.history.csv"
    if not path.is_file():
        st.info("The training history for this network is unavailable.")
        return
    data = pd.read_csv(path)
    data.index = pd.RangeIndex(1, len(data) + 1, name="Epoch")
    metric = "val_loss" if yelp else "val_f1_macro"
    best = data[metric].idxmin() if yelp else data[metric].idxmax()
    a, b, c = st.columns(3)
    a.metric("Selected epoch", f"{best} / {len(data)}")
    b.metric("Validation MAE" if yelp else "Validation macro F1", f"{data.at[best, metric]:.4f}")
    c.metric("Training time", f"{data['training_seconds'].iloc[0] / 60:.1f} min")
    metrics = (
        {"loss": "Continuous MAE (stars)"}
        if yelp
        else {"f1_macro": "Macro F1", "loss": "Binary cross-entropy"}
    )
    for column, title in metrics.items():
        st.write(f"**{title}**")
        series = data[[column, "val_" + column]].copy()
        series.columns = ["Training", "Validation"]
        st.line_chart(series, x_label="Epoch", color=["#08796d", "#d48329"], height=280)


def error_analysis(yelp: bool) -> None:
    if yelp:
        groups = {"Yelp LSTM": "04", "Google News LSTM": "05", "MLP pipeline": "03"}
        model = st.selectbox("Model", list(groups))
        stem = f"yelp_{groups[model]}_errors"
        table = pd.read_csv(RESULTS / f"{stem}.csv")
        count = table["Reviews"]
        exact = (table["Exact (%)"] * count).sum() / count.sum()
        worst = table.loc[table["MAE"].idxmax()]
        st.write(
            f"**{exact:.2f}%** of {count.sum():,} ratings matched exactly. "
            f"The largest mean error was **{worst['MAE']:.2f} stars** for "
            f"{int(worst['Rating'])}-star reviews."
        )
        st.caption(
            "Rows show true ratings. Positive bias means the model overestimates the rating."
        )
    else:
        rule = st.radio("Decision rule", ["Fixed", "Tuned"], horizontal=True)
        stem = f"pubmed_{rule.lower()}_counts"
        table = pd.read_csv(RESULTS / f"{stem}.csv")
        missed = table.loc[table["FN"].idxmax()]
        st.write(
            f"Most missed positives · **{api.PUBMED_CATEGORIES[missed['Label']]}** "
            f"({int(missed['FN']):,} abstracts)."
        )
        st.caption(
            "Each subject has its own binary decision. FP means an extra label and FN a missed label."
        )
    image = FIGURES / f"{stem}.png"
    if image.is_file():
        st.image(str(image), width="stretch")
    st.dataframe(table.round(3), hide_index=True, width="stretch")


def comparison() -> None:
    task = st.radio("Dataset", ["Yelp", "PubMed"], horizontal=True)
    yelp = task == "Yelp"
    prefix = "yelp" if yelp else "pubmed"
    live = (
        api.ROOT
        / "reports"
        / "results"
        / ("yelp_comparison.csv" if yelp else "pubmed_by_label.csv")
    )
    reference = api.ROOT / "reports" / "reference" / f"{prefix}.csv"
    use_live = live.is_file() and st.checkbox("Show latest notebook export", value=True)
    path = live if use_live else reference
    data = pd.read_csv(path)
    st.caption("Latest notebook export" if use_live else "Original experiment · reference results")
    if yelp:
        st.subheader("Rating accuracy")
        st.write(
            "Lower MAE means fewer stars of error. The same test set was used for model selection."
        )
        st.caption(
            "The raw-text pipeline includes preprocessing in its timing. Other models exclude it."
        )
    else:
        st.subheader("F1 by subject")
        st.write(
            "Higher F1 reflects a better balance of precision and recall. Threshold tuning was exploratory."
        )
    if use_live:
        view = st.segmented_control(
            "Analysis",
            ["Scores", "Training curves", "Errors"],
            default="Scores",
            key=f"analysis_{prefix}",
        )
        if view == "Training curves":
            training_curves(yelp)
            return
        if view == "Errors":
            try:
                error_analysis(yelp)
            except FileNotFoundError:
                st.info("The error tables for this run are unavailable.")
            return
    if yelp:
        data = data.sort_values("MAE")
        top = data.iloc[0]
        st.write(
            f"**{len(data)} entries including the median baseline** · Best MAE "
            f"**{top['MAE']:.4f}** with {top['Features']} and {top['Model']}."
        )
    else:
        a, b = st.columns(2)
        a.metric("Fixed threshold · macro F1", f"{data['Fixed F1'].mean():.4f}")
        b.metric("Tuned thresholds · macro F1", f"{data['Tuned F1'].mean():.4f}")
    chart = (FIGURES if use_live else reference.parent) / f"{prefix}_comparison.png"
    if chart.is_file():
        st.image(str(chart), width="stretch")
    st.dataframe(data.round(4), hide_index=True, width="stretch")
    st.download_button(
        "Download scores", data.to_csv(index=False), file_name=path.name, mime="text/csv"
    )


st.markdown(
    """
<div class="banner"><span class="eyebrow">NATURAL LANGUAGE PROCESSING &nbsp; / &nbsp; MOSTAFA HARMOUSH</span>
<h1>Text prediction lab</h1><p>Estimate a star rating, explore research topics or compare models.</p></div>
""",
    unsafe_allow_html=True,
)
pages = {"Review rating": reviews, "PubMed subjects": abstracts, "Model comparison": comparison}
page = st.segmented_control(
    "Explore", list(pages), default="Review rating", label_visibility="collapsed"
)
st.space("small")
pages[page or "Review rating"]()
