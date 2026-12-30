# NLP Text Prediction

[![Live Demo on Azure](https://img.shields.io/badge/Live_Demo-Azure_Container_Apps-0078D4?style=for-the-badge)](https://nlp-text-prediction-app.nicehill-20e3b8d0.francecentral.azurecontainerapps.io/)

**[Try the live app](https://nlp-text-prediction-app.nicehill-20e3b8d0.francecentral.azurecontainerapps.io/)** · Choose **Positive** and **Compare both** to see how the LSTM and MLP rate the same review. For a multilabel example, open **PubMed subjects** and try **Diabetes**. The first visit after an idle period may take longer while the container starts.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-28566D?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-DF6100?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-BB3441?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-linux%2Famd64-1769A6?logo=docker&logoColor=white)

**Which model predicts Yelp ratings most accurately?** On 9,473 Yelp reviews, an LSTM using the last 50 known words achieved **0.4777 stars of mean absolute error**. A multilayer perceptron (MLP) using average word vectors scored 0.5149. The ranking changes when each star rating receives equal weight.

A second experiment applies sequence modeling to **14 overlapping PubMed subjects**. The Streamlit app lets you compare the rating models on your own text and see how changing a classification threshold affects the labels assigned to an abstract.

[Run the app](#run-the-app) · [Yelp results](#yelp-rating-prediction) · [PubMed results](#pubmed-subject-classification) · [Notebooks](#reproduce-the-experiments) · [Azure deployment guide](docs/azure.md)

![Streamlit comparing the Yelp LSTM and MLP on the same positive review. Both predict five stars.](assets/screenshots/yelp.png)

## Yelp rating prediction

The experiment compares **30 fitted configurations and one median baseline** on the same test split. The app rounds each prediction to the nearest integer, using the even integer for exact ties, then clips it to the 1–5 scale. The table uses these displayed ratings. Lower mean absolute error (MAE) is better.

| Model | Rounded MAE (stars) | Exact matches | MAE with equal weight per rating |
|---|---:|---:|---:|
| [Yelp Word2Vec + LSTM](reports/results/yelp_04_errors.csv) | **0.4777** | **61.85%** | 0.6308 |
| [Google News Word2Vec + LSTM](reports/results/yelp_05_errors.csv) | 0.5008 | 59.41% | 0.6276 |
| [Yelp Word2Vec + MLP pipeline](reports/results/yelp_03_errors.csv) | 0.5149 | 57.12% | **0.6093** |

**Why the ranking changes.** Five-star reviews make up 3,976 of the 9,473 test examples. The Yelp LSTM gets 81.72% of them exactly right, but only 24.69% of three-star reviews. The last column averages the five rating-specific MAEs equally. Under that measure the MLP leads these three models. The app defaults to the Yelp LSTM because it minimizes error per review.

**What the comparison measures.** The Yelp LSTM matched 5,859 ratings and reduced rounded MAE by 7.2% relative to the refitted MLP pipeline. Its continuous MAE was 0.5088. The architecture, validation procedure and truncation also differ, so the improvement cannot be attributed to word order alone. Reusing the test set for model selection makes the ranking descriptive.

[All 31 entries and timings](reports/results/yelp_comparison.csv) · [Comparison chart](assets/figures/yelp_comparison.png) · [Yelp LSTM confusion matrix](assets/figures/yelp_04_errors.png) · [Training dashboard](assets/screenshots/training.png)

## PubMed subject classification

The network assigns each abstract 14 independent sigmoid scores. A label is selected when its probability **strictly exceeds** its threshold. An abstract can receive several labels or none. Macro F1 gives each subject equal weight.

| Split | Abstracts | Fixed threshold of 0.5 | Per-label thresholds | Change in percentage points |
|---|---:|---:|---:|---:|
| Validation | 4,017 | 0.7160 | 0.7493 | +3.33 |
| Test | 9,991 | 0.7162 | **0.7480** | +3.17 |

**The threshold experiment is exploratory.** The first test scores prompted the experiment. Thresholds were then selected on validation data from 0.05 to 0.95 in steps of 0.05. The reported differences use unrounded scores. A fresh sample would be needed to confirm the improvement independently.

For *Disciplines and occupations* (H), lowering the threshold from 0.5 to 0.2 recovered **543 additional positives** and introduced **1,158 additional false positives**. Recall rose from 7.59% to 52.39% while precision fell from 53.49% to 33.90%. The app keeps 0.5 as the default and offers the tuned thresholds for comparison.

[Macro F1](reports/results/pubmed_macro_f1.csv) · [Per-label results](reports/results/pubmed_by_label.csv) · [Fixed decisions](assets/figures/pubmed_fixed_counts.png) · [Tuned decisions](assets/figures/pubmed_tuned_counts.png)

<details>
<summary>Preview the PubMed classifier</summary>

![PubMed example with selected subjects, probabilities and thresholds](assets/screenshots/pubmed.png)

</details>

## How predictions work

```mermaid
flowchart LR
    R[English review] --> Y[Yelp tokenization]
    Y --> A[Average Yelp word vectors]
    A --> M[MLP]
    Y --> S[Last 50 known tokens]
    S --> L[Yelp LSTM]
    M --> D[Round and clip to 1–5 stars]
    L --> D
    P[PubMed abstract] --> T[Biomedical tokenization]
    T --> V[Last 209 known tokens]
    V --> B[PubMed LSTM]
    B --> F[14 sigmoid scores]
    F --> G[Apply fixed or per-label thresholds]
```

The [inference code](app/inference.py) checks that each LSTM's frozen embedding matrix matches the stored vocabulary. Unknown words are skipped. The app asks for more text if it recognizes no words. Short sequences are padded on the right and padding is masked.

## Run the app

**A fresh clone includes the dashboard, aggregate results and training histories.** Open **Model comparison** to explore the experiments without private weights. Interactive predictions require the [matching model files](models/README.md). The app does not download weights or train models on startup.

Use Python 3.12 from the repository root. On Windows, run these commands in PowerShell.

```powershell
py -3.12 -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install -r app/requirements.txt
.\.venv-app\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501). On macOS or Linux, use `python3.12` to create the environment and `.venv-app/bin/python` for the remaining commands.

- **Review rating** — Choose an English example or enter your own review. Select **Compare both** to see the raw predictions and rounded stars side by side.
- **PubMed subjects** — Enter an English abstract and compare the two decision rules.
- **Model comparison** — Explore rankings, training curves and confusion matrices. Download the scores as CSV.

## Reproduce the experiments

The two CSV files came from an academic NLP assignment. The repository excludes the original datasets and trained weights. See the [data guide](data/README.md) for filenames, schemas and split sizes. The [saved outputs](notebooks/) can be read directly on GitHub.

| Notebook | Question | Inputs |
|---|---|---|
| [01 · Classical regression](notebooks/01_yelp_classical_regression.ipynb) | How do counts, TF-IDF, feature selection and SVD compare? | Yelp CSV |
| [02 · Word2Vec](notebooks/02_yelp_word2vec_training.ipynb) | What relationships do Yelp vectors capture? | Yelp CSV |
| [03 · Pooled embeddings](notebooks/03_yelp_embedding_regression.ipynb) | Do TF-IDF weights or Google News vectors help? | Yelp CSV, 01 scores, 02 vectors, Google News |
| [04 · Yelp LSTM](notebooks/04_yelp_lstm.ipynb) | How does sequence modeling compare with the MLP? | Yelp CSV, 02 vectors, 03 scores |
| [05 · Google News LSTM](notebooks/05_yelp_google_news_lstm.ipynb) | Does transfer from news improve ratings? | Yelp CSV, 03 vector cache, 01/03/04 scores |
| [06 · Multilabel classification](notebooks/06_pubmed_multilabel_lstm.ipynb) | Which subjects benefit from threshold tuning? | PubMed CSV only |

<details>
<summary>Training setup, checkpoints and reproducibility</summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook
```

Run notebooks 01–05 in order, each in a fresh kernel. Notebook 06 is independent. Use a separate working copy for new experiments because training overwrites saved artifacts. The runs use seed 42. Timings depend on hardware, and floating-point results can vary across environments.

For a new experiment keep `RESUME_SCORES = False`. Notebooks 01 and 03 save scores after each group of three regressors. Enable reuse only after an interruption with unchanged data, code, settings and vectors. [Model recovery](models/README.md#resume-an-analysis) explains how to restore a trained network and its history.

The [latest exports](reports/results/) feed the dashboard. The [reference tables](reports/reference/) preserve the original course run. Fit and prediction times exclude vectorization except for the raw-text MLP pipeline.

</details>

## Testing and deployment

The [GitHub Actions workflow](.github/workflows/ci.yml) runs Pytest, checks formatting and lint with Ruff, and tests the Streamlit container without private weights. To run the Python checks locally in a separate Python 3.12 environment, use the following commands.

```bash
python -m pip install -r requirements/dev.txt
python -m pytest -q
ruff check app src tests
ruff format --check app src tests
```

The [live demo](https://nlp-text-prediction-app.nicehill-20e3b8d0.francecentral.azurecontainerapps.io/) runs on **Azure Container Apps** in France Central. Azure pulls a private Docker image from **GitHub Container Registry (GHCR)** containing both Yelp models and the PubMed classifier. Releases are manual and independent of GitHub Actions. The [deployment guide](docs/azure.md) explains how to build, publish and verify a release.

## Author

**Mostafa Harmoush** · This project grew out of an academic NLP assignment. I extended the experiments into a [modular Python codebase](src/), a [Streamlit application](app/), reproducible evaluation reports and a tested Docker image.
