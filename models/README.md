# Model files and recovery

Keep matching artifacts from the same training run together. Git includes the three small training history CSVs and excludes the trained weights, vocabularies and threshold file. Load only trusted model files.

| Feature | Files under `models/` | Created by |
|---|---|---|
| Yelp MLP | `pipeline_yelp.joblib` | Notebook 03 |
| Yelp LSTM | `Word2vec_entraine.h5`, `lstm_yelp.keras` | Notebooks 02 and 04 |
| PubMed classification | `word2vec_pubmed.model`, `lstm_pubmed.keras`, `seuils_pubmed.json` | Notebook 06 |
| Google News comparison | `google_news_yelp.npz`, `lstm_google_news.keras` | Notebooks 03 and 05 |

Despite the file extension, `Word2vec_entraine.h5` is a Gensim Word2Vec model. The saved MLP includes its own vectors. The PubMed app loads the threshold JSON even when using the default 0.5 rule. Recalculate thresholds on validation data whenever the classifier is retrained.

## Resume an analysis

In notebooks 04–06, run the preparation cells with the original data, split and vocabulary. Replace the training cell with the corresponding reload snippet below and skip the following save cell. These snippets restore inference and plots. To continue optimization, use a separate training workflow.

### Notebook 04

```python
modele_lstm = ut.load_yelp_lstm(racine / "models/lstm_yelp.keras")
historique = pd.read_csv(racine / "models/lstm_yelp.history.csv")
temps_fit = float(historique.pop("training_seconds").iloc[0])
```

### Notebook 05

```python
modele_google = ut.load_yelp_lstm(racine / "models/lstm_google_news.keras")
historique_google = pd.read_csv(racine / "models/lstm_google_news.history.csv")
temps_fit = float(historique_google.pop("training_seconds").iloc[0])
```

### Notebook 06

```python
modele_pubmed = ut.charger_lstm_pubmed(racine / "models/lstm_pubmed.keras")
historique_pubmed = pd.read_csv(racine / "models/lstm_pubmed.history.csv")
temps_fit_pubmed = float(historique_pubmed.pop("training_seconds").iloc[0])
```

If you only need predictions, [launch the app](../README.md#run-the-app). Recreating Word2Vec can change the embedding order, so preserve the original vocabulary alongside the network.
