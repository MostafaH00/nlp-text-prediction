# Data used in the experiments

The two files were supplied with the original NLP coursework. Their upstream release identifiers and redistribution terms were not included in the project. The filenames below identify the exact inputs expected by [the loaders](../src/preprocessing.py). Obtain authorized copies from the course provider before reproducing the experiments. Git excludes the raw files. The public notebooks omit source excerpts. Rerunning them restores these outputs. Review the diff before committing, including HTML tables and token sequences. See the [NCBI copyright notice](https://www.ncbi.nlm.nih.gov/home/about/policies/) for information about abstracts.

| File in this directory | Format | Fields used |
|---|---|---|
| `yelp-text-by-stars.csv` | Semicolon, ISO-8859-1 | `Stars`, `Text` |
| `PubMed-multi-label-dataset.csv` | Comma, UTF-8 with optional BOM | `abstractText` and 14 binary columns in the order `A B C D E F G H I J L M N Z` |

## Yelp

Of 47,371 rows, one duplicate, two placeholder texts and three reviews without usable tokens were removed. The 47,365 remaining reviews split into 37,892 training and 9,473 test reviews, stratified by rating. Word2Vec learned from all training texts. The LSTM used 34,102 for fitting and 3,790 for validation.

Notebook 03 uses Gensim's `word2vec-google-news-300` resource. If the local vocabulary cache is absent or incompatible, Gensim may download the full archive. The app does not require Google News vectors.

## PubMed

After removing 76 duplicate rows, 49,924 abstracts remained, including 361 without active labels. The split grouped identical token sequences and used multilabel stratification. The development set contained 39,933 articles and the test set 9,991. Word2Vec and the 209-token length limit were learned on the development texts. The LSTM used 35,916 articles for fitting and 4,017 for validation, grouping identical encoded inputs.

[Experiment order](../README.md#reproduce-the-experiments) · [Required model files](../models/README.md)
