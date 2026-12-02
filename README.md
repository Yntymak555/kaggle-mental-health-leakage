# Data leakage and source confounding in Kaggle notebooks for mental-health text classification

Code, split assignments and run results for the paper *Data Leakage and Source Confounding in Kaggle Notebooks for
Mental-Health Text Classification*. We audited twelve popular Kaggle notebooks for mental-health text
classification (nine of the most-voted notebooks on the Sentiment Analysis for Mental Health dataset and the most-voted
classifier notebook of three other datasets), re-implemented eleven of them and ran each under up to four conditions:

| Condition | What changes |
|---|---|
| P0 | the notebook as published (same preprocessing, split call and seed, resampling, model, evaluation) |
| P1 | corrected protocol: stratified 70/10/20 split first (seed 42), every vectorizer, word list, resampler and augmentation fitted on the training part, selection on the validation part, the test part scored once |
| P2 | P1 after removing exact duplicates and keeping near-duplicate groups (character 5-gram TF-IDF, cosine >= 0.90) on one side of the split |
| P3 | SAMH only: whole source collections held out (bipolar, depression-Reddit, health-anxiety, suicidal-tweet and Dreaddit sources in the test part) |

## Contents

| Path | Contents |
|---|---|
| `src/` | one script per notebook (`p1_nb01.py` ... `p1_nb12.py`; transformers in `p1_gpu.py`), the reference logistic regression (`p1_new_lr.py`), source probe, summaries and checks; `p1_common.py` holds the splits, deduplication and metrics |
| `paper1_audit/notebooks_protocol.json` | transcription of every notebook: version, date, votes, licence, preprocessing, split call and seed, resampling, vectorizer, models, hyperparameters, printed metrics |
| `splits/` | row-level roles and source attribution (ids and labels only, no text) |
| `results/p1/` | one JSON per notebook and condition, `summary.csv`/`summary.json`, checks (`review_checks.json`, `review_train.json`, `facts.json`), per-row predictions in `pred/` and the run log `RUNLOG.md` |
| `paper1/` | Table 1 and Figure 1 as built from the results (`p1_table1.py`, `p1_figure.py`); Table 2 is a selection of `results/p1/summary.csv` |
| `results/p1/seed42_only/` | earlier RoBERTa runs with one seed, superseded by the three-seed runs reported in the paper |
| `run_all.sh` | all runs in order |

## Data

The datasets are not redistributed. `data_raw/download_data.sh` downloads them from Kaggle and checks them against
`data_raw/kaggle/SHA256SUMS.txt` (versions of 30 November 2026). The main dataset is Sentiment Analysis for Mental
Health (SAMH, 53,043 statements, ODbL); the other three audited datasets are Sentimental Analysis for Tweets
(gargmanas, GPL 2), Depression: Reddit Dataset (Cleaned) (infamouscoder, CC0) and the Suicidal Tweet Detection
Dataset (aunanya875, CC BY-NC-SA 4.0). Six more SAMH sources are downloaded only to recover the source of every SAMH
row. The Human Stress Prediction source (a copy of Dreaddit) was not downloaded; its 2,838 SAMH rows form one
contiguous block of the file and are attributed by position.

`src/p1_prepare.py` writes derived caches with text to `data/p1/`; that folder is not part of the repository.

## Split files (`splits/`)

`samh_meta.csv` has one row per non-empty SAMH statement (52,681 rows):

| Column | Meaning |
|---|---|
| `rid` | the unnamed index column of `Combined Data.csv` (0-based, 0-53042) |
| `status`, `y` | label as in the file and its class index |
| `keep` | False for rows removed as exact duplicates in P2 (first occurrence kept) |
| `exact_gid`, `comp` | exact-duplicate group (after lower-casing and whitespace normalisation) and near-duplicate component |
| `role_p1`, `role_p2`, `role_p3` | 0 training, 1 validation, 2 test, -1 not used |
| `source`, `match`, `match_sim`, `match_ambiguous`, `match_resolved_by` | recovered source collection and how it was matched (`exact`, `near`, `none`) |
| `block` | contiguous block of the file that the row lies in |

`depression_reddit_meta.csv`, `suicide_tweets_meta.csv` and `tweets_gargmanas_meta.csv` give the same for the other
datasets, with `pos` the 0-based row position in the original CSV. `nb05_sample.csv` lists the `rid` of the
20,000-row sample used by NB05.

Each `pred/*.npz` holds `ids` (rids or row positions of the test part), `y_true`, `y_pred` and `proba` per seed,
`labels`, `names` and `seeds`, so every number of the paper can be recomputed without re-training.

## Environment

CPU: Python 3.12.10 with `requirements.txt`, `python -m spacy download en_core_web_sm` and the NLTK stop-word list.
GPU: a separate environment with `requirements-gpu.txt` (one 8 GB GPU is enough). Deviations from the published code
forced by library changes (for example AdaBoost SAMME instead of SAMME.R, XGBoost `hist` instead of `gpu_hist`) are
listed at the top of `results/p1/RUNLOG.md` and in each run JSON.

## Licence

Code: MIT. The audited notebooks belong to their authors and are released on Kaggle under the Apache 2.0 licence.
`paper1_audit/notebooks_protocol.json` quotes the lines of their code needed to document each pipeline, and `src/`
re-implements the pipelines with attribution (author and notebook at the top of each `p1_nbXX.py`); the Apache 2.0
text is in `LICENSE-notebooks`. The datasets keep their own licences.
