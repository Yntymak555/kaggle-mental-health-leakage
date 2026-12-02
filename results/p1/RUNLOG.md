# Paper 1 run log (leakage audit of Kaggle notebooks)

Machine: Windows 11, 32 logical CPUs, 34 GB RAM, RTX 4060 8 GB.
CPU work: system Python 3.12 (pandas 3.0, scikit-learn 1.8, xgboost 3.4, imbalanced-learn 0.14, nltk 3.10, spaCy 3.8 + en_core_web_sm 3.8.0, lightgbm 4.7).
Torch work (NB05 embeddings, NB06 LSTM) ran on the CPU with the GPU venv (torch 2.6, transformers 5.17); the GPU was not used.
Data: zips checked against SHA256SUMS.txt and extracted to data_raw/kaggle/extracted/<zip name>/ (src/p1_extract.py).
Preparation (src/p1_prepare.py, 14:20-14:28, ~4 min): duplicates, canonical P1/P2/P3 roles, SAMH source recovery -> results/p1/data_prep.json.
Every timing below is wall-clock under shared CPU load (several jobs ran in parallel).

## Deviations from the published code (also stored in each run JSON)

- All: NLTK stop words = the 179-word 2024 list (nltk_data 2026 adds 19 apostrophe contractions); library versions differ from the 2024 Kaggle images.
- NB01: XGB tree_method gpu_hist -> hist on CPU; LogisticRegression(liblinear, L1) wrapped in OneVsRestClassifier (sklearn 1.8 dropped implicit OvR).
- NB03, NB09: spaCy en_core_web_sm 3.8.0 instead of 3.7.x (NB03 TF-IDF vocabulary 457,721 vs published 456,995).
- NB04: augmentation emulated as exact copy (P0a); P0b (real back-translation) skipped, no offline MT model.
- NB05: TF-Hub BERT replaced by HF bert-base-uncased pooler_output (max_len 128, CPU); xgboost 3 API for early stopping.
- NB06: Keras model re-implemented in PyTorch (Keras initialisers, Adam eps 1e-7, Keras Tokenizer rules), CPU; no seed in the notebook -> seeds 42, 43, 44.
- NB08: tree_method exact to match xgboost 1.7 default ('hist' default of xgboost 3 recorded as a second P0 model, same accuracy).
- NB09: pandas 3 regex forced through Python re (object dtype); tie order of the 1,000 rarest words not checkable.
- NB10: gpu_hist -> hist; early_stopping_rounds in the constructor.
- NB11: AdaBoost SAMME instead of the removed SAMME.R (explains AdaBoost 0.557 vs 0.660); unset random_state -> seeds 0-4.
- NB07, NB12, ROBERTA_SAMH: plain PyTorch loop, fp16 autocast, dynamic padding.

## Runs (appended automatically by the scripts; wall-clock under shared CPU load)

- 2026-11-30 14:32 NB08 P0: acc 0.9580 (published 0.9636), macro-F1 0.9555, features 5149 (published 5149), 4.2 s
- 2026-11-30 14:32 NB08 P1: model XGBClassifier, acc 0.9188, macro-F1 0.9121, n_train 1249, n_test 357, 0.1 s
- 2026-11-30 14:32 NB08 P2: model XGBClassifier, acc 0.9579, macro-F1 0.9542, n_train 1243, n_test 356, 0.1 s
- 2026-11-30 14:34 NB03 P0: acc 0.5620 (published 0.56), macro-F1 0.3904, CV 0.8091 (published 0.809), 67.8 s
- 2026-11-30 14:34 NB03 P1: model BernoulliNB, acc 0.5346, macro-F1 0.3146, n_train 13895, n_test 4078, 11.8 s
- 2026-11-30 14:34 NB03 P2: model BernoulliNB, acc 0.5291, macro-F1 0.2781, n_train 13832, n_test 3929, 10.8 s
- 2026-11-30 14:34 NB03 P3: model BernoulliNB, acc 0.4822, macro-F1 0.2412, n_train 11993, n_test 5996, 8.6 s
- 2026-11-30 14:35 NB04 P0a: acc 0.8666 (published 0.8679), macro-F1 0.8679, best C 100, 16904/21218 test rows have their twin in train, 135.1 s
- 2026-11-30 14:35 NB04 P1: model LogisticRegression, acc 0.7570, macro-F1 0.7047, n_train 36876, n_test 10537, 22.3 s
- 2026-11-30 14:35 NB04 P2: model LogisticRegression, acc 0.7551, macro-F1 0.6909, n_train 35731, n_test 10209, 18.6 s
- 2026-11-30 14:36 NB04 P3: model LogisticRegression, acc 0.5978, macro-F1 0.4590, n_train 30751, n_test 15896, 18.2 s
- 2026-11-30 14:50 NB09 P0: A acc 0.7500 (published 0.75), macro-F1 0.7082; A_count_xgb 0.7500, B_tfidf_xgb 0.7527, C_tfidf_lgbm 0.7448, 870.0 s
- 2026-11-30 14:56 NB06 P0: acc 0.9703 mean of seeds [42, 43, 44] (published 0.9806), macro-F1 0.9550, maxlen 75 (published 75), max id+1 18978 (published 18978), 1069.8 s
- 2026-11-30 15:08 NB09 P1: model B_tfidf_xgb, acc 0.7458, macro-F1 0.7006, n_train 36876, n_test 10537, 1092.8 s
- 2026-11-30 15:08 NB06 P1: model LSTM_no_embedding, acc 0.9540, macro-F1 0.9303, n_train 7219, n_test 2063, 718.7 s
- 2026-11-30 15:17 NB06 P2: model LSTM_no_embedding, acc 0.9367, macro-F1 0.9023, n_train 7191, n_test 2055, 517.3 s
- 2026-11-30 15:17 NB05 P0: acc 0.9461 (published 0.94), macro-F1 0.9451, best_iteration 499; 6434/8596 test rows have a copy in train; 1082.2 s
- 2026-11-30 15:18 NB09 P2: model B_tfidf_xgb, acc 0.7457, macro-F1 0.6857, n_train 35731, n_test 10209, 617.0 s
- 2026-11-30 15:21 NB05 P1: model XGB_on_BERT, acc 0.6485, macro-F1 0.5322, n_train 14013, n_test 3966, 277.8 s
- 2026-11-30 15:25 NB09 P3: model B_tfidf_xgb, acc 0.5985, macro-F1 0.4657, n_train 30751, n_test 15896, 409.2 s
- 2026-11-30 15:28 NEW_LR P1: model TFIDF12_LR_balanced, acc 0.7894, macro-F1 0.7608, n_train 36876, n_test 10537, 190.8 s
- 2026-11-30 15:29 NB05 P2: model XGB_on_BERT, acc 0.6540, macro-F1 0.5226, n_train 13786, n_test 4000, 445.8 s
- 2026-11-30 15:31 NEW_LR P2: model TFIDF12_LR_balanced, acc 0.7869, macro-F1 0.7431, n_train 35731, n_test 10209, 179.5 s
- 2026-11-30 15:34 NEW_LR P3: model TFIDF12_LR_balanced, acc 0.5909, macro-F1 0.4815, n_train 30751, n_test 15896, 179.1 s
- 2026-11-30 15:35 NB10 P0: XGB acc 0.7755 (published 0.78), macro-F1 0.7528; LR acc 0.7656 (published 0.76), 2577.8 s
- 2026-11-30 15:35 NB05 P3: model XGB_on_BERT, acc 0.4698, macro-F1 0.3356, n_train 11952, n_test 6071, 365.5 s
- 2026-11-30 15:50 NEW_LR P3LOSO: pooled acc 0.4638, macro-F1 0.3543 over 6 classes, 7 folds, 980.8 s
- 2026-11-30 15:52 NB01 P0: XGB acc 0.8059 (published 0.8081), macro-F1 0.7890, 3599.7 s
- 2026-11-30 15:55 NB08 split sensitivity (10 split seeds): P0 acc 0.9454 +/- 0.0154, P1 0.9294 +/- 0.0152, P2 0.9399 +/- 0.0167, 21.6 s
- 2026-11-30 16:03 NB11 P0: RF acc 0.9522 (published 0.9538) mean of seeds [0, 1, 2, 3, 4]; RandomForest 0.9522, AdaBoost 0.5574, ExtraTrees 0.9512, LogisticRegression 0.8750; 17065/22881 test rows have a copy in train; 1657.1 s
- 2026-11-30 16:06 NB10 P1: model XGBClassifier, acc 0.7601, macro-F1 0.7275, n_train 36876, n_test 10537, 1880.8 s
- 2026-11-30 17:46 NB11 P1: model LogisticRegression, acc 0.7577, macro-F1 0.7159, n_train 36876, n_test 10537, 2393.1 s
- 2026-11-30 18:05 NB10 P2: model XGBClassifier, acc 0.7571, macro-F1 0.7025, n_train 35731, n_test 10209, 3560.8 s
- 2026-11-30 18:07 NB11 P2: model LogisticRegression, acc 0.7623, macro-F1 0.7105, n_train 35731, n_test 10209, 1263.0 s
- 2026-11-30 18:17 NB01 P1: model XGB, acc 0.8043, macro-F1 0.7864, n_train 36876, n_test 10537, 4251.2 s
- 2026-11-30 18:23 NB11 P3: model LogisticRegression, acc 0.5811, macro-F1 0.4856, n_train 30751, n_test 15896, 980.8 s
- 2026-11-30 18:31 NB10 P3: model XGBClassifier, acc 0.6204, macro-F1 0.5064, n_train 30751, n_test 15896, 1549.9 s
- 2026-11-30 18:42 NB12 P0: acc 0.7858 (published 0.79), macro-F1 0.7383 (published 0.75), chosen epoch 3 (published 4), 452.0 s
- 2026-11-30 18:48 NB12 P1: model BERT_finetuned, acc 0.7605, macro-F1 0.7252, n_train 9436, n_test 1169, 404.5 s
- 2026-11-30 18:51 NB01 P2: model XGB, acc 0.8025, macro-F1 0.7674, n_train 35731, n_test 10209, 2060.3 s
- 2026-11-30 18:55 NB12 P2: model BERT_finetuned, acc 0.7123, macro-F1 0.6849, n_train 9128, n_test 1213, 387.9 s
- 2026-11-30 19:01 NB12 P3: model BERT_finetuned, acc 0.6073, macro-F1 0.4994, n_train 8015, n_test 1790, 341.7 s
- 2026-12-01 01:59 NB07 P0: acc 0.9747 over split seed(s) [42] (published 0.9834), binary F1 0.9743 (published 0.9829), 494.2 s
- 2026-12-01 02:09 NB07 P1: model RoBERTa_finetuned, acc 0.9780, macro-F1 0.9780, n_train 5411, n_test 1547, 585.2 s
- 2026-12-01 02:26 NB07 P2: model RoBERTa_finetuned, acc 0.9712, macro-F1 0.9712, n_train 5355, n_test 1530, 1061.3 s
- 2026-12-01 02:36 NB01 P3: model XGB, acc 0.5818, macro-F1 0.4686, n_train 30751, n_test 15896, 2710.6 s
- 2026-12-01 02:49 ROBERTA_SAMH P2: model RoBERTa_finetuned, acc 0.8522, macro-F1 0.8324, n_train 35731, n_test 10209, 1302.9 s
- 2026-12-01 03:08 ROBERTA_SAMH P3: model RoBERTa_finetuned, acc 0.5957, macro-F1 0.4925, n_train 30751, n_test 15896, 1071.2 s
- 2026-12-01 12:31 ROBERTA_SAMH P2: model RoBERTa_finetuned, acc 0.8530, macro-F1 0.8314, n_train 35731, n_test 10209, 3841.8 s
- 2026-12-01 13:34 ROBERTA_SAMH P3: model RoBERTa_finetuned, acc 0.5941, macro-F1 0.4921, n_train 30751, n_test 15896, 3786.0 s

RoBERTa-base on SAMH was first run with seed 42 (lines above with 2026-12-01 02:49 and 03:08; files in results/p1/seed42_only/) and then with seeds 42, 43 and 44 (last two lines; these are the results reported).
