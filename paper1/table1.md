| ID | Notebook (author handle) | Votes | Dataset | Model | Published | Patterns |
|---|---|---|---|---|---|---|
| NB01 | annastasy | 401 | SAMH | XGBoost on TF-IDF | acc. 0.808 | Dup, Select |
| NB02 | kingabzpro | 312 | SAMH, 3,000 rows, 4 classes | Llama-3.1-8B, QLoRA | acc. 0.913 | Dup |
| NB03 | sahityasetu | 298 | SAMH, 20,000 rows | Bernoulli NB | acc. 0.56 | Dup, Copy* |
| NB04 | muhammadfaizan65 | 223 | SAMH | LR on TF-IDF | acc. 0.868 | Dup, Copy |
| NB05 | yashuchauhan | 47 | SAMH, 20,000 rows | XGBoost on frozen BERT | acc. 0.94 | Dup, Copy, Select‡ |
| NB06 | mehakiftikhar | 259 | Tweets (gargmanas) | LSTM, no embedding layer | acc. 0.981 | Dup, Fit, NoTest |
| NB07 | infamouscoder | 57 | Reddit depression (infamouscoder) | RoBERTa-base | acc. 0.983 | Dup, NoTest |
| NB08 | supriyoain | 33 | Suicidal tweets (aunanya875) | XGBoost on counts | acc. 0.964 | Dup, Fit |
| NB09 | mesutssmn | 116 | SAMH | XGBoost on counts | acc. 0.75 | Dup, Fit, Select |
| NB10 | idowuadamo | 71 | SAMH | XGBoost on counts | acc. 0.78 | Dup, Fit†, Select |
| NB11 | anuragraj03 | 49 | SAMH | Random forest on TF-IDF | acc. 0.954 | Dup, Copy, Select |
| NB12 | shivams811 | 41 | SAMH, 6,000 rows | BERT-base | acc. 0.79 | Dup, Select |

Note. * SMOTE was applied before cross-validation, which inflates the cross-validated score only; † the tokenizer was fitted on all rows but used only to print the vocabulary size; ‡ the early stopping on the test split never fired (the best iteration was the last of 500 rounds).