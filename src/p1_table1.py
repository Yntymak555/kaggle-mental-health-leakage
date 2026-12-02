# -*- coding: utf-8 -*-
"""Paper 1, Table 1: the audited notebooks and the leakage patterns found in their code.

Votes, dates and published numbers come from paper1_audit/notebooks_protocol.json (recorded 30.11.2026).
The pattern codes are assigned by hand from its 'leakage_flags' (flags whose detail starts with 'NOT present' or
'not applicable' are not counted); the reason for each code is kept in CODES below.
Writes paper1/table1.md.

    python -I src/p1_table1.py
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = json.load(open(os.path.join(ROOT, "paper1_audit", "notebooks_protocol.json"), encoding="utf-8"))

# id: (dataset, model, published metric, codes, reason)
ROWS = {
    "NB01": ("SAMH", "XGBoost on TF-IDF", "acc. 0.808", "Dup, Select", "no dedup; four models compared on the test split"),
    "NB02": ("SAMH, 3,000 rows, 4 classes", "Llama-3.1-8B, QLoRA", "acc. 0.913", "Dup", "no dedup; not re-run"),
    "NB03": ("SAMH, 20,000 rows", "Bernoulli NB", "acc. 0.56", "Dup, Copy*", "no dedup; SMOTE before cross-validation (test split untouched)"),
    "NB04": ("SAMH", "LR on TF-IDF", "acc. 0.868", "Dup, Copy", "no dedup; every row duplicated by augmentation before the split"),
    "NB05": ("SAMH, 20,000 rows", "XGBoost on frozen BERT", "acc. 0.94", "Dup, Copy, Select‡", "minority classes resampled before the split; test split used for early stopping"),
    "NB06": ("Tweets (gargmanas)", "LSTM, no embedding layer", "acc. 0.981", "Dup, Fit, NoTest", "tokenizer fitted on test texts; test split = validation split"),
    "NB07": ("Reddit depression (infamouscoder)", "RoBERTa-base", "acc. 0.983", "Dup, NoTest", "evaluation set reported as test; unseeded split"),
    "NB08": ("Suicidal tweets (aunanya875)", "XGBoost on counts", "acc. 0.964", "Dup, Fit", "count vectorizer fitted on all rows"),
    "NB09": ("SAMH", "XGBoost on counts", "acc. 0.75", "Dup, Fit, Select", "rare-word list from all rows; three configurations compared on the test split"),
    "NB10": ("SAMH", "XGBoost on counts", "acc. 0.78", "Dup, Fit†, Select", "test split used for early stopping; tokenizer on all rows only printed"),
    "NB11": ("SAMH", "Random forest on TF-IDF", "acc. 0.954", "Dup, Copy, Select", "oversampling before the split; model chosen on the test split"),
    "NB12": ("SAMH, 6,000 rows", "BERT-base", "acc. 0.79", "Dup, Select", "checkpoint chosen by test loss"),
}
by_id = {x["id"]: x for x in J}
lines = ["| ID | Notebook (author handle) | Votes | Dataset | Model | Published | Patterns |", "|---|---|---|---|---|---|---|"]
for i, (ds, model, pub, codes, _) in ROWS.items():
    x = by_id[i]
    handle = x["ref"].split("/")[0]
    lines.append("| %s | %s | %d | %s | %s | %s | %s |" % (i, handle, x["kaggle_record"]["votes"], ds, model, pub, codes))
note = ("\n\nNote. * SMOTE was applied before cross-validation, which inflates the cross-validated score only; "
        "† the tokenizer was fitted on all rows but used only to print the vocabulary size; ‡ the early stopping on the "
        "test split never fired (the best iteration was the last of 500 rounds).")
out = "\n".join(lines) + note
open(os.path.join(ROOT, "paper1", "table1.md"), "w", encoding="utf-8").write(out)
print(out)
print("votes total", sum(by_id[i]["kaggle_record"]["votes"] for i in ROWS))
