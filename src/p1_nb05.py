# -*- coding: utf-8 -*-
"""NB05 yashuchauhan/mental-health-eda-modelling-bert-94-accuracy (SAMH sample of 20,000, 7 classes).

    python -I src/p1_nb05.py sample          # writes data/p1/nb05_sample.csv (rids of the published sample)
    <venv>/python -I src/p1_nb05_embed.py    # frozen BERT pooled embeddings
    python -I src/p1_nb05.py [P0 P1 P2 P3]

Published: dropna -> labels coded by frequency -> sample 20,000 rs=2024 -> each minority class resampled WITH
replacement to the majority count (6,140; rs=22) BEFORE the split -> split 80/20 rs=42 -> frozen BERT pooled
output (TF-Hub, seq 128) -> XGB(lr .05, 500 trees, reg_alpha .5) with eval_set = TEST and early stopping 10.
Reported accuracy 0.94, macro-F1 0.94 on 8,596 test rows.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NB05"
N_JOBS = int(os.environ.get("P1_JOBS", "12"))
PUBLISHED = {"metric": "accuracy", "headline_model": "XGB_on_BERT", "test_n": 8596, "models": {
    "XGB_on_BERT": {"accuracy": 0.94, "macro_f1": 0.94, "weighted_f1": 0.94}},
    "per_class_f1": {"Normal": 0.93, "Depression": 0.85, "Suicidal": 0.88, "Anxiety": 0.98, "Bipolar": 0.98, "Stress": 0.98, "Personality disorder": 1.0}}
DEVIATIONS = ["TF-Hub BERT (TensorFlow) replaced by HF bert-base-uncased pooler_output (same original checkpoint, PyTorch, CPU, max_len 128)",
              "xgboost 3: early_stopping_rounds in the constructor; 'lambda_' is passed through and ignored as in the original",
              "reported values are rounded to two decimals in the notebook output"]


def label_order():
    df = C.load_samh()
    order = list(df["status"].value_counts().index)
    return {k: i for i, k in enumerate(order)}


def sample():
    df = C.load_samh()
    s = df.sample(n=20000, random_state=2024)
    return s


def write_sample():
    s = sample()
    pd.DataFrame({"rid": s.index.to_numpy()}).to_csv(os.path.join(C.CACHE, "nb05_sample.csv"), index=False)
    print("sample rids written", len(s))


def embeddings():
    z = np.load(os.path.join(C.CACHE, "nb05_emb.npz"))
    return pd.DataFrame(z["emb"], index=z["rid"]).groupby(level=0).first(), str(z["info"][0])


def xgb(early=True):
    from xgboost import XGBClassifier
    return XGBClassifier(alpha=0.5, lambda_=1.0, learning_rate=0.05, n_estimators=500,
                         early_stopping_rounds=10 if early else None, n_jobs=N_JOBS)


def oversample(d, ycol, rs=22):
    """resample(minority, replace=True, n_samples=majority_size, random_state=22) for every class but the majority."""
    from sklearn.utils import resample
    counts = d[ycol].value_counts()
    maj = counts.idxmax()
    parts = [d[d[ycol] == maj]]
    for c in sorted(counts.index):
        if c != maj:
            parts.append(resample(d[d[ycol] == c], replace=True, n_samples=int(counts.max()), random_state=rs))
    return pd.concat(parts, axis=0)


def run_p0():
    from sklearn.model_selection import train_test_split
    from sklearn.utils import resample
    t = C.Timer()
    lo = label_order()
    E, info = embeddings()
    s = sample()
    s = s.assign(code=s["status"].map(lo), rid=s.index)
    majority_size = int((s["code"] == 0).sum())
    parts = [s[s["code"] == 0]] + [resample(s[s["code"] == k], replace=True, n_samples=majority_size, random_state=22) for k in range(1, 7)]
    new = pd.concat(parts, axis=0).reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test_split(new[["rid"]], new["code"], test_size=0.2, random_state=42)
    Etr, Ete = E.loc[X_train["rid"]].to_numpy(), E.loc[X_test["rid"]].to_numpy()
    m = xgb().fit(Etr, y_train, eval_set=[(Ete, y_test)], verbose=False)
    inv = {v: k for k, v in lo.items()}
    to_c = np.vectorize(lambda v: C.SAMH_CLASSES.index(inv[int(v)]))
    perm = [lo[c] for c in C.SAMH_CLASSES]
    yt, yp = to_c(y_test.to_numpy()), to_c(m.predict(Ete))
    tr_rids = set(X_train["rid"])
    in_tr = X_test["rid"].isin(tr_rids).to_numpy()
    rec = C.p0_record(NB, yt, {"XGB_on_BERT": [yp]}, list(range(7)), C.SAMH_CLASSES, "XGB_on_BERT", PUBLISHED,
                      {"split": "train_test_split(test_size=0.2, random_state=42) after whole-sample oversampling", "majority_size": majority_size,
                       "rows_after_oversampling": int(len(new)), "embedding": info, "best_iteration": int(m.best_iteration),
                       "early_stopping_on": "test split (as published)"},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))}, id_values=X_test["rid"].to_numpy(),
                      proba_by_model={"XGB_on_BERT": [m.predict_proba(Ete)[:, perm]]}, seeds=[42],
                      extra={"copy_analysis": {"test_rows": int(len(in_tr)), "test_rows_whose_statement_row_is_also_in_train": int(in_tr.sum()),
                                               "acc_with_copy_in_train": float((yt[in_tr] == yp[in_tr]).mean()),
                                               "acc_without_copy_in_train": float((yt[~in_tr] == yp[~in_tr]).mean())}})
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: acc {h['accuracy']:.4f} (published 0.94), macro-F1 {h['macro_f1']:.4f}, best_iteration {m.best_iteration}; "
             f"{int(in_tr.sum())}/{len(in_tr)} test rows have a copy in train; {t()} s")


def fit_fn(tr, va, te, seed):
    E, _ = embeddings()
    trr = oversample(tr, "y")                                     # oversampling on the training part only
    Etr, Eva, Ete = (E.loc[x["rid"]].to_numpy() for x in (trr, va, te))
    m = xgb().fit(Etr, trr["y"].to_numpy(), eval_set=[(Eva, va["y"].to_numpy())], verbose=False)   # early stopping on validation
    return {"models": {"XGB_on_BERT": {"val_pred": m.predict(Eva), "test_pred": m.predict(Ete), "test_proba": m.predict_proba(Ete),
                                       "info": {"best_iteration": int(m.best_iteration), "train_rows_after_oversampling": int(len(trr))}}}}


def run_cond(cond):
    s = sample()
    d = pd.DataFrame({"status": s["status"], "rid": s.index.to_numpy()}, index=s.index)
    d["y"] = [C.SAMH_CLASSES.index(x) for x in d["status"]]
    role = C.roles_for(C.samh_meta().loc[d.index], cond)
    C.run_condition(NB, cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, [None],
                    {"data": "the published 20,000-row sample (rs=2024); each sampled row keeps its role from the canonical split",
                     "pipeline": "frozen BERT pooled embeddings; minority classes resampled with replacement (rs=22) on the training part only; "
                                 "XGB with published hyper-parameters, early stopping (10) on validation"},
                    DEVIATIONS, PUBLISHED, id_col="rid")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0", "P1", "P2", "P3"]:
        if c == "sample":
            write_sample()
        elif c == "P0":
            run_p0()
        else:
            run_cond(c)
