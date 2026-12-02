# -*- coding: utf-8 -*-
"""NB11 anuragraj03/mental-health-sentiment-analysis (SAMH, 7 classes).

    python -I src/p1_nb11.py [P0 P1 P2 P3]

Published: dropna -> resample EVERY class with replacement to the majority count (16,343) on the whole data
(114,401 rows, 70,887 duplicates) -> letters/digits only, PorterStemmer -> split 80/20 rs=42 -> TF-IDF defaults ->
RandomForest, AdaBoost (SAMME.R), ExtraTrees, LogisticRegression, all defaults, no random_state.
Reported test accuracy: RF 0.9538 (saved as the final model), AdaBoost 0.6598, ExtraTrees 0.9526, LR 0.8750.
random_state was not set, so the tree ensembles run with 5 seeds (0-4); LR (lbfgs) is deterministic.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NB11"
N_JOBS = int(os.environ.get("P1_JOBS", "12"))
SEEDS = [int(s) for s in os.environ.get("P1_NB11_SEEDS", "0,1,2,3,4").split(",")]
PUBLISHED = {"metric": "accuracy", "headline_model": "RandomForest", "test_n": 22881, "models": {
    "RandomForest": {"accuracy": 0.9538481709715484}, "AdaBoost": {"accuracy": 0.6598050784493684},
    "ExtraTrees": {"accuracy": 0.952580743848608}, "LogisticRegression": {"accuracy": 0.8749617586643941}},
    "train_accuracy": {"RandomForest": 0.9997705419580419, "AdaBoost": 0.6638658216783216, "ExtraTrees": 0.9997705419580419, "LogisticRegression": 0.9048841783216783}}
DEVIATIONS = ["AdaBoostClassifier: algorithm SAMME.R was removed in scikit-learn 1.6; SAMME (the only algorithm in 1.8) is used",
              "random_state unset in the notebook: tree ensembles run with random_state 0-4, mean and spread reported"]


def stem_all():
    cache = os.path.join(C.CACHE, "nb11_prep.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    from nltk.stem import PorterStemmer
    pt = PorterStemmer()

    def prep(x):
        text = re.sub(r'[^a-zA-Z0-9\s]', '', x.lower())
        return " ".join(pt.stem(i.lower()) for i in text.split())

    df = C.load_samh()
    out = pd.DataFrame({"status": df["status"], "stem": df["statement"].apply(prep)}, index=df.index)
    out.to_pickle(cache)
    return out


def resmpl(df):
    """The notebook's resampling (sklearn.utils.resample, rs=42 for every class), on whatever rows it is given."""
    from sklearn.utils import resample
    max_count = df["status"].value_counts().max()
    parts = []
    for status in df["status"].unique():
        df_class = df[df["status"] == status]
        if len(df_class) < max_count:
            parts.append(resample(df_class, replace=True, n_samples=max_count, random_state=42))
        else:
            parts.append(df_class)
    return pd.concat(parts)


def make(name, seed):
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    return {"RandomForest": lambda: RandomForestClassifier(random_state=seed, n_jobs=N_JOBS),
            "AdaBoost": lambda: AdaBoostClassifier(random_state=seed),
            "ExtraTrees": lambda: ExtraTreesClassifier(random_state=seed, n_jobs=N_JOBS),
            "LogisticRegression": lambda: LogisticRegression()}[name]()


MODELS = ["RandomForest", "AdaBoost", "ExtraTrees", "LogisticRegression"]
_LR_CACHE = {}


def fit_models(Xtr, ytr, evals, seed, key):
    out = {}
    for name in MODELS:
        if name == "LogisticRegression" and key in _LR_CACHE:
            out[name] = _LR_CACHE[key]
            continue
        t = C.Timer()
        m = make(name, seed).fit(Xtr, ytr)
        out[name] = {"preds": [m.predict(X) for X in evals], "probas": [m.predict_proba(X) for X in evals],
                     "info": {"fit_seconds": t(), "train_accuracy": float((m.predict(Xtr) == ytr).mean())}}
        print(NB, name, "seed", seed, t(), "s", flush=True)
        if name == "LogisticRegression":
            _LR_CACHE[key] = out[name]
    return out


def run_p0():
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    t = C.Timer()
    d = stem_all()
    r = resmpl(d)
    dup = int(r.index.duplicated().sum())
    x, y = r["stem"], r["status"]
    rid = r.index.to_numpy()
    idx = np.arange(len(r))
    x_train, x_test, y_train, y_test, i_tr, i_te = train_test_split(x, y, idx, random_state=42, test_size=0.2)
    vec = TfidfVectorizer()
    Xtr = vec.fit_transform(x_train)
    Xte = vec.transform(x_test)
    ytr = np.array([C.SAMH_CLASSES.index(s) for s in y_train])
    yte = np.array([C.SAMH_CLASSES.index(s) for s in y_test])
    preds, probas, train_acc = {m: [] for m in MODELS}, {m: [] for m in MODELS}, {m: [] for m in MODELS}
    for s in SEEDS:
        res = fit_models(Xtr, ytr, [Xte], s, "P0")
        for m in MODELS:
            preds[m].append(res[m]["preds"][0])
            probas[m].append(res[m]["probas"][0])
            train_acc[m].append(res[m]["info"]["train_accuracy"])
    tr_rids = set(rid[i_tr])
    in_train = np.array([q in tr_rids for q in rid[i_te]])
    rec = C.p0_record(NB, yte, preds, list(range(7)), C.SAMH_CLASSES, "RandomForest", PUBLISHED,
                      {"split": "train_test_split(random_state=42, test_size=0.2) after whole-data resampling", "tfidf_features": len(vec.vocabulary_),
                       "rows_after_resampling": int(len(r)), "duplicate_rid_rows_after_resampling": dup},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))}, id_values=rid[i_te], proba_by_model=probas,
                      extra={"train_accuracy": {m: v for m, v in train_acc.items()},
                             "copy_analysis": {"test_rows": int(len(i_te)), "test_rows_with_a_copy_of_same_statement_in_train": int(in_train.sum())}},
                      seeds=SEEDS)
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: RF acc {h['accuracy']:.4f} (published 0.9538) mean of seeds {SEEDS}; "
             + ", ".join(f"{m} {rec['models'][m]['test']['accuracy']:.4f}" for m in MODELS) + f"; {int(in_train.sum())}/{len(i_te)} test rows have a copy in train; {t()} s")


def fit_fn_factory(cond):
    def fit_fn(tr, va, te, seed):
        from sklearn.feature_extraction.text import TfidfVectorizer
        trr = resmpl(tr)                                    # resampling on the training part only
        vec = TfidfVectorizer()
        Xtr = vec.fit_transform(trr["stem"])
        Xva, Xte = vec.transform(va["stem"]), vec.transform(te["stem"])
        res = fit_models(Xtr, trr["y"].to_numpy(), [Xva, Xte], seed, cond)
        return {"models": {m: {"val_pred": r["preds"][0], "test_pred": r["preds"][1], "test_proba": r["probas"][1],
                               "info": {**r["info"], "train_rows_after_resampling": int(len(trr))}} for m, r in res.items()}}
    return fit_fn


def run_cond(cond):
    d = stem_all().copy()
    d["y"] = [C.SAMH_CLASSES.index(s) for s in d["status"]]
    d["rid"] = d.index
    role = C.roles_for(C.samh_meta().loc[d.index], cond)
    C.run_condition(NB, cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn_factory(cond), SEEDS,
                    {"pipeline": "split first; the notebook's per-class resampling on the training part only; TF-IDF defaults on resampled train; "
                                 "RF / AdaBoost(SAMME) / ExtraTrees (seeds 0-4) and LR; model chosen on validation accuracy (mean over seeds)"},
                    DEVIATIONS, PUBLISHED, id_col="rid")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0", "P1", "P2", "P3"]:
        run_p0() if c == "P0" else run_cond(c)
