# -*- coding: utf-8 -*-
"""NB10 idowuadamo/nlp-predictive-modelling-for-mental-health (SAMH, 7 classes).

    python -I src/p1_nb10.py [P0 P1 P2 P3]

Published: dropna -> clean_text, stop words (+u, im, c), SnowballStemmer -> the whole chain applied a SECOND time ->
split 90/10 rs=42 -> CountVectorizer(stop_words='english', 1-2, max_df .7, 50k) fit on train -> ROS(rs=42) on train ->
LogisticRegression(random_state=42) and XGB(1000 trees, lr .05, early stopping 5 rounds on the TEST split).
Reported: LR acc 0.76 / macro-F1 0.75; XGB acc 0.78 / macro-F1 0.76.
"""
import os
import re
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NB10"
N_JOBS = int(os.environ.get("P1_JOBS", "10"))
PUBLISHED = {"metric": "accuracy", "headline_model": "XGBClassifier", "test_n": 5269, "models": {
    "LogisticRegression": {"accuracy": 0.76, "macro_f1": 0.75, "weighted_f1": 0.76},
    "XGBClassifier": {"accuracy": 0.78, "macro_f1": 0.76, "weighted_f1": 0.77}},
    "per_class_f1_xgb": {"Anxiety": 0.82, "Bipolar": 0.84, "Depression": 0.71, "Normal": 0.9, "Personality disorder": 0.71, "Stress": 0.62, "Suicidal": 0.69}}
DEVIATIONS = ["XGB tree_method='gpu_hist' -> 'hist' on CPU; early_stopping_rounds moved from fit() to the constructor (xgboost>=2 API), same behaviour",
              "reported values are rounded to two decimals in the notebook output"]
STOP = C.STOP179 + ["u", "im", "c"]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+|\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def preprocess():
    cache = os.path.join(C.CACHE, "nb10_prep.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    import nltk
    stemmer = nltk.SnowballStemmer("english")

    def rm_sw(text):
        return " ".join(w for w in text.split(" ") if w not in STOP)

    def stem(text):
        return " ".join(stemmer.stem(w) for w in text.split(" "))

    def preprocess_data(text):
        return stem(rm_sw(clean_text(text)))

    df = C.load_samh()
    s = df["statement"].apply(clean_text).apply(rm_sw).apply(stem)
    s = s.apply(preprocess_data)
    out = pd.DataFrame({"status": df["status"], "clean": s}, index=df.index)
    out.to_pickle(cache)
    return out


def vectorizer():
    from sklearn.feature_extraction.text import CountVectorizer
    return CountVectorizer(stop_words="english", ngram_range=(1, 2), max_df=0.7, max_features=50_000)


def fit_models(Xtr, ytr, X_es, y_es, evals):
    from imblearn.over_sampling import RandomOverSampler
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier
    Xr, yr = RandomOverSampler(random_state=42).fit_resample(Xtr, ytr)
    out = {}
    t = C.Timer()
    lr = LogisticRegression(random_state=42).fit(Xr, yr)
    out["LogisticRegression"] = {"preds": [lr.predict(X) for X in evals], "probas": [lr.predict_proba(X) for X in evals],
                                 "info": {"fit_seconds": t(), "n_iter": int(np.max(lr.n_iter_))}}
    print(NB, "LR", t(), flush=True)
    t = C.Timer()
    xgb = XGBClassifier(n_estimators=1_000, learning_rate=0.05, tree_method="hist", early_stopping_rounds=5, n_jobs=N_JOBS)
    xgb.fit(Xr, yr, eval_set=[(X_es, y_es)], verbose=False)
    out["XGBClassifier"] = {"preds": [xgb.predict(X) for X in evals], "probas": [xgb.predict_proba(X) for X in evals],
                            "info": {"fit_seconds": t(), "best_iteration": int(xgb.best_iteration)}}
    print(NB, "XGB", t(), "best_iteration", xgb.best_iteration, flush=True)
    return out, int(Xr.shape[0])


def run_p0():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    t = C.Timer()
    d = preprocess()
    le = LabelEncoder().fit(d["status"])
    assert list(le.classes_) == C.SAMH_CLASSES
    y = le.transform(d["status"])
    X = d["clean"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    vec = vectorizer().fit(X_train)
    Xtr, Xte = vec.transform(X_train), vec.transform(X_test)
    res, nres = fit_models(Xtr, y_train, Xte, y_test, [Xte])                 # early stopping on the TEST split (as published)
    rec = C.p0_record(NB, y_test, {m: [r["preds"][0]] for m, r in res.items()}, list(range(7)), C.SAMH_CLASSES, "XGBClassifier",
                      PUBLISHED, {"split": "train_test_split(test_size=0.1, random_state=42)", "resampled_rows": nres,
                                  "xgb_best_iteration": res["XGBClassifier"]["info"]["best_iteration"], "early_stopping_on": "test split (as published)"},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))}, id_values=X_test.index.to_numpy(),
                      proba_by_model={m: [r["probas"][0]] for m, r in res.items()}, seeds=[42])
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: XGB acc {h['accuracy']:.4f} (published 0.78), macro-F1 {h['macro_f1']:.4f}; "
             f"LR acc {rec['models']['LogisticRegression']['test']['accuracy']:.4f} (published 0.76), {t()} s")


def fit_fn(tr, va, te, seed):
    vec = vectorizer().fit(tr["clean"])
    Xtr, Xva, Xte = vec.transform(tr["clean"]), vec.transform(va["clean"]), vec.transform(te["clean"])
    res, nres = fit_models(Xtr, tr["y"].to_numpy(), Xva, va["y"].to_numpy(), [Xva, Xte])   # early stopping on validation
    return {"models": {m: {"val_pred": r["preds"][0], "test_pred": r["preds"][1], "test_proba": r["probas"][1],
                           "info": {**r["info"], "resampled_rows": nres}} for m, r in res.items()}}


def run_cond(cond):
    d = preprocess().copy()
    d["y"] = [C.SAMH_CLASSES.index(s) for s in d["status"]]
    d["rid"] = d.index
    role = C.roles_for(C.samh_meta().loc[d.index], cond)
    C.run_condition(NB, cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, [None],
                    {"pipeline": "double preprocessing as published; CountVectorizer on train; ROS(rs=42) on train only; LR defaults; "
                                 "XGB early stopping on the validation part; model chosen on validation accuracy"},
                    DEVIATIONS, PUBLISHED, id_col="rid")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0", "P1", "P2", "P3"]:
        run_p0() if c == "P0" else run_cond(c)
