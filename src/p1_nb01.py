# -*- coding: utf-8 -*-
"""NB01 annastasy/mental-health-sentiment-analysis-nlp-ml (SAMH, 7 classes).

    python -I src/p1_nb01.py [P0 P1 P2 P3]

Published pipeline: dropna -> num_of_characters / num_of_sentences on the raw statement -> lower ->
remove_patterns -> word_tokenize -> PorterStemmer -> split 80/20 rs=101 -> TF-IDF (1,2) max 50,000 fit on
train -> hstack the two raw counts -> RandomOverSampler(rs=101) on train -> BernoulliNB, DecisionTree,
LogisticRegression (liblinear L1 C=10), XGB (lr .2, depth 7, 500 trees). Reported: XGB acc 0.808.
"""
import os
import pickle
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

import p1_common as C

NB = "NB01"
N_JOBS = int(os.environ.get("P1_JOBS", "12"))
PUBLISHED = {"metric": "accuracy", "headline_model": "XGB", "test_n": 10537, "models": {
    "Bernoulli Naive Bayes": {"accuracy": 0.6412641169213249, "macro_f1": 0.59, "weighted_f1": 0.63},
    "Decision Tree": {"accuracy": 0.6182025244376957, "macro_f1": 0.56, "weighted_f1": 0.62},
    "Logistic Regression": {"accuracy": 0.7645439878523299, "macro_f1": 0.74, "weighted_f1": 0.76},
    "XGB": {"accuracy": 0.8081047736547404, "macro_f1": 0.79, "weighted_f1": 0.81}}}
DEVIATIONS = ["XGBClassifier tree_method='gpu_hist' (removed in xgboost>=2) -> tree_method='hist' on CPU (same histogram algorithm, CPU device)",
              "LogisticRegression(solver='liblinear', penalty='l1') multiclass: sklearn 1.8 removed the implicit one-vs-rest, so it is wrapped in OneVsRestClassifier (same OvR scheme)",
              "library versions differ from the Kaggle image of Aug 2024 (see library_versions)"]


def remove_patterns(text):
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def preprocess():
    cache = os.path.join(C.CACHE, "nb01_prep.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    import nltk
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize
    df = C.load_samh()
    df["num_of_characters"] = df["statement"].str.len()
    df["num_of_sentences"] = df["statement"].apply(lambda x: len(nltk.sent_tokenize(x)))
    df = df.rename(columns={"statement": "original_statement"})
    df["statement"] = df["original_statement"].str.lower()
    df["statement"] = df["statement"].apply(remove_patterns)
    df["tokens"] = df["statement"].apply(word_tokenize)
    stemmer = PorterStemmer()
    df["tokens_stemmed"] = df["tokens"].apply(lambda x: " ".join(stemmer.stem(str(t)) for t in x))
    out = df[["status", "tokens_stemmed", "num_of_characters", "num_of_sentences"]].copy()
    out.to_pickle(cache)
    return out


def classifiers(seed=101):
    from sklearn.naive_bayes import BernoulliNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from xgboost import XGBClassifier
    return {
        "Bernoulli Naive Bayes": BernoulliNB(alpha=0.1, binarize=0.0),
        "Decision Tree": DecisionTreeClassifier(max_depth=9, min_samples_split=5, random_state=seed),
        # sklearn>=1.8: liblinear no longer runs one-vs-rest by itself; OneVsRestClassifier reproduces the
        # OvR scheme that LogisticRegression(solver='liblinear') applied internally in sklearn 1.2-1.5
        "Logistic Regression": OneVsRestClassifier(LogisticRegression(solver="liblinear", l1_ratio=1, C=10, random_state=seed), n_jobs=7),
        "XGB": XGBClassifier(learning_rate=0.2, max_depth=7, n_estimators=500, random_state=seed, tree_method="hist",
                             n_jobs=N_JOBS),
    }


def features(train, others):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000)
    Xtr = vec.fit_transform(train["tokens_stemmed"])
    mats = [hstack([Xtr, csr_matrix(train[["num_of_characters", "num_of_sentences"]].values)]).tocsr()]
    for o in others:
        Xo = vec.transform(o["tokens_stemmed"])
        mats.append(hstack([Xo, csr_matrix(o[["num_of_characters", "num_of_sentences"]].values)]).tocsr())
    return mats, len(vec.vocabulary_)


def fit_all(Xtr, ytr, evals, seed=101, names=None):
    from imblearn.over_sampling import RandomOverSampler
    ros = RandomOverSampler(random_state=seed)
    Xr, yr = ros.fit_resample(Xtr, ytr)
    out = {}
    for name, clf in classifiers(seed).items():
        if names and name not in names:
            continue
        t = C.Timer()
        from joblib import parallel_config
        with parallel_config(backend="loky", max_nbytes=None):   # copies, not read-only memmaps (liblinear needs writable arrays)
            clf.fit(Xr, yr)
        out[name] = {"preds": [clf.predict(X) for X in evals], "probas": [clf.predict_proba(X) for X in evals],
                     "info": {"fit_seconds": t(), "resampled_rows": int(Xr.shape[0])}}
        print(NB, name, "fitted", t(), "s", flush=True)
    return out


def run_p0():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    t = C.Timer()
    df = preprocess()
    X = df[["tokens_stemmed", "num_of_characters", "num_of_sentences"]]
    le = LabelEncoder()
    y = le.fit_transform(df["status"].values)            # alphabetical = C.SAMH_CLASSES order
    assert list(le.classes_) == C.SAMH_CLASSES
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=101)
    (Xtr, Xte), nfeat = features(X_train, [X_test])
    res = fit_all(Xtr, y_train, [Xte], seed=101)
    labels = list(range(7))
    rec = C.p0_record(NB, y_test, {m: [r["preds"][0]] for m, r in res.items()}, labels, C.SAMH_CLASSES, "XGB",
                      PUBLISHED, {"split": "train_test_split(test_size=0.2, random_state=101)", "tfidf_features": nfeat,
                                  "resampled_train_rows": res["XGB"]["info"]["resampled_rows"]},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))},
                      id_values=X_test.index.to_numpy(), proba_by_model={m: [r["probas"][0]] for m, r in res.items()},
                      seeds=[101])
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: XGB acc {h['accuracy']:.4f} (published 0.8081), macro-F1 {h['macro_f1']:.4f}, {t()} s")


def fit_fn(tr, va, te, seed):
    (Xtr, Xva, Xte), nfeat = features(tr, [va, te])
    res = fit_all(Xtr, tr["y"].to_numpy(), [Xva, Xte], seed=101)
    return {"models": {m: {"val_pred": r["preds"][0], "test_pred": r["preds"][1], "test_proba": r["probas"][1],
                           "info": r["info"]} for m, r in res.items()}, "info": {"tfidf_features": nfeat}}


def run_cond(cond):
    df = preprocess()
    df["y"] = [C.SAMH_CLASSES.index(s) for s in df["status"]]
    meta = C.samh_meta().loc[df.index]
    role = C.roles_for(meta, cond)
    df["rid"] = df.index
    C.run_condition(NB, cond, df, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, [None],
                    {"pipeline": "as P0 (preprocessing, TF-IDF (1,2) 50k + 2 raw counts, ROS rs=101, 4 classifiers with published hyper-parameters)",
                     "selection": "classifier chosen on validation accuracy (the notebook picked XGB by test accuracy)"},
                    DEVIATIONS, PUBLISHED, id_col="rid")


if __name__ == "__main__":
    conds = sys.argv[1:] or ["P0", "P1", "P2", "P3"]
    for c in conds:
        if c == "P0":
            run_p0()
        else:
            run_cond(c)
