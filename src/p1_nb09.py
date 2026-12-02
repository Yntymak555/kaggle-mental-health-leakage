# -*- coding: utf-8 -*-
"""NB09 mesutssmn/sentiment-analysis-for-mental-health (SAMH, 7 classes).

    python -I src/p1_nb09.py [P0 P1 P2 P3]

Published: dropna -> 11 cleaning steps (lower, strip punctuation BEFORE the URL pattern, digits, ..., emoji,
NLTK stop words) -> the 1,000 rarest words of the FULL corpus removed -> spaCy lemmas -> split 75/25 rs=42 ->
A CountVectorizer(10k, 1-2) + XGB(400, depth 3, lr .09); B TF-IDF(2k, 1-3) + XGB(200, depth 5, lr .07);
C TF-IDF(2k, 1-3) + LGBM(200, depth 3, lr .06). Reported accuracy 0.75 for all three (macro-F1 .71/.71/.70).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NB09"
N_JOBS = int(os.environ.get("P1_JOBS", "8"))
MAP = {'Anxiety': 0, 'Normal': 1, 'Depression': 2, 'Suicidal': 3, 'Stress': 4, "Bipolar": 5, "Personality disorder": 6}
INV = {v: k for k, v in MAP.items()}
PUBLISHED = {"metric": "accuracy", "headline_model": "A_count_xgb", "test_n": 13171, "models": {
    "A_count_xgb": {"accuracy": 0.75, "macro_f1": 0.71, "weighted_f1": 0.75},
    "B_tfidf_xgb": {"accuracy": 0.75, "macro_f1": 0.71, "weighted_f1": 0.75},
    "C_tfidf_lgbm": {"accuracy": 0.75, "macro_f1": 0.70, "weighted_f1": 0.74}}}
DEVIATIONS = ["pandas 3 string regex forced through Python re (object dtype), as in pandas 2 (pyarrow/RE2 would treat \\w as ASCII)",
              "the 1,000 rarest words: ties among count-1 words are ordered by pandas 3 value_counts; the 2024 tie order cannot be checked",
              "spaCy en_core_web_sm 3.8.0 (2024: 3.7.x); emoji 2.16; LightGBM 4.7",
              "reported values are rounded to two decimals in the notebook output"]


def stage1():
    """Cleaning steps 1-11 (row-wise, no corpus statistics)."""
    cache = os.path.join(C.CACHE, "nb09_stage1.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    import emoji
    df = C.load_samh()
    s = df["statement"].astype(object)
    s = s.str.lower()
    s = s.str.replace(r'[^\w\s]', '', regex=True)
    s = s.str.replace("\n", '', regex=True)
    s = s.str.replace(r'\d', '', regex=True)
    s = s.str.replace(r'\[.*?\]', '', regex=True)
    s = s.str.replace(r'https?://\S+|www\.\S+', '', regex=True)
    s = s.str.replace(r'<.*?>+', '', regex=True)
    s = s.str.replace(r'\w*\d\w*', '', regex=True)
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()
    s = s.apply(lambda x: emoji.replace_emoji(x, replace=''))
    stop = C.STOP179
    s = s.apply(lambda x: " ".join(w for w in x.split() if w not in stop))
    out = pd.DataFrame({"status": df["status"], "s1": s}, index=df.index)
    out.to_pickle(cache)
    return out


_LEM = {}


def lemmatize(texts):
    """spaCy lemmas, cached by input string (identical inputs give identical outputs)."""
    path = os.path.join(C.CACHE, "nb09_lemma_cache.pkl")
    if not _LEM and os.path.exists(path):
        _LEM.update(pd.read_pickle(path))
    todo = sorted(set(t for t in texts if t not in _LEM))
    if todo:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        for t, doc in zip(todo, nlp.pipe(todo, batch_size=64, n_process=N_JOBS)):
            _LEM[t] = " ".join([tok.lemma_ for tok in doc])
        pd.to_pickle(dict(_LEM), path)
        print(NB, "lemmatized", len(todo), flush=True)
    return [_LEM[t] for t in texts]


def rare_words(texts):
    return pd.Series(" ".join(texts).split()).value_counts()[-1000:]


def drop_rare(texts, delete):
    d = set(delete.index)
    return [" ".join(w for w in x.split() if w not in d) for x in texts]


def configs():
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    return {
        "A_count_xgb": (lambda: CountVectorizer(max_df=1.0, max_features=10000, ngram_range=(1, 2)),
                        lambda: XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.09, n_jobs=N_JOBS)),
        "B_tfidf_xgb": (lambda: TfidfVectorizer(max_df=1.0, max_features=2000, ngram_range=(1, 3)),
                        lambda: XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.07, n_jobs=N_JOBS)),
        "C_tfidf_lgbm": (lambda: TfidfVectorizer(max_df=1.0, max_features=2000, ngram_range=(1, 3)),
                         lambda: LGBMClassifier(n_estimators=200, max_depth=3, learning_rate=0.06, verbose=-1, n_jobs=N_JOBS)),
    }


def fit_configs(tr_text, ytr, evals):
    out = {}
    for name, (mk_vec, mk_clf) in configs().items():
        t = C.Timer()
        vec = mk_vec()
        Xtr = vec.fit_transform(tr_text)
        clf = mk_clf().fit(Xtr, ytr)
        Xs = [vec.transform(e) for e in evals]
        out[name] = {"preds": [clf.predict(X) for X in Xs], "probas": [clf.predict_proba(X) for X in Xs],
                     "info": {"fit_seconds": t(), "features": len(vec.vocabulary_)}}
        print(NB, name, t(), "s", flush=True)
    return out


def run_p0():
    from sklearn.model_selection import train_test_split
    t = C.Timer()
    d = stage1()
    delete = rare_words(d["s1"].tolist())
    s = lemmatize(drop_rare(d["s1"].tolist(), delete))
    y = d["status"].map(MAP).to_numpy()
    X = pd.DataFrame({"statement": s, "rid": d.index.to_numpy()})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    res = fit_configs(X_train["statement"], y_train, [X_test["statement"]])
    to_c = np.vectorize(lambda v: C.SAMH_CLASSES.index(INV[int(v)]))
    perm = [MAP[c] for c in C.SAMH_CLASSES]          # proba columns -> canonical order
    yt = to_c(y_test)
    rec = C.p0_record(NB, yt, {m: [to_c(r["preds"][0])] for m, r in res.items()}, list(range(7)), C.SAMH_CLASSES, "A_count_xgb",
                      PUBLISHED, {"split": "train_test_split(test_size=0.25, random_state=42)", "rare_words_from": "full corpus (as published)",
                                  "rare_word_count_max": int(delete.max()), "features": {m: r["info"]["features"] for m, r in res.items()}},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))}, id_values=X_test["rid"].to_numpy(),
                      proba_by_model={m: [r["probas"][0][:, perm]] for m, r in res.items()}, seeds=[0])
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: A acc {h['accuracy']:.4f} (published 0.75), macro-F1 {h['macro_f1']:.4f}; "
             + ", ".join(f"{m} {rec['models'][m]['test']['accuracy']:.4f}" for m in res) + f", {t()} s")


def fit_fn(tr, va, te, seed):
    delete = rare_words(tr["s1"].tolist())                       # rare-word list from the training part only
    texts = {k: lemmatize(drop_rare(p["s1"].tolist(), delete)) for k, p in [("tr", tr), ("va", va), ("te", te)]}
    ytr = tr["y"].map(lambda c: MAP[C.SAMH_CLASSES[c]]).to_numpy()
    res = fit_configs(texts["tr"], ytr, [texts["va"], texts["te"]])
    to_c = np.vectorize(lambda v: C.SAMH_CLASSES.index(INV[int(v)]))
    perm = [MAP[c] for c in C.SAMH_CLASSES]
    return {"models": {m: {"val_pred": to_c(r["preds"][0]), "test_pred": to_c(r["preds"][1]), "test_proba": r["probas"][1][:, perm],
                           "info": r["info"]} for m, r in res.items()}}


def run_cond(cond):
    d = stage1().copy()
    d["y"] = [C.SAMH_CLASSES.index(s) for s in d["status"]]
    d["rid"] = d.index
    role = C.roles_for(C.samh_meta().loc[d.index], cond)
    C.run_condition(NB, cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, [None],
                    {"pipeline": "steps 1-11 row-wise; 1,000 rarest words from the TRAINING part only; spaCy lemmas; configs A, B, C with published "
                                 "hyper-parameters; configuration chosen on validation accuracy"},
                    DEVIATIONS, PUBLISHED, id_col="rid")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0", "P1", "P2", "P3"]:
        run_p0() if c == "P0" else run_cond(c)
