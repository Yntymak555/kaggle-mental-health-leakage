# -*- coding: utf-8 -*-
"""NB03 sahityasetu/sentiment-analysis-for-mental-health-monitoring (SAMH sample of 20,000, 7 classes).

    python -I src/p1_nb03.py [P0 P1 P2 P3]

Published: dropna -> sample 20,000 rs=1 -> spaCy en_core_web_sm (lower, strip punctuation, lemma, drop spaCy stop
words) -> split 95/5 rs=0 -> TF-IDF (1,2) max 500,000 fit on train -> SMOTE(rs=0) on train ->
GridSearchCV(BernoulliNB, alpha in {0.1,0.5,1,5,10}, cv=5, accuracy) on the SMOTE data -> test.
Reported: CV 0.809 (SMOTE inside CV folds), test accuracy 0.56, macro-F1 0.38.
"""
import os
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NB03"
N_JOBS = int(os.environ.get("P1_JOBS", "8"))
ALPHAS = [0.1, 0.5, 1.0, 5.0, 10.0]
PUBLISHED = {"metric": "accuracy", "headline_model": "BernoulliNB", "test_n": 1000, "cv_best_score_on_smote_data": 0.8089163642783213,
             "models": {"BernoulliNB": {"accuracy": 0.56, "macro_f1": 0.38, "weighted_f1": 0.51}},
             "per_class_f1": {"Anxiety": 0.42, "Bipolar": 0.07, "Depression": 0.55, "Normal": 0.7, "Personality disorder": 0.37, "Stress": 0.18, "Suicidal": 0.39}}
DEVIATIONS = ["spaCy en_core_web_sm 3.8.0 with spaCy 3.8 (the 2024 Kaggle image had 3.7.x); lemmas and stop flags may differ for a few tokens",
              "multiprocessing.Pool over np.array_split replaced by nlp.pipe(n_process); row order and per-text processing are unchanged"]


def sample_df():
    df = C.load_samh()
    return df.sample(n=20000, random_state=1)


def preprocess():
    cache = os.path.join(C.CACHE, "nb03_prep.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    import spacy
    nlp = spacy.load("en_core_web_sm")
    d = sample_df()
    tr = str.maketrans("", "", string.punctuation)
    texts = [t.lower().translate(tr) for t in d["statement"]]
    out = []
    for doc in nlp.pipe(texts, batch_size=64, n_process=N_JOBS):
        out.append(" ".join(tok.lemma_ for tok in doc if not tok.is_stop))
    d = d.assign(processed=out)[["status", "processed"]]
    d.to_pickle(cache)
    return d


def run_p0():
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import BernoulliNB
    from imblearn.over_sampling import SMOTE
    t = C.Timer()
    d = preprocess()
    X_train, X_test, y_train, y_test = train_test_split(d["processed"], d["status"], test_size=0.05, random_state=0)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500000)
    vec.fit(X_train)
    Xtr, Xte = vec.transform(X_train), vec.transform(X_test)
    Xr, yr = SMOTE(random_state=0).fit_resample(Xtr, y_train)
    gs = GridSearchCV(estimator=BernoulliNB(), param_grid={"alpha": ALPHAS}, cv=5, scoring="accuracy", n_jobs=5)
    gs.fit(Xr, yr)
    best = gs.best_estimator_
    best.fit(Xr, yr)
    pred = best.predict(Xte)
    yt = np.array([C.SAMH_CLASSES.index(s) for s in y_test])
    yp = np.array([C.SAMH_CLASSES.index(s) for s in pred])
    rec = C.p0_record(NB, yt, {"BernoulliNB": [yp]}, list(range(7)), C.SAMH_CLASSES, "BernoulliNB", PUBLISHED,
                      {"split": "train_test_split(test_size=0.05, random_state=0)", "tfidf_features": len(vec.vocabulary_),
                       "best_alpha": gs.best_params_["alpha"], "cv_best_score_on_smote_data": float(gs.best_score_),
                       "cv_scores": dict(zip(map(str, ALPHAS), map(float, gs.cv_results_["mean_test_score"]))),
                       "smote_rows": int(Xr.shape[0])},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))},
                      id_values=X_test.index.to_numpy(), proba_by_model={"BernoulliNB": [best.predict_proba(Xte)]}, seeds=[0],
                      extra={"cv_published_vs_reproduced": {"published": PUBLISHED["cv_best_score_on_smote_data"], "reproduced": float(gs.best_score_)}})
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: acc {h['accuracy']:.4f} (published 0.56), macro-F1 {h['macro_f1']:.4f}, CV {gs.best_score_:.4f} (published 0.809), {t()} s")


def fit_fn(tr, va, te, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import BernoulliNB
    from sklearn.model_selection import GridSearchCV
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=500000)
    Xtr = vec.fit_transform(tr["processed"])
    Xva, Xte = vec.transform(va["processed"]), vec.transform(te["processed"])
    ytr = tr["y"].to_numpy()
    Xr, yr = SMOTE(random_state=0).fit_resample(Xtr, ytr)
    val_acc = {}
    models = {}
    for a in ALPHAS:
        m = BernoulliNB(alpha=a).fit(Xr, yr)
        val_acc[a] = float((m.predict(Xva) == va["y"].to_numpy()).mean())
        models[a] = m
    best_a = max(ALPHAS, key=lambda a: val_acc[a])
    m = models[best_a]
    # corrected CV estimate: SMOTE refitted inside each fold (imblearn Pipeline), same grid, training part only
    pipe = Pipeline([("smote", SMOTE(random_state=0)), ("bnb", BernoulliNB())])
    gs = GridSearchCV(pipe, {"bnb__alpha": ALPHAS}, cv=5, scoring="accuracy", n_jobs=5).fit(Xtr, ytr)
    info = {"alpha_selected_on_val": best_a, "val_accuracy_by_alpha": {str(k): v for k, v in val_acc.items()},
            "corrected_cv_best_score": float(gs.best_score_), "corrected_cv_best_alpha": gs.best_params_["bnb__alpha"],
            "smote_rows": int(Xr.shape[0]), "tfidf_features": len(vec.vocabulary_)}
    return {"models": {"BernoulliNB": {"val_pred": m.predict(Xva), "test_pred": m.predict(Xte),
                                       "test_proba": m.predict_proba(Xte), "info": info}}}


def run_cond(cond):
    d = preprocess().copy()
    d["y"] = [C.SAMH_CLASSES.index(s) for s in d["status"]]
    d["rid"] = d.index
    role = C.roles_for(C.samh_meta().loc[d.index], cond)
    C.run_condition(NB, cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, [None],
                    {"data": "the published 20,000-row sample (rs=1); each sampled row keeps its role from the canonical split",
                     "pipeline": "TF-IDF (1,2) 500k on train -> SMOTE(rs=0) on train -> BernoulliNB, alpha chosen on validation accuracy; "
                                 "corrected CV (SMOTE inside folds) reported as info"},
                    DEVIATIONS, PUBLISHED, id_col="rid")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0", "P1", "P2", "P3"]:
        run_p0() if c == "P0" else run_cond(c)
