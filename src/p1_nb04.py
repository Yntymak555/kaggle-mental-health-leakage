# -*- coding: utf-8 -*-
"""NB04 muhammadfaizan65/sentiment-analysis-for-mental-health-nlp (SAMH, 7 classes).

    python -I src/p1_nb04.py [P0a P1 P2 P3]

Published: fillna('') -> clean_text + stop-word removal -> "back-translation" augmentation of EVERY row (TextBlob;
on failure the text itself is returned) -> concat (106,086 rows) -> clean again -> split 80/20 rs=42 ->
TF-IDF max 10,000 -> GridSearchCV(LogisticRegression(max_iter=1000), C in {.01,.1,1,10,100}, cv=5, accuracy).
Reported: accuracy 0.868, macro-F1 0.87 on 21,218 test rows.
P0a = augmented copy is an exact duplicate (what most likely ran). P0b (real back-translation) is not run:
no offline MT model is available here and TextBlob.translate no longer exists.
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

NB = "NB04"
N_JOBS = int(os.environ.get("P1_JOBS", "10"))
CS = [0.01, 0.1, 1, 10, 100]
PUBLISHED = {"metric": "accuracy", "headline_model": "LogisticRegression", "test_n": 21218, "best_C": 100,
             "models": {"LogisticRegression": {"accuracy": 0.867942313130361, "macro_f1": 0.87, "weighted_f1": 0.87}},
             "per_class_f1": {"Anxiety": 0.92, "Bipolar": 0.91, "Depression": 0.83, "Normal": 0.94, "Personality disorder": 0.83, "Stress": 0.87, "Suicidal": 0.78}}
DEVIATIONS = ["augmentation emulated as an exact copy (P0a); TextBlob.translate is removed and its silent except branch returns the input",
              "P0b (real en->fr->en back-translation) not run: no offline MT model available and 2 x 53k translations would need many GPU hours"]


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text


def preprocess():
    """Text after clean+stopwords, then (after the copy augmentation) clean+stopwords again. Row-wise, so the
    second pass is the same for the original and the copied half."""
    cache = os.path.join(C.CACHE, "nb04_prep.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    from nltk.tokenize import word_tokenize
    sw = set(C.STOP179)

    def prep(text):
        return " ".join(w for w in word_tokenize(text) if w not in sw)

    df = C.load_samh_raw()
    df["statement"] = df["statement"].fillna("")
    df["was_nan"] = df["statement"] == ""
    s1 = df["statement"].apply(clean_text).apply(prep)
    s2 = s1.apply(clean_text).apply(prep)
    out = pd.DataFrame({"status": df["status"], "s1": s1, "s2": s2, "was_nan": df["was_nan"]}, index=df.index)
    out.to_pickle(cache)
    return out


def lr(C_):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=1000, C=C_)


def run_p0a():
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    t = C.Timer()
    d = preprocess()
    # df = pd.concat([df, augmented_df]) with augmented = copy of the cleaned statement, then cleaned again
    full = pd.concat([d[["s2", "status"]], d[["s2", "status"]]])
    rid = np.concatenate([d.index.to_numpy(), d.index.to_numpy()])
    copy_flag = np.r_[np.zeros(len(d), int), np.ones(len(d), int)]
    X, y = full["s2"], full["status"]
    idx = np.arange(len(full))
    X_train, X_test, y_train, y_test, i_tr, i_te = train_test_split(X, y, idx, test_size=0.2, random_state=42)
    vec = TfidfVectorizer(max_features=10000)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)
    gs = GridSearchCV(LogisticRegression(max_iter=1000), {"C": CS}, cv=5, scoring="accuracy", n_jobs=N_JOBS)
    gs.fit(Xtr, y_train)
    best = gs.best_estimator_
    pred = best.predict(Xte)
    yt = np.array([C.SAMH_CLASSES.index(s) for s in y_test])
    yp = np.array([C.SAMH_CLASSES.index(s) for s in pred])
    tr_rids = set(rid[i_tr])
    twin_in_train = np.array([r in tr_rids for r in rid[i_te]])
    twin_stats = {"test_rows": int(len(i_te)), "test_rows_whose_twin_is_in_train": int(twin_in_train.sum()),
                  "acc_on_test_rows_with_twin_in_train": float((yt[twin_in_train] == yp[twin_in_train]).mean()),
                  "acc_on_test_rows_without_twin_in_train": float((yt[~twin_in_train] == yp[~twin_in_train]).mean()) if (~twin_in_train).any() else None,
                  "empty_statement_rows_in_test": int(d["was_nan"].to_numpy()[np.isin(d.index.to_numpy(), rid[i_te])].sum())}
    rec = C.p0_record(NB, yt, {"LogisticRegression": [yp]}, list(range(7)), C.SAMH_CLASSES, "LogisticRegression", PUBLISHED,
                      {"variant": "P0a exact-copy augmentation", "split": "train_test_split(test_size=0.2, random_state=42) on 106,086 rows",
                       "best_C": gs.best_params_["C"], "cv_scores": dict(zip(map(str, CS), map(float, gs.cv_results_["mean_test_score"]))),
                       "tfidf_features": len(vec.vocabulary_)},
                      DEVIATIONS, t(), {"rows_after_augmentation": int(len(full)), "train": int(len(y_train)), "test": int(len(y_test))},
                      id_values=rid[i_te], proba_by_model={"LogisticRegression": [best.predict_proba(Xte)]},
                      extra={"variant": "a", "twin_analysis": twin_stats, "copy_flag_test": copy_flag[i_te].tolist()[:0]}, seeds=[42])
    C.save_run(NB, "P0a", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0a: acc {h['accuracy']:.4f} (published 0.8679), macro-F1 {h['macro_f1']:.4f}, best C {gs.best_params_['C']}, "
             f"{twin_stats['test_rows_whose_twin_is_in_train']}/{twin_stats['test_rows']} test rows have their twin in train, {t()} s")


def fit_fn(tr, va, te, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from joblib import Parallel, delayed
    # augmentation (exact copy) applied to the training part only
    tr_aug = pd.concat([tr, tr])
    vec = TfidfVectorizer(max_features=10000)
    Xtr = vec.fit_transform(tr_aug["s2"])
    Xva, Xte = vec.transform(va["s2"]), vec.transform(te["s2"])
    ytr = tr_aug["y"].to_numpy()
    fitted = Parallel(n_jobs=len(CS))(delayed(lambda c: lr(c).fit(Xtr, ytr))(c) for c in CS)
    val_acc = {c: float((m.predict(Xva) == va["y"].to_numpy()).mean()) for c, m in zip(CS, fitted)}
    best_c = max(CS, key=lambda c: val_acc[c])
    m = fitted[CS.index(best_c)]
    return {"models": {"LogisticRegression": {"val_pred": m.predict(Xva), "test_pred": m.predict(Xte), "test_proba": m.predict_proba(Xte),
                                              "info": {"C_selected_on_val": best_c, "val_accuracy_by_C": {str(k): v for k, v in val_acc.items()},
                                                       "train_rows_after_copy_augmentation": int(len(tr_aug)), "tfidf_features": len(vec.vocabulary_)}}}}


def run_cond(cond):
    d = preprocess()
    d = d[~d["was_nan"]].copy()                      # P1+: the 362 empty statements are dropped
    d["y"] = [C.SAMH_CLASSES.index(s) for s in d["status"]]
    d["rid"] = d.index
    role = C.roles_for(C.samh_meta().loc[d.index], cond)
    C.run_condition(NB, cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, [None],
                    {"pipeline": "empty statements dropped; split first; copy augmentation on the training part only; TF-IDF max 10k on augmented train; "
                                 "LogisticRegression(max_iter=1000), C from the published grid chosen on validation accuracy"},
                    DEVIATIONS, PUBLISHED, id_col="rid")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0a", "P1", "P2", "P3"]:
        run_p0a() if c == "P0a" else run_cond(c)
