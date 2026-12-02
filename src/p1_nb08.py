# -*- coding: utf-8 -*-
"""NB08 supriyoain/suicide-prediction-96-accuracy (aunanya875 suicidal tweets, binary).

    python -I src/p1_nb08.py [P0 P1 P2]

Published: dropna -> labels Normal/Suicidal -> cleaner (letters only, digits, collapse repeated chars, URL
patterns) -> word_tokenize(lower) + stop words + PorterStemmer -> CountVectorizer fit on ALL rows ->
split 80/20 rs=0 -> XGBClassifier() defaults. Reported test accuracy 96.36 % (357 rows), macro-F1 0.96.
xgboost 1.7 (Kaggle image 30527) used tree_method 'auto' = exact greedy for data this small; xgboost>=2
defaults to 'hist'. P0 uses tree_method='exact' (primary) and also records the 'hist' default.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NB08"
PUBLISHED = {"metric": "accuracy", "headline_model": "XGBClassifier", "test_n": 357,
             "models": {"XGBClassifier": {"accuracy": 0.9636, "macro_f1": 0.96}}, "train_accuracy": 0.9748,
             "per_class_f1": {"Normal": 0.97, "Suicidal": 0.95}}
NAMES = ["Normal", "Suicidal"]
DEVIATIONS = ["XGBClassifier defaults of xgboost 3.x except tree_method='exact' to match the xgboost 1.7 default ('auto' -> exact for small data); "
              "the xgboost-3 default 'hist' is recorded as a second P0 model"]


def cleaner(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'(.)\1+', r'\1', text)
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)
    return text


def preprocess():
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
    d = C.load_suicide_tweets().dropna().reset_index(drop=True)
    d = d.rename(columns={"Suicide": "Label"})
    d["Label"] = ["Normal" if l == "Not Suicide post" else "Suicidal" for l in d["Label"]]
    ps = PorterStemmer()
    sw = set(C.STOP179)
    d["Tweet"] = d["Tweet"].apply(cleaner)
    d["Tweet"] = d["Tweet"].apply(lambda t: " ".join(ps.stem(w) for w in word_tokenize(t.lower()) if w not in sw))
    d["y"] = (d["Label"] == "Suicidal").astype(int)            # LabelEncoder: Normal 0, Suicidal 1
    return d


def xgb(tm):
    from xgboost import XGBClassifier
    return XGBClassifier(tree_method=tm, n_jobs=8) if tm else XGBClassifier(n_jobs=8)


def run_p0():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.model_selection import train_test_split
    t = C.Timer()
    d = preprocess()
    vec = CountVectorizer()
    X = vec.fit_transform(d["Tweet"]).toarray()
    y = d["y"].to_numpy()
    idx = np.arange(len(d))
    X_train, X_test, y_train, y_test, i_tr, i_te = train_test_split(X, y, idx, test_size=0.2, random_state=0)
    preds, probas, train_acc = {}, {}, {}
    for name, tm in [("XGBClassifier", "exact"), ("XGBClassifier_hist_default", None)]:
        m = xgb(tm).fit(X_train, y_train)
        preds[name] = [m.predict(X_test)]
        probas[name] = [m.predict_proba(X_test)]
        train_acc[name] = float((m.predict(X_train) == y_train).mean())
    rec = C.p0_record(NB, y_test, preds, [0, 1], NAMES, "XGBClassifier", PUBLISHED,
                      {"split": "train_test_split(test_size=0.2, random_state=0)", "count_features": X.shape[1], "vectorizer_fitted_on": "all 1785 rows (as published)"},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))}, id_values=i_te, proba_by_model=probas,
                      extra={"train_accuracy": train_acc}, seeds=[0])
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: acc {h['accuracy']:.4f} (published 0.9636), macro-F1 {h['macro_f1']:.4f}, features {X.shape[1]} (published 5149), {t()} s")


def fit_fn(tr, va, te, seed):
    from sklearn.feature_extraction.text import CountVectorizer
    vec = CountVectorizer()
    Xtr = vec.fit_transform(tr["Tweet"])
    Xva, Xte = vec.transform(va["Tweet"]), vec.transform(te["Tweet"])
    m = xgb("exact").fit(Xtr, tr["y"].to_numpy())
    return {"models": {"XGBClassifier": {"val_pred": m.predict(Xva), "test_pred": m.predict(Xte), "test_proba": m.predict_proba(Xte),
                                         "info": {"count_features": len(vec.vocabulary_)}}}}


def run_cond(cond):
    d = preprocess()
    meta = C.single_meta("suicide_tweets")
    assert len(meta) == len(d) and (meta["y"].to_numpy() == d["y"].to_numpy()).all()
    role = C.roles_for(meta, cond)
    d["pos"] = np.arange(len(d))
    C.run_condition(NB, cond, d, role, "y", [0, 1], NAMES, fit_fn, [None],
                    {"pipeline": "same cleaning; split first; CountVectorizer fit on train; XGBClassifier defaults (tree_method exact)"},
                    DEVIATIONS, PUBLISHED, id_col="pos")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0", "P1", "P2"]:
        run_p0() if c == "P0" else run_cond(c)
