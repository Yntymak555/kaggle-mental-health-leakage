# -*- coding: utf-8 -*-
"""Reference model on SAMH (not from any notebook): a simple, fully specified logistic regression.

    python -I src/p1_new_lr.py [P1 P2 P3 LOSO]

TfidfVectorizer(word 1-2-grams, lowercase, min_df=2, sublinear_tf=True) fitted on the training part ->
LogisticRegression(class_weight='balanced', lbfgs, max_iter=3000), C in {0.25, 0.5, 1, 2, 4, 8, 16, 32} chosen on
validation macro-F1. Raw statements (no other cleaning). One run per condition (deterministic).
LOSO: leave-one-source-out folds whose held-out source has >= 2 classes seen in training; each fold trains on all other
deduplicated sources (C fixed to the P3 choice), test rows whose near-duplicate group touches a training source are dropped;
predictions are pooled over the eligible folds.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NEW_LR"
CS = [0.25, 0.5, 1, 2, 4, 8, 16, 32]
N_JOBS = int(os.environ.get("P1_JOBS", "8"))
CONFIG = {"vectorizer": "TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2, sublinear_tf=True) on train",
          "model": "LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=3000)", "C_grid": CS,
          "selection": "validation macro-F1", "text": "raw statement"}


def vec():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2, sublinear_tf=True, dtype=np.float32)


def lr(c):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=c, class_weight="balanced", max_iter=3000)


def fit_grid(Xtr, ytr, Xva, yva, cs=CS):
    from joblib import Parallel, delayed
    from sklearn.metrics import f1_score
    models = Parallel(n_jobs=min(N_JOBS, len(cs)))(delayed(lambda c: lr(c).fit(Xtr, ytr))(c) for c in cs)
    labs = sorted(set(yva))
    f1 = {c: float(f1_score(yva, m.predict(Xva), labels=labs, average="macro")) for c, m in zip(cs, models)}
    best = max(cs, key=lambda c: f1[c])
    return models[cs.index(best)], best, f1


SELECTED_C = {}


def fit_fn_factory(cond):
    def fit_fn(tr, va, te, seed):
        v = vec()
        Xtr = v.fit_transform(tr["statement"])
        Xva, Xte = v.transform(va["statement"]), v.transform(te["statement"])
        m, best, f1 = fit_grid(Xtr, tr["y"].to_numpy(), Xva, va["y"].to_numpy())
        SELECTED_C[cond] = best
        return {"models": {"TFIDF12_LR_balanced": {"val_pred": m.predict(Xva), "test_pred": m.predict(Xte), "test_proba": m.predict_proba(Xte),
                                                   "info": {"C_selected": best, "val_macro_f1_by_C": {str(k): v_ for k, v_ in f1.items()},
                                                            "features": len(v.vocabulary_)}}}}
    return fit_fn


def data():
    df = C.load_samh()
    d = pd.DataFrame({"statement": df["statement"].astype(str), "status": df["status"]}, index=df.index)
    d["y"] = [C.SAMH_CLASSES.index(s) for s in d["status"]]
    d["rid"] = d.index
    return d


def run_cond(cond):
    d = data()
    role = C.roles_for(C.samh_meta().loc[d.index], cond)
    C.run_condition(NB, cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn_factory(cond), [None], CONFIG,
                    [], None, id_col="rid", select_metric="macro_f1")


def run_loso():
    from sklearn.metrics import f1_score
    t = C.Timer()
    d = data()
    meta = C.samh_meta().loc[d.index]
    keep = ~pd.Series(meta["exact_gid"].to_numpy()).duplicated().to_numpy()
    with open(os.path.join(C.RES, "data_prep.json"), encoding="utf-8") as f:
        folds = [f_ for f_ in json.load(f)["SAMH"]["LOSO_folds"] if f_["eligible"]]
    p3 = json.load(open(os.path.join(C.RES, f"{NB}_P3.json"), encoding="utf-8"))
    c = p3["models"]["TFIDF12_LR_balanced"]["info"][0]["C_selected"]
    src = meta["source"].to_numpy()
    comp = meta["comp"].to_numpy()
    per_fold, all_true, all_pred, all_ids, all_src = [], [], [], [], []
    for fo in folds:
        s = fo["source"]
        is_te = src == s
        touch = pd.Series(~is_te).groupby(comp).any().reindex(comp).to_numpy()
        te_mask = keep & is_te & ~touch
        tr_mask = keep & ~is_te
        tr, te = d[tr_mask], d[te_mask]
        v = vec()
        m = lr(c).fit(v.fit_transform(tr["statement"]), tr["y"].to_numpy())
        pred = m.predict(v.transform(te["statement"]))
        yt = te["y"].to_numpy()
        seen = sorted(set(tr["y"]))
        scored = np.isin(yt, seen)
        labs = sorted(set(yt[scored]))
        names = [C.SAMH_CLASSES[l] for l in labs]
        mt = C.metrics(yt[scored], pred[scored], labs, names)
        per_fold.append({"source": s, "n_test": int(len(te)), "n_scored": int(scored.sum()),
                         "dropped_classes_without_training_data": fo["classes_without_training_data"],
                         "rows_dropped_near_dup_touching_train": int((keep & is_te & touch).sum()),
                         "accuracy": mt["accuracy"], "macro_f1_over_fold_classes": mt["macro_f1"], "per_class_f1": mt["per_class_f1"],
                         "support": mt["support"]})
        all_true.append(yt[scored]); all_pred.append(pred[scored]); all_ids.append(te["rid"].to_numpy()[scored]); all_src.append(np.array([s] * scored.sum()))
        print(NB, "LOSO", s, round(mt["accuracy"], 4), round(mt["macro_f1"], 4), t(), flush=True)
    yt, yp = np.concatenate(all_true), np.concatenate(all_pred)
    labs = sorted(set(yt))
    names = [C.SAMH_CLASSES[l] for l in labs]
    ev, _ = C.evaluate_block(yt, [yp], labs, names)
    C.save_pred(NB, "P3LOSO", "TFIDF12_LR_balanced", y_true=yt, y_pred=yp[None], ids=np.concatenate(all_ids), fold_source=np.concatenate(all_src),
                labels=np.array(labs), names=np.array(names))
    rec = {"condition_text": "P3 supplement: leave-one-source-out, eligible folds only (held-out source has >= 2 classes seen in training); "
                             "predictions pooled over folds; rows of classes absent from training excluded from scoring",
           "config": {**CONFIG, "C_fixed_from_P3": c}, "folds": per_fold, "pooled": ev,
           "headline": {"model": "TFIDF12_LR_balanced", **{k: ev[k] for k in ["accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "weighted_f1", "per_class_f1"]}},
           "test_labels": names, "runtime_seconds": t()}
    C.save_run(NB, "P3LOSO", rec)
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P3LOSO: pooled acc {ev['accuracy']:.4f}, macro-F1 {ev['macro_f1']:.4f} over {len(names)} classes, "
             f"{len(folds)} folds, {t()} s")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P1", "P2", "P3", "LOSO"]:
        run_loso() if c == "LOSO" else run_cond(c)
