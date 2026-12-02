# -*- coding: utf-8 -*-
"""Supplement for NB08 (1,785 tweets, 357 test rows): how much P0 / P1 / P2 move with the split seed alone.

    python -I src/p1_split_sensitivity.py

For split seeds 42..51: P0-style (CountVectorizer on ALL rows, random 80/20 split with that seed), P1 (stratified
70/10/20 with that seed), P2 (exact duplicates removed, group-aware 70/10/20 with that seed). Same model as NB08.
The main NB08 runs (P0 rs=0 as published, P1/P2 seed 42) are unchanged; this only shows the split-to-split spread.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C
import p1_nb08 as N


def main():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.model_selection import train_test_split
    t = C.Timer()
    d = N.preprocess()
    d["pos"] = np.arange(len(d))
    meta = C.single_meta("suicide_tweets")
    y = d["y"].to_numpy()
    keep = ~pd.Series(meta["exact_gid"].to_numpy()).duplicated().to_numpy()
    comp = meta["comp"].to_numpy()
    rows = []
    for s in range(42, 52):
        X = CountVectorizer().fit_transform(d["Tweet"])
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=s)
        p0 = N.xgb("exact").fit(Xtr, ytr).predict(Xte)
        r = {"split_seed": s, "P0_accuracy": float((p0 == yte).mean()),
             "P0_macro_f1": C.metrics(yte, p0, [0, 1])["macro_f1"]}
        for cond, role in [("P1", C.split_stratified(y, seed=s)), ("P2", C.split_grouped(y, comp, mask=keep, seed=s))]:
            o = N.fit_fn(d[role == 0], d[role == 1], d[role == 2], None)["models"]["XGBClassifier"]
            m = C.metrics(y[role == 2], o["test_pred"], [0, 1])
            r[f"{cond}_accuracy"], r[f"{cond}_macro_f1"] = m["accuracy"], m["macro_f1"]
        rows.append(r)
        print(r, flush=True)
    df = pd.DataFrame(rows)
    summ = {c: {"mean": float(df[c].mean()), "sd": float(df[c].std(ddof=1)), "min": float(df[c].min()), "max": float(df[c].max())}
            for c in df.columns if c != "split_seed"}
    for k in ("accuracy", "macro_f1"):
        diff = df[f"P0_{k}"] - df[f"P2_{k}"]
        summ[f"P0_minus_P2_{k}"] = {"mean": float(diff.mean()), "sd": float(diff.std(ddof=1)), "min": float(diff.min()), "max": float(diff.max())}
    rec = {"status": "supplement", "condition_text": "split-seed sensitivity of NB08 (seeds 42-51)", "per_seed": rows, "summary": summ,
           "runtime_seconds": t()}
    C.save_run("NB08", "split_sensitivity", rec)
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} NB08 split sensitivity (10 split seeds): P0 acc {summ['P0_accuracy']['mean']:.4f} +/- {summ['P0_accuracy']['sd']:.4f}, "
             f"P1 {summ['P1_accuracy']['mean']:.4f} +/- {summ['P1_accuracy']['sd']:.4f}, P2 {summ['P2_accuracy']['mean']:.4f} +/- {summ['P2_accuracy']['sd']:.4f}, {t()} s")


if __name__ == "__main__":
    main()
