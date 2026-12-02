# -*- coding: utf-8 -*-
"""Paper 1: additional CPU analyses that need training (minutes each).
Writes results/p1/review_train.json (updated after every part, so a stop keeps what is done).

  A. Source prediction inside one class (P2 roles): do the sources differ beyond their labels?
  B. Length-only baseline for the label under P2 and P3.
  C. Keyword rule on SAMH (class-name stems) under P1, P2, P3.
  D. Reference LR with the class-name stems masked, under P1, P2, P3.
  E. Reference LR under P1 and P2 with four more split seeds (43-46), to show split-to-split variation on SAMH.

    P1_JOBS=12 python -I src/p1_review_train.py [A B C D E]
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_common as C  # noqa: E402
import p1_new_lr as L  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUTF = os.path.join(C.RES, "review_train.json")
OUT = json.load(open(OUTF, encoding="utf-8")) if os.path.exists(OUTF) else {}
NAMES = C.SAMH_CLASSES
STEMS = [("Suicidal", r"suicid|kill myself|want to die|end my life"), ("Bipolar", r"bipolar|manic|mania"),
         ("Anxiety", r"anxi"), ("Personality disorder", r"personality|bpd|avpd"), ("Stress", r"stress"),
         ("Depression", r"depress")]
MASK = re.compile("|".join("(?:%s)" % p for _, p in STEMS), re.I)


def save():
    json.dump(OUT, open(OUTF, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


def scores(y, p, labs):
    from sklearn.metrics import f1_score
    return {"n": int(len(y)), "accuracy": round(float((y == p).mean()), 4),
            "macro_f1": round(float(f1_score(y, p, labels=labs, average="macro")), 4)}


d = L.data()
meta = C.samh_meta().loc[d.index]
y = d["y"].to_numpy()
src = meta["source"].to_numpy()
ROLES = {c: C.roles_for(meta, c) for c in ("P1", "P2", "P3")}
parts = sys.argv[1:] or list("ABCDE")
t0 = time.time()

if "A" in parts:
    from sklearn.linear_model import LogisticRegression
    r2 = ROLES["P2"]
    res = {}
    for cls in ("Normal", "Depression"):
        m = d["status"].to_numpy() == cls
        cnt = pd.Series(src[m]).value_counts()
        ok = [s for s, n in cnt.items() if n >= 100]
        sel = m & np.isin(src, ok)
        tr, te = sel & (r2 == 0), sel & (r2 == 2)
        v = L.vec()
        Xtr = v.fit_transform(d["statement"][tr])
        clf = LogisticRegression(C=4, class_weight="balanced", max_iter=3000).fit(Xtr, src[tr])
        p = clf.predict(v.transform(d["statement"][te]))
        yt = src[te]
        bal = float(np.mean([(p[yt == s] == s).mean() for s in ok]))
        res[cls] = {"sources": {s: int(n) for s, n in cnt.items() if s in ok}, "n_test": int(te.sum()),
                    "accuracy": round(float((p == yt).mean()), 4), "balanced_accuracy": round(bal, 4),
                    "majority_baseline": round(float(pd.Series(yt).value_counts(normalize=True).iloc[0]), 4),
                    "chance_balanced": round(1 / len(ok), 4)}
        print("A", cls, res[cls], round(time.time() - t0), flush=True)
    OUT["A_source_within_class_P2"] = res
    save()

if "B" in parts:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = d["statement"].astype(str)
    X = np.c_[np.log1p(s.str.len()), np.log1p(s.str.split().str.len())]
    res = {}
    for cond in ("P2", "P3"):
        r = ROLES[cond]
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)).fit(X[r == 0], y[r == 0])
        p = clf.predict(X[r == 2])
        res[cond] = scores(y[r == 2], p, sorted(set(y[r == 2])))
    OUT["B_length_only"] = res
    print("B", res, flush=True)
    save()

if "C" in parts:
    low = d["statement"].astype(str).str.lower()

    def rule(t):
        for cls, pat in STEMS:
            if re.search(pat, t):
                return NAMES.index(cls)
        return NAMES.index("Normal")
    pred = low.map(rule).to_numpy()
    res = {}
    for cond in ("P1", "P2", "P3"):
        te = ROLES[cond] == 2
        res[cond] = scores(y[te], pred[te], sorted(set(y[te])))
    OUT["C_keyword_rule_SAMH"] = res
    print("C", res, flush=True)
    save()

if "D" in parts:
    dm = d.copy()
    dm["statement"] = dm["statement"].astype(str).str.replace(MASK, " clsword ", regex=True)
    res = {}
    for cond in ("P1", "P2", "P3"):
        r = ROLES[cond]
        tr, va, te = dm[r == 0], dm[r == 1], dm[r == 2]
        v = L.vec()
        Xtr = v.fit_transform(tr["statement"])
        m, best, _ = L.fit_grid(Xtr, tr["y"].to_numpy(), v.transform(va["statement"]), va["y"].to_numpy())
        p = m.predict(v.transform(te["statement"]))
        res[cond] = dict(scores(te["y"].to_numpy(), p, sorted(set(te["y"]))), C=best)
        print("D", cond, res[cond], round(time.time() - t0), flush=True)
        OUT["D_masked_LR"] = res
        save()

if "E" in parts:
    keep = ~pd.Series(meta["exact_gid"].to_numpy()).duplicated().to_numpy()
    comp = meta["comp"].to_numpy()
    res = OUT.get("E_split_seeds", {})
    for seed in (43, 44, 45, 46):
        for cond in ("P1", "P2"):
            key = "%s_seed%d" % (cond, seed)
            if key in res:
                continue
            if cond == "P1":
                r = C.split_stratified(y, seed=seed)
            else:
                rk = C.split_grouped(y, comp, mask=keep, seed=seed)
                cr = pd.Series(rk[keep], index=comp[keep])
                cr = cr[~cr.index.duplicated()]
                r = np.where(keep, cr.reindex(comp).to_numpy(), -1).astype(np.int8)
            tr, va, te = d[r == 0], d[r == 1], d[r == 2]
            v = L.vec()
            Xtr = v.fit_transform(tr["statement"])
            m, best, _ = L.fit_grid(Xtr, tr["y"].to_numpy(), v.transform(va["statement"]), va["y"].to_numpy())
            p = m.predict(v.transform(te["statement"]))
            res[key] = dict(scores(te["y"].to_numpy(), p, sorted(set(te["y"]))), C=best)
            print("E", key, res[key], round(time.time() - t0), flush=True)
            OUT["E_split_seeds"] = res
            save()
print("done", round(time.time() - t0), "s")
