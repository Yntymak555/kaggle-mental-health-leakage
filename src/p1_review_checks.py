# -*- coding: utf-8 -*-
"""Paper 1: additional checks, computed from saved predictions and
metadata only (no training). Writes results/p1/review_checks.json.

  1. P3 alternatives: P2 accuracy on rows of the five future test sources vs the other four; P3 accuracy per held-out
     source; P3 accuracy reweighted to the P2 class mix; balanced accuracy (mean recall) over the six P3 classes under
     P2 and P3; majority-class baseline; recall of Suicidal and Stress under P3; where Dreaddit-block Normal texts go.
  2. Direct estimate of test-set selection: best candidate by test accuracy minus the validation-selected one (P1).
  3. Duplicates under P1: test rows with an exact or near duplicate in the training part, accuracy on them vs the rest.
  4. Seeds: per-seed accuracy of multi-seed runs (NB06, NB11, RoBERTa when available).
  5. Paired bootstrap of model differences on shared test rows (NB01 - LR at P1; RoBERTa - LR and RoBERTa - NB01 at P2, P3).
  6. Lexical artefacts: 'depress' rule on the gargmanas tweets (NB06) and the Reddit set (NB07); class-name stems in SAMH;
     text length by source and class; share of texts that RoBERTa truncates at 256 tokens.
  7. Author overlap under P2 for the two SAMH sources that keep Reddit user names (bipolar, health_anxiety).
  8. LOSO per fold.

    python -I src/p1_review_checks.py
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_common as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
PRED = C.PRED
OUT = {}
P3_TEST_SOURCES = ["bipolar", "depression_reddit", "health_anxiety", "suicide_tweets", "unmatched"]
FULL = {"NB01": "XGB", "NB04": "LogisticRegression", "NB09": "B_tfidf_xgb", "NB10": "XGBClassifier",
        "NB11": "LogisticRegression", "NEW_LR": "TFIDF12_LR_balanced", "ROBERTA_SAMH": "RoBERTa_finetuned"}
NAMES = C.SAMH_CLASSES
P3_CLASSES = [0, 1, 2, 3, 5, 6]  # all but Personality disorder (4)
meta = C.samh_meta()
rng = np.random.RandomState(20261201)


def load(nb, cond, model):
    f = os.path.join(PRED, "%s_%s_%s.npz" % (nb, cond, model))
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    return {"y": z["y_true"], "p": z["y_pred"], "ids": z["ids"]}


def acc(y, p):
    return float((y == p).mean()) if len(y) else float("nan")


def recall(y, p, c):
    m = y == c
    return float((p[m] == c).mean()) if m.any() else float("nan")


def macro_f1(y, p, labs):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, labels=labs, average="macro"))


# ---------------------------------------------------------------- 1. P3 alternatives
alt = {}
for nb, model in FULL.items():
    r2, r3 = load(nb, "P2", model), load(nb, "P3", model)
    if r2 is None or r3 is None:
        continue
    res = {"n_seeds_P2": int(r2["p"].shape[0]), "n_seeds_P3": int(r3["p"].shape[0])}
    # P2: rows of future test sources vs other sources (seed-averaged accuracy)
    src2 = meta.loc[r2["ids"], "source"].to_numpy()
    fut = np.isin(src2, P3_TEST_SOURCES)
    res["P2_acc_future_test_sources"] = float(np.mean([acc(r2["y"][fut], p[fut]) for p in r2["p"]]))
    res["P2_acc_other_sources"] = float(np.mean([acc(r2["y"][~fut], p[~fut]) for p in r2["p"]]))
    # P2 restricted to the six P3 classes
    m6 = np.isin(r2["y"], P3_CLASSES)
    res["P2_balanced_acc_6"] = float(np.mean([np.mean([recall(r2["y"][m6], p[m6], c) for c in P3_CLASSES]) for p in r2["p"]]))
    src3 = meta.loc[r3["ids"], "source"].to_numpy()
    res["P3_acc"] = float(np.mean([acc(r3["y"], p) for p in r3["p"]]))
    res["P3_balanced_acc_6"] = float(np.mean([np.mean([recall(r3["y"], p, c) for c in P3_CLASSES]) for p in r3["p"]]))
    # reweight P3 per-class recall to the P2 class mix over the six classes
    w = np.array([(r2["y"][m6] == c).mean() for c in P3_CLASSES])
    w = w / w.sum()
    res["P3_acc_reweighted_to_P2_mix"] = float(np.mean([np.sum(w * np.array([recall(r3["y"], p, c) for c in P3_CLASSES])) for p in r3["p"]]))
    res["P3_recall"] = {NAMES[c]: float(np.mean([recall(r3["y"], p, c) for p in r3["p"]])) for c in P3_CLASSES}
    res["P3_acc_by_source"] = {s: {"n": int((src3 == s).sum()), "acc": float(np.mean([acc(r3["y"][src3 == s], p[src3 == s]) for p in r3["p"]]))}
                               for s in P3_TEST_SOURCES}
    dn = (src3 == "unmatched") & (r3["y"] == NAMES.index("Normal"))
    res["P3_dreaddit_normal_predicted_as"] = {NAMES[c]: float(np.mean([(p[dn] == c).mean() for p in r3["p"]])) for c in range(7)}
    alt[nb] = res
y2 = load("NEW_LR", "P2", FULL["NEW_LR"])["y"]
y3 = load("NEW_LR", "P3", FULL["NEW_LR"])["y"]
alt["_majority_baseline"] = {"P2_acc": float(max(np.bincount(y2)) / len(y2)), "P3_acc": float(max(np.bincount(y3)) / len(y3)),
                             "P2_majority_class": NAMES[int(np.argmax(np.bincount(y2)))], "P3_majority_class": NAMES[int(np.argmax(np.bincount(y3)))]}
alt["_class_share"] = {"P2": {NAMES[c]: float((y2 == c).mean()) for c in range(7)}, "P3": {NAMES[c]: float((y3 == c).mean()) for c in range(7)}}
OUT["p3_alternatives"] = alt

# ---------------------------------------------------------------- 2. direct estimate of test-set selection (P1)
facts = json.load(open(os.path.join(C.RES, "facts.json"), encoding="utf-8"))
sel = {}
for nb in ("NB01", "NB09", "NB10", "NB11"):
    tag = "%s_P1" % nb
    cand, chosen = facts["candidates"][tag], facts["selected"][tag]
    best = max(cand, key=lambda k: cand[k]["accuracy"])
    sel[nb] = {"selected_by_validation": chosen, "selected_test_acc": cand[chosen]["accuracy"], "best_by_test": best,
               "best_test_acc": cand[best]["accuracy"], "gain_if_chosen_on_test": round(cand[best]["accuracy"] - cand[chosen]["accuracy"], 4)}
OUT["test_selection_direct_P1"] = sel

# ---------------------------------------------------------------- 3. duplicates under P1
m = meta
role1 = m["role_p1"].to_numpy()
tr_ex = set(m.loc[role1 == 0, "exact_gid"])
tr_nd = set(m.loc[role1 == 0, "comp"])
dup = {}
for nb, model in FULL.items():
    r1 = load(nb, "P1", model)
    if r1 is None:
        continue
    mm = m.loc[r1["ids"]]
    has = mm["exact_gid"].isin(tr_ex).to_numpy() | mm["comp"].isin(tr_nd).to_numpy()
    dup[nb] = {"test_rows": int(len(has)), "rows_with_dup_in_train": int(has.sum()),
               "acc_with_dup": float(np.mean([acc(r1["y"][has], p[has]) for p in r1["p"]])),
               "acc_without_dup": float(np.mean([acc(r1["y"][~has], p[~has]) for p in r1["p"]])),
               "acc_all": float(np.mean([acc(r1["y"], p) for p in r1["p"]]))}
    dup[nb]["contribution"] = dup[nb]["acc_all"] - dup[nb]["acc_without_dup"]
for f, k in (("NB04_P0a", "twin_analysis"), ("NB05_P0", "copy_analysis"), ("NB11_P0", "copy_analysis")):
    dup["P0_" + f] = json.load(open(os.path.join(C.RES, f + ".json"), encoding="utf-8")).get(k)
OUT["duplicates_P1"] = dup

# ---------------------------------------------------------------- 4. per-seed results
seeds = {}
for nb, model, conds in (("NB06", "LSTM_no_embedding", ("P0", "P1", "P2")), ("NB11", "LogisticRegression", ("P1", "P2", "P3")),
                         ("NB11", "RandomForest", ("P0",)), ("ROBERTA_SAMH", "RoBERTa_finetuned", ("P2", "P3"))):
    for cond in conds:
        r = load(nb, cond, model)
        if r is not None:
            seeds["%s_%s_%s" % (nb, cond, model)] = [round(acc(r["y"], p), 4) for p in r["p"]]
OUT["per_seed_accuracy"] = seeds

# ---------------------------------------------------------------- 5. paired bootstrap on shared rows
def paired(a, b, labs, n=1000):
    """a, b: dicts from load(); aligned on ids; seed-averaged predictions are not averaged, seeds are resampled with rows."""
    ia = {i: k for k, i in enumerate(a["ids"])}
    idx = np.array([ia[i] for i in b["ids"]])
    y = b["y"]
    pa, pb = a["p"][:, idx], b["p"]
    d_acc = np.mean([acc(y, p) for p in pa]) - np.mean([acc(y, p) for p in pb])
    d_f1 = np.mean([macro_f1(y, p, labs) for p in pa]) - np.mean([macro_f1(y, p, labs) for p in pb])
    da, df = [], []
    for _ in range(n):
        s = rng.randint(0, len(y), len(y))
        sa, sb = pa[rng.randint(pa.shape[0])][s], pb[rng.randint(pb.shape[0])][s]
        da.append(acc(y[s], sa) - acc(y[s], sb))
        df.append(macro_f1(y[s], sa, labs) - macro_f1(y[s], sb, labs))
    return {"diff_acc": round(float(d_acc), 5), "ci_acc": [round(float(np.percentile(da, 2.5)), 5), round(float(np.percentile(da, 97.5)), 5)],
            "diff_macro_f1": round(float(d_f1), 5), "ci_macro_f1": [round(float(np.percentile(df, 2.5)), 5), round(float(np.percentile(df, 97.5)), 5)]}


pb_ = {}
for cond, a, b in (("P1", "NB01", "NEW_LR"), ("P2", "NB01", "NEW_LR"), ("P2", "ROBERTA_SAMH", "NEW_LR"), ("P2", "ROBERTA_SAMH", "NB01"),
                   ("P3", "ROBERTA_SAMH", "NEW_LR"), ("P3", "ROBERTA_SAMH", "NB01"), ("P3", "NB10", "NEW_LR")):
    ra, rb = load(a, cond, FULL[a]), load(b, cond, FULL[b])
    if ra is None or rb is None:
        continue
    labs = sorted(set(rb["y"]))
    pb_["%s|%s-%s" % (cond, a, b)] = paired(ra, rb, labs)
OUT["paired_bootstrap"] = pb_

# ---------------------------------------------------------------- 6. lexical artefacts and length
lex = {}
g = C.load_tweets_gargmanas()
tx, yy = g["message to examine"].astype(str).str.lower(), g["label (depression result)"].astype(int)
rule = tx.str.contains("depress").astype(int)
lex["gargmanas_depress_rule"] = {"rows": int(len(g)), "acc_all_rows": float((rule == yy).mean()),
                                 "label1_with": int(((yy == 1) & (rule == 1)).sum()), "label1": int((yy == 1).sum()),
                                 "label0_with": int(((yy == 0) & (rule == 1)).sum()), "label0": int((yy == 0).sum())}
try:
    sm = C.single_meta("tweets_gargmanas")
    te = sm["role_p1"].to_numpy() == 2
    lex["gargmanas_depress_rule"]["acc_P1_test"] = float((rule.to_numpy()[te] == yy.to_numpy()[te]).mean())
except Exception as e:  # noqa: BLE001
    lex["gargmanas_depress_rule"]["acc_P1_test"] = "n/a (%s)" % e
r = C.load_depression_reddit()
tx2, y2r = r["clean_text"].astype(str).str.lower(), r["is_depression"].astype(int)
rule2 = tx2.str.contains("depress").astype(int)
lex["depression_reddit_depress_rule"] = {"rows": int(len(r)), "acc_all_rows": float((rule2 == y2r).mean()),
                                         "share_pos_with": float(rule2[y2r == 1].mean()), "share_neg_with": float(rule2[y2r == 0].mean())}
samh = C.load_samh()
st = samh["statement"].astype(str).str.lower()
STEMS = {"Bipolar": r"bipolar|manic|mania", "Anxiety": r"anxi", "Depression": r"depress",
         "Suicidal": r"suicid|kill myself|want to die|end my life", "Stress": r"stress", "Personality disorder": r"personality|bpd|avpd"}
lex["samh_class_stem_share"] = {}
for cls, pat in STEMS.items():
    hit = st.str.contains(pat, regex=True)
    lex["samh_class_stem_share"][cls] = {"pattern": pat, "share_in_own_class": float(hit[samh["status"] == cls].mean()),
                                         "share_in_Normal": float(hit[samh["status"] == "Normal"].mean())}
words = st.str.split().str.len()
src_all = meta.loc[samh.index, "source"]
lex["median_words_by_source"] = {s: float(words[src_all == s].median()) for s in sorted(src_all.unique())}
lex["median_words_Normal_by_source"] = {s: float(words[(src_all == s) & (samh["status"] == "Normal")].median())
                                        for s in sorted(src_all.unique()) if ((src_all == s) & (samh["status"] == "Normal")).sum() >= 20}
suic = (samh["status"] == "Suicidal").to_numpy()
lex["median_words_Suicidal_by_source"] = {s: float(words[(src_all == s).to_numpy() & suic].median())
                                          for s in sorted(src_all.unique()) if ((src_all == s).to_numpy() & suic).sum() >= 20}
r3 = C.roles_for(meta.loc[samh.index], "P3")  # 0 train, 1 validation, 2 test, -1 not used
lex["median_words_Suicidal_P3"] = {"train": float(words[suic & (r3 == 0)].median()), "test": float(words[suic & (r3 == 2)].median()),
                                   "n_train": int((suic & (r3 == 0)).sum()), "n_test": int((suic & (r3 == 2)).sum())}
OUT["lexical"] = lex

# RoBERTa input length: share of texts longer than 256 tokens (roberta-base tokenizer, special tokens included)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(C.ROOT, "models", "roberta-base"))  # the copy used by p1_gpu.py
    n_tok = np.array([len(t) for t in tok(samh["statement"].astype(str).tolist(), truncation=False)["input_ids"]])
    keep2 = C.roles_for(meta.loc[samh.index], "P2") >= 0
    OUT["roberta_truncation"] = {"max_length": 256, "share_all_rows": float((n_tok > 256).mean()),
                                 "share_dedup_rows": float((n_tok[keep2] > 256).mean()), "rows": int(len(n_tok))}
except Exception as e:  # noqa: BLE001
    OUT["roberta_truncation"] = "n/a (%s)" % e

# ---------------------------------------------------------------- 7. author overlap (bipolar, health_anxiety) under P2
auth = {}
srcs = {"health_anxiety": ("michellevp_predicting-anxiety-in-mental-health-data", "healthanxiety_dataset.csv", {}),
        "bipolar": ("michellevp_mental-health-dataset-bipolar", "bipolar_dataset.csv", {"sep": ";", "encoding": "cp1252"})}
n2 = samh["statement"].astype(str).map(C.norm_text)
for s, (folder, fn, kw) in srcs.items():
    d = pd.read_csv(os.path.join(C.EXT, folder, fn), **kw)
    amap = dict(zip(d["post"].astype(str).map(C.norm_text), d["author"].astype(str)))
    rows = meta.index[(meta["source"] == s)]
    a = n2.loc[rows].map(amap)
    role2 = C.roles_for(meta.loc[rows], "P2")
    known = a.notna().to_numpy()
    tr_auth = set(a[(role2 == 0) & known])
    te = (role2 == 2) & known
    auth[s] = {"rows": int(len(rows)), "with_author": int(known.sum()), "test_rows_with_author": int(te.sum()),
               "test_rows_author_in_train": int(a[te].isin(tr_auth).sum())}
OUT["author_overlap_P2"] = auth

# ---------------------------------------------------------------- 8. LOSO per fold
lo = json.load(open(os.path.join(C.RES, "NEW_LR_P3LOSO.json"), encoding="utf-8"))
pf = lo.get("per_fold") or lo.get("folds")
OUT["loso_per_fold"] = [{k: f[k] for k in ("source", "n_test", "n_scored", "accuracy", "macro_f1_over_fold_classes") if k in f} for f in pf]
accs = [f["accuracy"] for f in pf]
OUT["loso_summary"] = {"folds": len(pf), "median_acc": float(np.median(accs)), "min_acc": float(min(accs)), "max_acc": float(max(accs)),
                       "mean_acc_over_folds": float(np.mean(accs))}

json.dump(OUT, open(os.path.join(C.RES, "review_checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: OUT[k] for k in ("test_selection_direct_P1", "per_seed_accuracy", "paired_bootstrap", "author_overlap_P2", "loso_summary")}, indent=1, ensure_ascii=False))
for nb, r in alt.items():
    if nb.startswith("_"):
        print(nb, r)
        continue
    print(nb, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, dict)})
    print("   P3 by source:", {s: round(v["acc"], 3) for s, v in r["P3_acc_by_source"].items()}, "| recall:", {k: round(v, 2) for k, v in r["P3_recall"].items()})
print({k: (v if not isinstance(v, dict) else {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in dup.items() if not k.startswith("P0")})
print(json.dumps(lex, indent=0, ensure_ascii=False)[:2500])
