# -*- coding: utf-8 -*-
"""Paper 1: canonical splits and duplicate structure for every audited dataset.

    python -I src/p1_prepare.py

SAMH (Combined Data.csv after dropna, 52,681 rows):
  * exact duplicates (lower-case + whitespace normalisation) and near-duplicate components
    (char 5-gram TF-IDF cosine >= 0.90 on the first 1,500 characters);
  * P1 roles: stratified 70/10/20, seed 42, over all rows;
  * P2 roles: group-aware stratified 70/10/20 (StratifiedGroupKFold, seed 42) over the deduplicated rows,
    groups = near-duplicate components; every row (also removed twins) carries its group's role;
  * source recovery for P3 (exact match, then near match >= 0.90 against the eight downloaded sources;
    Dreaddit / Human Stress Prediction not downloaded -> "unmatched"), P3 source-grouped roles,
    LOSO eligibility.
Single-source datasets of NB06, NB07, NB08: the same P1 / P2 roles.

Outputs: data/p1/*_meta.csv (ids, labels, roles; no text) and results/p1/data_prep.json (counts only).
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

# source -> mapping of its own label to the SAMH status it should carry
SRC_LABELS = {
    "students": {"0.0": "Normal", "1.0": "Anxiety"},
    "suicidal_mh": {"depression": "Depression", "SuicideWatch": "Suicidal"},
    "conversations": {"none": "Normal"},
    "health_anxiety": {"healthanxiety": "Anxiety"},
    "depression_reddit": {"0": "Normal", "1": "Depression"},
    "suicide_tweets": {"Not Suicide post": "Normal", "Potential Suicide post": "Suicidal"},
    "bipolar": {"bipolarreddit": "Bipolar"},
    "reddit_mh": {"0": "Stress", "1": "Depression", "2": "Bipolar", "3": "Personality disorder", "4": "Anxiety"},
}
# order of the sources inside Combined Data.csv as inferred from the matched rid ranges (positional
# blocks; used only as a check and as the last tie-breaker for texts that occur in several sources)
BLOCK_ORDER = [("students", 6982), ("suicidal_mh", 20364), ("dreaddit_not_downloaded", 2838), ("conversations", 3725),
               ("health_anxiety", 1967), ("suicide_tweets", 1787), ("depression_reddit", 7731), ("bipolar", 1692),
               ("reddit_mh", 5957)]


def positional_block(rid):
    edges = np.cumsum([0] + [n for _, n in BLOCK_ORDER])
    names = [b for b, _ in BLOCK_ORDER]
    out = np.empty(len(rid), dtype=object)
    for i, r in enumerate(rid):
        k = np.searchsorted(edges, r, side="right") - 1
        out[i] = names[k] if 0 <= k < len(names) else "outside"
    return out


def match_sources(df):
    """Text-based source recovery. Returns per-row source, match type, similarity, ambiguity flag."""
    S = C.load_sources()
    key2src = {}
    src_rows = []          # (source, normalised text) for near matching
    for name, d in S.items():
        cols = [c for c in d.columns if c.startswith("t_")]
        for col in cols:
            for t in d[col]:
                if isinstance(t, str):
                    n = C.norm_text(t)
                    if n:
                        key2src.setdefault(n, set()).add(name)
                        src_rows.append((name, n))
    status = df["status"].to_numpy()
    blocks = positional_block(df.index.to_numpy())
    norms = [C.norm_text(t) for t in df["statement"]]
    src = np.array(["unmatched"] * len(df), dtype=object)
    mtype = np.array(["none"] * len(df), dtype=object)
    sim = np.zeros(len(df), np.float32)
    ambiguous = np.zeros(len(df), bool)
    resolved_by = np.array([""] * len(df), dtype=object)
    for i, n in enumerate(norms):
        cands = key2src.get(n)
        if not cands:
            continue
        mtype[i], sim[i] = "exact", 1.0
        cands = sorted(cands)
        if len(cands) == 1:
            src[i] = cands[0]
            continue
        ambiguous[i] = True
        compat = [c for c in cands if status[i] in SRC_LABELS[c].values()]
        if len(compat) == 1:
            src[i], resolved_by[i] = compat[0], "label"
        elif blocks[i] in (compat or cands):
            src[i], resolved_by[i] = blocks[i], "block"
        else:
            src[i], resolved_by[i] = (compat or cands)[0], "first_alphabetical"
    # near matching for the rest
    rest = np.where(mtype == "none")[0]
    rest = np.array([i for i in rest if norms[i] != ""])
    near_stats = {"candidates": int(len(rest))}
    if len(rest):
        src_names = np.array([s for s, _ in src_rows], dtype=object)
        src_norms = [t for _, t in src_rows]
        vec, Y = C.tfidf_char5(src_norms, fit_texts=src_norms + [norms[i] for i in rest])
        X = vec.transform([norms[i][:C.NEAR_CHARS] for i in rest]).tocsr()
        best, arg = C.best_cross_match(X, Y)
        ok = best >= C.NEAR_THR
        for j, i in enumerate(rest):
            if ok[j]:
                src[i], mtype[i], sim[i] = src_names[arg[j]], "near", best[j]
            else:
                sim[i] = best[j]
        near_stats.update({"matched_near": int(ok.sum()),
                           "best_sim_of_unmatched_quantiles": [float(q) for q in np.quantile(best[~ok], [0.5, 0.9, 0.99])] if (~ok).any() else []})
    return src, mtype, sim, ambiguous, resolved_by, blocks, near_stats


def choose_p3_design(src, status, keep):
    """Search all train/test assignments of the source groups (incl. 'unmatched') and pick the one that
    (1) keeps all 7 classes in train, (2) has 20-35 % of the deduplicated rows in test, (3) maximises the
    number of test classes that also occur in train, (4) is closest to 25 % test rows."""
    d = pd.DataFrame({"src": src[keep], "y": status[keep]})
    groups = sorted(d.src.unique())
    tab = pd.crosstab(d.src, d.y)
    N = len(d)
    best = None
    for mask in itertools.product([0, 1], repeat=len(groups)):
        test = [g for g, m in zip(groups, mask) if m]
        train = [g for g, m in zip(groups, mask) if not m]
        if not test or not train:
            continue
        tr_cls = set(tab.loc[train].columns[(tab.loc[train].sum(axis=0) > 0).values])
        if len(tr_cls) < 7:
            continue
        frac = tab.loc[test].values.sum() / N
        if not 0.20 <= frac <= 0.35:
            continue
        te_cls = set(tab.loc[test].columns[(tab.loc[test].sum(axis=0) > 0).values]) & tr_cls
        key = (len(te_cls), -abs(frac - 0.25))
        if best is None or key > best[0]:
            best = (key, test, train, frac, sorted(te_cls))
    _, test, train, frac, te_cls = best
    return {"test_sources": test, "train_sources": train, "test_fraction_dedup": float(frac),
            "test_classes": te_cls, "rule": "all 7 classes in train; 20-35 % of deduplicated rows in test; "
            "maximise test classes seen in train; tie -> test share closest to 25 %"}


def p3_roles(src, comp, keep, status, design, seed=42):
    """Row roles for P3 (all rows; dedup is applied by the caller through `keep`):
    test sources -> 2 unless the row's near-duplicate component also has a member in a train source (-1);
    train sources -> 0/1 by a group-aware 7:1 split of components."""
    from sklearn.model_selection import StratifiedGroupKFold
    n = len(src)
    is_test = np.isin(src, design["test_sources"])
    role = np.full(n, -1, np.int8)
    comp_has_train = pd.Series(~is_test).groupby(comp).any()
    touch = comp_has_train.reindex(comp).to_numpy()
    role[is_test & ~touch] = 2
    tr_idx = np.where(~is_test)[0]
    # validation: 1/8 of the components among training-source rows (stratified by status)
    k = keep[tr_idx]
    base = tr_idx[k]
    sgk = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    a, b = next(sgk.split(base, status[base], comp[base]))
    val_comps = set(comp[base[b]])
    role[tr_idx] = 0
    role[tr_idx[np.isin(comp[tr_idx], list(val_comps))]] = 1
    return role, int((is_test & touch).sum())


def loso_folds(src, status, keep):
    """Leave-one-source-out folds whose held-out source has >= 2 classes that also occur in training."""
    d = pd.DataFrame({"src": src[keep], "y": status[keep]})
    folds = []
    for s in sorted(d.src.unique()):
        te_cls = set(d[d.src == s].y.unique())
        tr_cls = set(d[d.src != s].y.unique())
        shared = sorted(te_cls & tr_cls)
        folds.append({"source": s, "test_classes": sorted(te_cls), "classes_in_train": shared,
                      "classes_without_training_data": sorted(te_cls - tr_cls),
                      "eligible": len(shared) >= 2})
    return folds


def prepare_samh(out):
    df = C.load_samh()
    status = df["status"].to_numpy()
    y = np.array([C.SAMH_CLASSES.index(s) for s in status])
    g, st = C.dedup_and_group(df["statement"].tolist(), status)
    keep, comp = g["keep"], g["comp"]
    # P1
    role_p1 = C.split_stratified(y, seed=42)
    # P2 (group roles for every row; rows that are not `keep` are dropped by the caller)
    role_k = C.split_grouped(y, comp, mask=keep, seed=42)
    comp_role = pd.Series(role_k[keep], index=comp[keep])
    comp_role = comp_role[~comp_role.index.duplicated()]
    role_p2 = comp_role.reindex(comp).to_numpy().astype(np.int8)
    assert C.check_groups(np.where(keep, role_p2, -1), comp) == 0
    # sources
    src, mtype, sim, amb, resolved, blocks, near_stats = match_sources(df)
    design = choose_p3_design(src, status, keep)
    role_p3, dropped_touch = p3_roles(src, comp, keep, status, design)
    meta = pd.DataFrame({"rid": df.index.to_numpy(), "status": status, "y": y, "keep": keep,
                         "exact_gid": df.index.to_numpy()[g["exact_gid"]], "comp": df.index.to_numpy()[comp],
                         "role_p1": role_p1, "role_p2": role_p2, "role_p3": role_p3,
                         "source": src, "match": mtype, "match_sim": sim, "match_ambiguous": amb,
                         "match_resolved_by": resolved, "block": blocks})
    meta.to_csv(os.path.join(C.CACHE, "samh_meta.csv"), index=False)
    # ------------------------------------------------------------------ report (counts only)
    rep = {"rows_after_dropna": int(len(df)), "dedup": st}
    for name, r in [("P1", role_p1), ("P2", np.where(keep, role_p2, -1)), ("P3", np.where(keep, role_p3, -1))]:
        rep[f"{name}_sizes"] = {rn: int((r == rv).sum()) for rn, rv in [("train", 0), ("val", 1), ("test", 2), ("unused", -1)]}
        rep[f"{name}_class_by_role"] = {rn: pd.Series(status[r == rv]).value_counts().to_dict() for rn, rv in [("train", 0), ("val", 1), ("test", 2)]}
    rep["P2_cross_split_exact_twins_in_P1"] = int(_twins_across(role_p1, g["exact_gid"]))
    rep["P2_cross_split_near_groups_in_P1"] = int(_twins_across(role_p1, comp))
    cov = pd.crosstab(meta.source, meta.status)
    rep["source_coverage_all_rows"] = {s: {c: int(v) for c, v in row.items() if v} for s, row in cov.iterrows()}
    covk = pd.crosstab(meta.source[keep], meta.status[keep])
    rep["source_coverage_dedup_rows"] = {s: {c: int(v) for c, v in row.items() if v} for s, row in covk.iterrows()}
    rep["match_type_counts"] = meta.match.value_counts().to_dict()
    rep["match_ambiguous_rows"] = int(amb.sum())
    rep["match_ambiguous_resolved_by"] = pd.Series(resolved[amb]).value_counts().to_dict()
    rep["near_match"] = near_stats
    # source label consistency: does the SAMH status equal the mapped label of the matched source?
    cons = {}
    for s in SRC_LABELS:
        m = src == s
        cons[s] = {"rows": int(m.sum()), "status_in_source_label_set": int(np.isin(status[m], list(SRC_LABELS[s].values())).sum())}
    rep["source_label_consistency"] = cons
    agree = pd.crosstab(meta.source, meta.block)
    rep["text_source_vs_positional_block"] = {s: {b: int(v) for b, v in row.items() if v} for s, row in agree.iterrows()}
    rep["unmatched_rows_by_block"] = meta[meta.source == "unmatched"].block.value_counts().to_dict()
    rep["unmatched_rows_by_status"] = meta[meta.source == "unmatched"].status.value_counts().to_dict()
    rep["P3_design"] = design
    rep["P3_test_rows_dropped_near_dup_touching_train_sources"] = dropped_touch
    rep["LOSO_folds"] = loso_folds(src, status, keep)
    out["SAMH"] = rep
    print(json.dumps(rep["P3_design"]), rep["P3_sizes"])
    return meta


def _twins_across(role, gid):
    d = pd.DataFrame({"r": role, "g": gid})
    d = d[d.r >= 0]
    return (d.groupby("g")["r"].nunique() > 1).sum()


def prepare_single(name, texts, labels, out):
    labels = np.asarray(labels)
    g, st = C.dedup_and_group(list(texts), labels)
    keep, comp = g["keep"], g["comp"]
    role_p1 = C.split_stratified(labels, seed=42)
    role_k = C.split_grouped(labels, comp, mask=keep, seed=42)
    comp_role = pd.Series(role_k[keep], index=comp[keep])
    comp_role = comp_role[~comp_role.index.duplicated()]
    role_p2 = comp_role.reindex(comp).to_numpy().astype(np.int8)
    assert C.check_groups(np.where(keep, role_p2, -1), comp) == 0
    meta = pd.DataFrame({"pos": np.arange(len(labels)), "y": labels, "keep": keep, "exact_gid": g["exact_gid"],
                         "comp": comp, "role_p1": role_p1, "role_p2": role_p2})
    meta.to_csv(os.path.join(C.CACHE, f"{name}_meta.csv"), index=False)
    rep = {"rows": int(len(labels)), "dedup": st, "classes": pd.Series(labels).value_counts().to_dict()}
    for cname, r in [("P1", role_p1), ("P2", np.where(keep, role_p2, -1))]:
        rep[f"{cname}_sizes"] = {rn: int((r == rv).sum()) for rn, rv in [("train", 0), ("val", 1), ("test", 2), ("unused", -1)]}
    rep["P1_cross_split_exact_groups"] = int(_twins_across(role_p1, g["exact_gid"]))
    rep["P1_cross_split_near_groups"] = int(_twins_across(role_p1, comp))
    out[name] = rep
    return meta


def main():
    out = {}
    t = C.Timer()
    prepare_samh(out)
    d = C.load_tweets_gargmanas()
    prepare_single("tweets_gargmanas", d["message to examine"].tolist(), d["label (depression result)"].to_numpy(), out)
    d = C.load_depression_reddit()
    prepare_single("depression_reddit", d["clean_text"].tolist(), d["is_depression"].to_numpy(), out)
    d = C.load_suicide_tweets().dropna()
    lab = np.array([0 if v == "Not Suicide post" else 1 for v in d["Suicide"]])
    prepare_single("suicide_tweets", d["Tweet"].tolist(), lab, out)
    # extra: keyword artefact in the gargmanas tweets (counts only)
    d = C.load_tweets_gargmanas()
    has = d["message to examine"].str.lower().str.contains("depress", regex=False)
    lab = d["label (depression result)"]
    out["tweets_gargmanas"]["keyword_depress"] = {
        "label1_rows": int((lab == 1).sum()), "label1_with_depress": int((has & (lab == 1)).sum()),
        "label0_rows": int((lab == 0).sum()), "label0_with_depress": int((has & (lab == 0)).sum())}
    out["seconds"] = t()
    with open(os.path.join(C.RES, "data_prep.json"), "w", encoding="utf-8") as f:
        json.dump(C.to_jsonable(out), f, ensure_ascii=False, indent=1)
    print("done", t())


if __name__ == "__main__":
    main()
