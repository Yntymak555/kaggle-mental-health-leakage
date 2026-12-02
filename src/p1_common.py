# -*- coding: utf-8 -*-
"""Paper 1 (leakage audit of Kaggle notebooks): shared data loading, splits, dedup, metrics, I/O.

Nothing here prints or saves post text: results and logs carry counts, ids and numbers only.
Derived caches that do contain text (preprocessed statements) live in data/p1/, not in results/.
"""
import json
import os
import platform
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "data_raw", "kaggle", "extracted")
CACHE = os.path.join(ROOT, "data", "p1")
RES = os.path.join(ROOT, "results", "p1")
PRED = os.path.join(RES, "pred")
for _d in (CACHE, RES, PRED):
    os.makedirs(_d, exist_ok=True)

SAMH_CLASSES = ["Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"]
SEEDS_NEURAL = [42, 43, 44]
BOOT_N = 1000
BOOT_SEED = 20261130
NEAR_THR = 0.90
NEAR_CHARS = 1500

# NLTK English stop words as shipped until 2024 (179 words). The 2026 nltk_data list has 19 more
# contractions with apostrophes ("he'd", "i'm", ...); the audited notebooks ran with the 179-word list.
STOP179 = """i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself yourselves
he him his himself she she's her hers herself it it's its itself they them their theirs themselves what which
who whom this that that'll these those am is are was were be been being have has had having do does did doing
a an the and but if or because as until while of at by for with about against between into through during
before after above below to from up down in out on off over under again further then once here there when
where why how all any both each few more most other some such no nor not only own same so than too very s t
can will just don don't should should've now d ll m o re ve y ain aren aren't couldn couldn't didn didn't
doesn doesn't hadn hadn't hasn hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't needn needn't
shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn wouldn't""".split()
assert len(STOP179) == 179


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------
def samh_path():
    return os.path.join(EXT, "samh", "Combined Data.csv")


def load_samh_raw():
    """Combined Data.csv as published: unnamed index -> 'rid', columns statement, status (53043 rows)."""
    df = pd.read_csv(samh_path(), index_col=0)
    df.index.name = "rid"
    return df


def load_samh():
    """After dropna (what every audited SAMH notebook except NB04 does): 52681 rows, rid kept."""
    df = load_samh_raw()
    df = df.dropna()
    return df


def load_tweets_gargmanas():
    return pd.read_csv(os.path.join(EXT, "gargmanas_sentimental-analysis-for-tweets", "sentiment_tweets3.csv"))


def load_depression_reddit():
    return pd.read_csv(os.path.join(EXT, "infamouscoder_depression-reddit-cleaned", "depression_dataset_reddit_cleaned.csv"))


def load_suicide_tweets():
    return pd.read_csv(os.path.join(EXT, "aunanya875_suicidal-tweet-detection-dataset", "Suicide_Ideation_Dataset(Twitter-based).csv"))


def load_sources():
    """The eight downloaded SAMH source datasets as {name: DataFrame[text fields..., src_label]}.
    Dreaddit / Human Stress Prediction was deliberately not downloaded."""
    S = {}
    d = pd.read_csv(os.path.join(EXT, "kreeshrajani_3k-conversations-dataset-for-chatbot", "Conversation.csv"))
    S["conversations"] = pd.DataFrame({"t_question": d["question"], "t_answer": d["answer"], "src_label": "none"})
    d = load_depression_reddit()
    S["depression_reddit"] = pd.DataFrame({"t_text": d["clean_text"], "src_label": d["is_depression"].astype(str)})
    d = pd.read_csv(os.path.join(EXT, "michellevp_predicting-anxiety-in-mental-health-data", "healthanxiety_dataset.csv"))
    S["health_anxiety"] = pd.DataFrame({"t_post": d["post"], "src_label": d["subreddit"]})
    d = pd.read_csv(os.path.join(EXT, "michellevp_mental-health-dataset-bipolar", "bipolar_dataset.csv"), sep=";", encoding="cp1252")
    S["bipolar"] = pd.DataFrame({"t_post": d["post"], "src_label": d["subreddit"]})
    d = pd.read_csv(os.path.join(EXT, "neelghoshal_reddit-mental-health-data", "data_to_be_cleansed.csv"))
    S["reddit_mh"] = pd.DataFrame({"t_text": d["text"], "t_title": d["title"],
                                   "t_title_text": d["title"].fillna("") + " " + d["text"].fillna(""),
                                   "src_label": d["target"].astype(str)})
    d = pd.read_excel(os.path.join(EXT, "sahasourav17_students-anxiety-and-depression-dataset", "dataset.xlsx"))
    S["students"] = pd.DataFrame({"t_text": d["text"], "src_label": d["label"].astype(str)})
    d = pd.read_csv(os.path.join(EXT, "aradhakkandhari_suicidal-mental-health-dataset", "mental-health.csv"))
    S["suicidal_mh"] = pd.DataFrame({"t_text": d["text"], "src_label": d["label"].astype(str)})
    d = load_suicide_tweets()
    S["suicide_tweets"] = pd.DataFrame({"t_text": d["Tweet"], "src_label": d["Suicide"].astype(str).str.strip()})
    return S


# ----------------------------------------------------------------------------------------------
# normalisation, exact and near duplicates
# ----------------------------------------------------------------------------------------------
_WS = re.compile(r"\s+")


def norm_text(s):
    """Lower-case and collapse whitespace (the P2 exact-duplicate key)."""
    if not isinstance(s, str):
        return ""
    return _WS.sub(" ", s.lower()).strip()


def exact_groups(norms):
    """Integer group id per row: rows with the same normalised text share an id (id = first row position)."""
    first = {}
    gid = np.empty(len(norms), dtype=np.int64)
    for i, t in enumerate(norms):
        gid[i] = first.setdefault(t, i)
    return gid


def _nd_chunk(Xc, XT, start, thr):
    S = (Xc @ XT).tocoo()
    m = (S.data >= thr) & (S.row + start < S.col)
    return np.stack([S.row[m] + start, S.col[m]], 1).astype(np.int64), S.data[m].astype(np.float32)


def tfidf_char5(texts, n_chars=NEAR_CHARS, fit_texts=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), lowercase=True, dtype=np.float32)
    cut = [t[:n_chars] for t in texts]
    if fit_texts is None:
        X = vec.fit_transform(cut)
    else:
        vec.fit([t[:n_chars] for t in fit_texts])
        X = vec.transform(cut)
    return vec, X.tocsr()


def cosine_pairs(X, Y=None, thr=NEAR_THR, chunk=400, n_jobs=16):
    """All pairs (i, j) with cosine(X_i, Y_j) >= thr. X, Y are L2-normalised CSR matrices.
    If Y is None the pairs are within X with i < j. Exact (no approximation); chunked and parallel."""
    from joblib import Parallel, delayed
    within = Y is None
    YT = (X if within else Y).T.tocsr()
    # drop features that cannot contribute (df == 0 on the other side) to shrink the product
    starts = list(range(0, X.shape[0], chunk))
    if within:
        out = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")(
            delayed(_nd_chunk)(X[s:s + chunk], YT, s, thr) for s in starts)
    else:
        out = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")(
            delayed(_cross_chunk)(X[s:s + chunk], YT, s, thr) for s in starts)
    pairs = np.concatenate([o[0] for o in out]) if out else np.zeros((0, 2), np.int64)
    sims = np.concatenate([o[1] for o in out]) if out else np.zeros(0, np.float32)
    return pairs, sims


def _cross_chunk(Xc, YT, start, thr):
    S = (Xc @ YT).tocoo()
    m = S.data >= thr
    return np.stack([S.row[m] + start, S.col[m]], 1).astype(np.int64), S.data[m].astype(np.float32)


def best_cross_match(X, Y, chunk=400, n_jobs=16):
    """For each row of X the best cosine against rows of Y and its argmax."""
    from joblib import Parallel, delayed
    YT = Y.T.tocsr()
    starts = list(range(0, X.shape[0], chunk))
    out = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="1M")(
        delayed(_best_chunk)(X[s:s + chunk], YT) for s in starts)
    best = np.concatenate([o[0] for o in out]) if out else np.zeros(0, np.float32)
    arg = np.concatenate([o[1] for o in out]) if out else np.zeros(0, np.int64)
    return best, arg


def _best_chunk(Xc, YT):
    S = (Xc @ YT).tocsr()
    best = np.zeros(S.shape[0], np.float32)
    arg = np.full(S.shape[0], -1, np.int64)
    for i in range(S.shape[0]):
        a, b = S.indptr[i], S.indptr[i + 1]
        if b > a:
            k = a + int(np.argmax(S.data[a:b]))
            best[i] = S.data[k]
            arg[i] = S.indices[k]
    return best, arg


def union_find(n, pairs):
    parent = np.arange(n)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def dedup_and_group(texts, labels, n_jobs=16, verbose=True):
    """P2 preparation on one corpus (row order = priority).

    Returns a dict with per-row arrays:
      keep      : True for the first occurrence of each normalised text (exact duplicates removed)
      exact_gid : exact-duplicate group (row position of the first occurrence)
      comp      : near-duplicate component id over kept rows (char 5-gram TF-IDF cosine >= 0.90 on the
                  first 1,500 characters, connected components); for removed rows = component of their kept twin
    and a stats dict with counts only."""
    t0 = time.time()
    norms = [norm_text(t) for t in texts]
    gid = exact_groups(norms)
    keep = gid == np.arange(len(norms))
    lab = np.asarray(labels)
    # label conflicts inside exact groups
    df = pd.DataFrame({"g": gid, "y": lab})
    nlab = df.groupby("g")["y"].nunique()
    gsize = df.groupby("g").size()
    conflict_groups = nlab[nlab > 1].index
    stats = {
        "n_rows": int(len(norms)),
        "n_unique_norm": int(keep.sum()),
        "exact_rows_removed": int((~keep).sum()),
        "exact_groups_with_dups": int((gsize > 1).sum()),
        "exact_groups_label_conflict": int(len(conflict_groups)),
        "exact_rows_in_conflict_groups": int(gsize[conflict_groups].sum()),
        "empty_after_norm": int(sum(1 for t in norms if t == "")),
    }
    kept_idx = np.where(keep)[0]
    kept_norms = [norms[i] for i in kept_idx]
    _, X = tfidf_char5(kept_norms)
    pairs, sims = cosine_pairs(X, thr=NEAR_THR, n_jobs=n_jobs)
    comp_k = union_find(len(kept_idx), pairs)
    comp = np.empty(len(norms), dtype=np.int64)
    comp[kept_idx] = kept_idx[comp_k]          # component id expressed as a row position
    comp[~keep] = comp[gid[~keep]]
    csize = pd.Series(comp_k).value_counts()
    multi = csize[csize > 1]
    # label conflicts inside near-dup components (kept rows)
    dk = pd.DataFrame({"c": comp_k, "y": lab[kept_idx]})
    cl = dk.groupby("c")["y"].nunique()
    stats.update({
        "near_pairs_ge_thr": int(len(pairs)),
        "near_components_size_gt1": int(len(multi)),
        "near_rows_grouped": int(multi.sum()),
        "near_rows_grouped_beyond_first": int(multi.sum() - len(multi)),
        "near_components_label_conflict": int((cl > 1).sum()),
        "near_largest_component": int(csize.max()) if len(csize) else 0,
        "near_threshold": NEAR_THR, "near_chars": NEAR_CHARS, "near_features": int(X.shape[1]),
        "seconds": round(time.time() - t0, 1),
    })
    if verbose:
        print("dedup:", json.dumps(stats))
    return {"keep": keep, "exact_gid": gid, "comp": comp, "norms": norms}, stats


# ----------------------------------------------------------------------------------------------
# splits (roles: 0 train, 1 validation, 2 test, -1 not used)
# ----------------------------------------------------------------------------------------------
def split_stratified(y, seed=42, test=0.2, val=0.1):
    """P1: stratified train/validation/test (default 70/10/20) over all rows."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    y = np.asarray(y)
    tr, te = train_test_split(idx, test_size=test, random_state=seed, stratify=y)
    tr, va = train_test_split(tr, test_size=val / (1 - test), random_state=seed, stratify=y[tr])
    role = np.full(len(y), -1, np.int8)
    role[tr], role[va], role[te] = 0, 1, 2
    return role


def split_grouped(y, groups, mask=None, seed=42, n_test_folds=5, n_val_folds=8):
    """P2: group-aware stratified split (StratifiedGroupKFold): 1/5 of groups -> test, then 1/8 of the
    rest -> validation (= 70/10/20). Rows outside `mask` get role -1."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y)
    groups = np.asarray(groups)
    if mask is None:
        mask = np.ones(len(y), bool)
    idx = np.where(mask)[0]
    role = np.full(len(y), -1, np.int8)
    sgk = StratifiedGroupKFold(n_splits=n_test_folds, shuffle=True, random_state=seed)
    tr, te = next(sgk.split(idx, y[idx], groups[idx]))
    tr_idx, te_idx = idx[tr], idx[te]
    sgk2 = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=seed)
    tr2, va2 = next(sgk2.split(tr_idx, y[tr_idx], groups[tr_idx]))
    role[tr_idx[tr2]], role[tr_idx[va2]], role[te_idx] = 0, 1, 2
    return role


def check_groups(role, groups):
    """Number of groups that appear in more than one role (must be 0 for a group-aware split)."""
    d = pd.DataFrame({"r": role, "g": groups})
    d = d[d.r >= 0]
    return int((d.groupby("g")["r"].nunique() > 1).sum())


# ----------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------
def _f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    p = cm.sum(0).astype(float)
    t = cm.sum(1).astype(float)
    denom = p + t
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return f1


def metrics(y_true, y_pred, labels, names=None):
    """accuracy, macro-F1 and weighted-F1 over `labels` (the classes present in y_true), per-class F1."""
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    names = names or [str(l) for l in labels]
    pc = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class_f1": {names[i]: float(pc[i]) for i in range(len(labels))},
        "support": {names[i]: int((y_true == labels[i]).sum()) for i in range(len(labels))},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def _codes(y_true, y_preds, labels):
    lab_index = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    yt = np.array([lab_index.get(v, -1) for v in y_true])
    yps = [np.array([lab_index.get(v, k) for v in yp]) for yp in y_preds]   # unknown prediction -> extra column
    return yt, yps, k


def _acc_f1(yt, yp, k, idx):
    t = yt[idx]
    p = yp[idx]
    acc = float((t == p).mean())
    cm = np.bincount(t * (k + 1) + p, minlength=k * (k + 1)).reshape(k, k + 1)
    tp = cm[np.arange(k), np.arange(k)].astype(float)
    pred_cnt = np.bincount(p, minlength=k + 1)[:k].astype(float)
    true_cnt = cm.sum(1).astype(float)
    denom = pred_cnt + true_cnt
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return acc, float(f1.mean())


def bootstrap(y_true, y_preds, labels, n=BOOT_N, seed=BOOT_SEED):
    """95 % percentile intervals for accuracy and macro-F1 (over `labels`). `y_preds` is a list of
    prediction vectors on the SAME test rows (e.g. several training seeds); each resample scores the
    mean over them, so the interval covers test-row sampling of the seed-averaged metric."""
    yt, yps, k = _codes(y_true, y_preds, labels)
    rng = np.random.default_rng(seed)
    N = len(yt)
    accs, f1s = np.empty(n), np.empty(n)
    for b in range(n):
        idx = rng.integers(0, N, N)
        r = [_acc_f1(yt, yp, k, idx) for yp in yps]
        accs[b] = np.mean([x[0] for x in r])
        f1s[b] = np.mean([x[1] for x in r])
    full = [_acc_f1(yt, yp, k, np.arange(N)) for yp in yps]
    return {
        "accuracy": float(np.mean([x[0] for x in full])),
        "accuracy_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "macro_f1": float(np.mean([x[1] for x in full])),
        "macro_f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        "n_boot": n, "boot_seed": seed,
        "_acc_samples": accs, "_f1_samples": f1s,
    }


def diff_unpaired(b0, b1):
    """Interval of (P0 - Px) from independent bootstrap samples of two different test sets."""
    da = b0["_acc_samples"] - b1["_acc_samples"]
    df = b0["_f1_samples"] - b1["_f1_samples"]
    return {
        "accuracy_diff": b0["accuracy"] - b1["accuracy"],
        "accuracy_diff_ci95_unpaired": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "macro_f1_diff": b0["macro_f1"] - b1["macro_f1"],
        "macro_f1_diff_ci95_unpaired": [float(np.percentile(df, 2.5)), float(np.percentile(df, 97.5))],
    }


def strip_samples(b):
    return {k: v for k, v in b.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------------------------
# run records
# ----------------------------------------------------------------------------------------------
def lib_versions():
    vers = {"python": platform.python_version(), "platform": platform.platform()}
    for m in ["numpy", "pandas", "sklearn", "scipy", "xgboost", "imblearn", "nltk", "spacy", "lightgbm",
              "emoji", "bs4", "torch", "transformers"]:
        mod = sys.modules.get(m)
        if mod is not None:
            vers[m] = getattr(mod, "__version__", "?")
    return vers


def class_counts(y, names=None):
    s = pd.Series(np.asarray(y)).value_counts().sort_index()
    if names is not None:
        return {names[int(k)] if isinstance(k, (int, np.integer)) else str(k): int(v) for k, v in s.items()}
    return {str(k): int(v) for k, v in s.items()}


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def save_run(nb, cond, record):
    record = dict(record)
    record.setdefault("notebook", nb)
    record.setdefault("condition", cond)
    record.setdefault("finished", time.strftime("%Y-%m-%d %H:%M:%S"))
    record["library_versions"] = lib_versions()
    path = os.path.join(RES, f"{nb}_{cond}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(record), f, ensure_ascii=False, indent=1)
    return path


def save_pred(nb, cond, tag, **arrays):
    path = os.path.join(PRED, f"{nb}_{cond}_{tag}.npz")
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return os.path.relpath(path, ROOT)


def runlog(line):
    with open(os.path.join(RES, "RUNLOG.md"), "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def evaluate_block(y_true, preds, labels, names, published=None):
    """Metrics for one model on one test set; `preds` is a list (one vector per seed)."""
    per_seed = [metrics(y_true, p, labels, names) for p in preds]
    b = bootstrap(y_true, preds, labels)
    out = {"per_seed": per_seed, "bootstrap": strip_samples(b),
           "accuracy": b["accuracy"], "macro_f1": b["macro_f1"],
           "weighted_f1": float(np.mean([m["weighted_f1"] for m in per_seed])),
           "per_class_f1": {n: float(np.mean([m["per_class_f1"][n] for m in per_seed])) for n in names},
           "accuracy_ci95": b["accuracy_ci95"], "macro_f1_ci95": b["macro_f1_ci95"]}
    if len(preds) > 1:
        out["accuracy_sd_seeds"] = float(np.std([m["accuracy"] for m in per_seed], ddof=1))
        out["macro_f1_sd_seeds"] = float(np.std([m["macro_f1"] for m in per_seed], ddof=1))
    if published:
        out["published"] = published
    return out, b


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return round(time.time() - self.t0, 1)


# ----------------------------------------------------------------------------------------------
# condition driver
# ----------------------------------------------------------------------------------------------
_META = {}


def samh_meta():
    if "samh" not in _META:
        _META["samh"] = pd.read_csv(os.path.join(CACHE, "samh_meta.csv")).set_index("rid")
    return _META["samh"]


def single_meta(name):
    if name not in _META:
        _META[name] = pd.read_csv(os.path.join(CACHE, f"{name}_meta.csv")).set_index("pos")
    return _META[name]


def roles_for(meta_rows, cond):
    """Roles for the rows a notebook actually uses (in the notebook's own row order).
    P1: canonical stratified roles. P2/P3: exact duplicates removed inside these rows (first occurrence in
    this order kept), canonical group-aware roles for the rest."""
    if cond == "P1":
        return meta_rows["role_p1"].to_numpy()
    keep = ~pd.Series(meta_rows["exact_gid"].to_numpy()).duplicated().to_numpy()
    col = {"P2": "role_p2", "P3": "role_p3"}[cond]
    return np.where(keep, meta_rows[col].to_numpy(), -1).astype(np.int8)


COND_TEXT = {
    "P1": "split first (canonical stratified 70/10/20, seed 42); every fitted step on train only; validation for selection; test scored once",
    "P2": "P1 after removing exact duplicates (lower-case + whitespace) and grouping near-duplicates (char 5-gram TF-IDF cosine >= 0.90, first 1,500 chars); group-aware stratified 70/10/20, seed 42",
    "P3": "P2 dedup + split by recovered source dataset (sources wholly in train or test; test rows whose near-duplicate group touches a training source dropped); validation = group-aware 1/8 of training-source rows",
}


def run_condition(nb, cond, df, role, ycol, labels, names, fit_fn, seeds, config, deviations,
                  published=None, id_col=None, select_metric="accuracy", extra=None):
    """Generic P1/P2/P3 run. `fit_fn(train, val, test, seed)` -> {"models": {name: {"val_pred", "test_pred",
    optional "test_proba", optional "val_proba", optional "info"}}, optional "info"}.
    The model is selected on validation `select_metric` (mean over seeds); the test part is scored once per model."""
    tm = Timer()
    tr, va, te = df[role == 0], df[role == 1], df[role == 2]
    outs = []
    for s in seeds:
        o = fit_fn(tr, va, te, s)
        outs.append(o)
        print(f"{nb} {cond} seed {s} done {tm()} s", flush=True)
    model_names = list(outs[0]["models"].keys())
    yv, yt = va[ycol].to_numpy(), te[ycol].to_numpy()
    val_labels = [l for l in labels if (yv == l).any()]
    test_labels = [l for l in labels if (yt == l).any()]
    test_names = [names[labels.index(l)] for l in test_labels]
    models = {}
    val_score = {}
    for m in model_names:
        preds = [o["models"][m]["test_pred"] for o in outs]
        ev, _ = evaluate_block(yt, preds, test_labels, test_names)
        vm = [metrics(yv, o["models"][m]["val_pred"], val_labels) for o in outs] if len(yv) else []
        val_score[m] = float(np.mean([v[select_metric] for v in vm])) if vm else float("nan")
        models[m] = {"test": ev, "val": {"accuracy": float(np.mean([v["accuracy"] for v in vm])) if vm else None,
                                         "macro_f1": float(np.mean([v["macro_f1"] for v in vm])) if vm else None},
                     "info": [o["models"][m].get("info") for o in outs]}
        arrays = {"y_true": yt, "y_pred": np.stack(preds), "labels": np.array(labels), "names": np.array(names),
                  "seeds": np.array([-1 if s is None else s for s in seeds])}
        if id_col is not None:
            arrays["ids"] = te[id_col].to_numpy() if id_col in te.columns else te.index.to_numpy()
        if "test_proba" in outs[0]["models"][m]:
            arrays["proba"] = np.stack([o["models"][m]["test_proba"] for o in outs]).astype(np.float32)
        models[m]["pred_file"] = save_pred(nb, cond, m.replace(" ", "_"), **arrays)
    selected = max(model_names, key=lambda m: val_score[m]) if len(model_names) > 1 else model_names[0]
    for m in model_names:
        models[m]["selected_on_validation"] = (m == selected)
    rec = {
        "condition_text": COND_TEXT.get(cond, cond), "config": config, "deviations": deviations,
        "seeds": seeds, "selection": f"validation {select_metric} (mean over seeds)" if len(model_names) > 1 else "single model",
        "sizes": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)), "unused": int((role < 0).sum()),
                  "train_classes": class_counts(tr[ycol], None), "val_classes": class_counts(va[ycol], None),
                  "test_classes": class_counts(te[ycol], None)},
        "test_labels": test_names,
        "models": models, "selected_model": selected,
        "headline": {"model": selected, **{k: models[selected]["test"][k] for k in
                     ["accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "weighted_f1", "per_class_f1"]}},
        "published": published, "runtime_seconds": tm(),
        "fit_info": [o.get("info") for o in outs],
    }
    if extra:
        rec.update(extra)
    save_run(nb, cond, rec)
    h = rec["headline"]
    runlog(f"- {time.strftime('%Y-%m-%d %H:%M')} {nb} {cond}: model {selected}, acc {h['accuracy']:.4f}, macro-F1 {h['macro_f1']:.4f}, "
           f"n_train {len(tr)}, n_test {len(te)}, {tm()} s")
    return rec


def p0_record(nb, y_true, preds_by_model, labels, names, headline, published, config, deviations, runtime,
              sizes, id_values=None, proba_by_model=None, extra=None, match_key="accuracy", seeds=None):
    """P0 record: every published model scored on the published test split; `headline` is the model the
    notebook reports as its result. Match = |reproduced - published| <= 0.01 on `match_key`."""
    models = {}
    yt = np.asarray(y_true)
    test_labels = [l for l in labels if (yt == l).any()]
    test_names = [names[labels.index(l)] for l in test_labels]
    for m, preds in preds_by_model.items():
        ev, _ = evaluate_block(yt, preds, test_labels, test_names)
        pub = (published or {}).get("models", {}).get(m)
        if pub:
            ev["published"] = pub
            comp = {}
            for k, v in pub.items():
                if k in ("accuracy", "macro_f1", "weighted_f1") and isinstance(v, (int, float)):
                    comp[k] = {"published": v, "reproduced": ev[k], "abs_diff": abs(ev[k] - v), "within_0.01": abs(ev[k] - v) <= 0.01}
            ev["match"] = comp
        arrays = {"y_true": yt, "y_pred": np.stack(preds), "labels": np.array(labels), "names": np.array(names),
                  "seeds": np.array(seeds if seeds else [-1] * len(preds))}
        if id_values is not None:
            arrays["ids"] = np.asarray(id_values)
        if proba_by_model and m in proba_by_model:
            arrays["proba"] = np.stack(proba_by_model[m]).astype(np.float32)
        ev["pred_file"] = save_pred(nb, "P0" if not (extra or {}).get("variant") else f"P0{extra['variant']}", m.replace(" ", "_"), **arrays)
        models[m] = {"test": ev}
    h = models[headline]["test"]
    rec = {"condition_text": "P0: pipeline as published (same preprocessing, split call and seed, resampling, vectorizer, model, hyper-parameters and evaluation)",
           "config": config, "deviations": deviations, "sizes": sizes, "test_labels": test_names,
           "models": models, "selected_model": headline,
           "headline": {"model": headline, **{k: h[k] for k in ["accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "weighted_f1", "per_class_f1"]},
                        "match": h.get("match")},
           "published": published, "runtime_seconds": runtime, "seeds": seeds}
    if extra:
        rec.update(extra)
    return rec
