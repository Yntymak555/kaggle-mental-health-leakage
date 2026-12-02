# -*- coding: utf-8 -*-
"""Collect every run of paper 1 into results/p1/summary.csv and results/p1/summary.json.

    python -I src/p1_summary.py

One row per notebook x condition (the headline model: for P0 the model the notebook reports, for P1-P3 the model chosen
on validation). Inflation = P0 minus P1, P2 and P3 (accuracy and macro-F1). The test sets of P0 and of P1-P3 never coincide
(P1 splits differently, P2/P3 drop duplicates and regroup), so the interval of the difference is an UNPAIRED bootstrap (independent resampling of
the two test sets, 1,000 draws each); each condition's own 95 % interval is reported as well.
For SAMH P1/P2 rows, macro-F1 is also given over the six classes that the P3 test set contains (no Personality disorder),
so that P2 and P3 can be compared on the same class set.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

DATASET = {"NB01": "SAMH", "NB02": "SAMH", "NB03": "SAMH (20k sample)", "NB04": "SAMH", "NB05": "SAMH (20k sample)", "NB06": "gargmanas tweets",
           "NB07": "depression-reddit-cleaned", "NB08": "suicidal tweets", "NB09": "SAMH", "NB10": "SAMH", "NB11": "SAMH",
           "NB12": "SAMH (6k sample)", "NEW_LR": "SAMH", "ROBERTA_SAMH": "SAMH", "ENSEMBLE": "SAMH", "SOURCE_PROBE": "SAMH"}
ORDER = ["P0", "P0a", "P0b", "P1", "P2", "P3", "P3LOSO"]


def pred_files(nb, cond, rec):
    m = rec.get("selected_model")
    if nb == "NB07" and cond == "P0":
        return sorted(glob.glob(os.path.join(C.PRED, "NB07_P0_RoBERTa_finetuned_split*.npz")))
    if nb == "ENSEMBLE":
        return [os.path.join(C.PRED, f"ENSEMBLE_{cond}_notebooks.npz")]
    if nb == "SOURCE_PROBE":
        return [os.path.join(C.PRED, "SOURCE_PROBE_P2_text_to_source.npz")]
    if nb == "NEW_LR" and cond == "P3LOSO":
        return [os.path.join(C.PRED, "NEW_LR_P3LOSO_TFIDF12_LR_balanced.npz")]
    mm = rec["models"][m]
    f = mm.get("pred_file") or mm["test"].get("pred_file")
    return [os.path.join(C.ROOT, f)]


def boot_files(files, restrict=None):
    """Bootstrap (accuracy, macro-F1) for the headline predictions; several files = several test sets (mean)."""
    bs = []
    for f in files:
        z = np.load(f)
        y, P = z["y_true"], z["y_pred"]
        labels = [l for l in np.unique(y)]
        if restrict is not None:
            keep = np.isin(y, restrict)
            y, P = y[keep], P[:, keep]
            labels = [l for l in restrict if (y == l).any()]
        bs.append(C.bootstrap(y, list(P), labels))
    if len(bs) == 1:
        return bs[0]
    out = {"accuracy": float(np.mean([b["accuracy"] for b in bs])), "macro_f1": float(np.mean([b["macro_f1"] for b in bs])),
           "_acc_samples": np.mean([b["_acc_samples"] for b in bs], 0), "_f1_samples": np.mean([b["_f1_samples"] for b in bs], 0)}
    out["accuracy_ci95"] = [float(np.percentile(out["_acc_samples"], q)) for q in (2.5, 97.5)]
    out["macro_f1_ci95"] = [float(np.percentile(out["_f1_samples"], q)) for q in (2.5, 97.5)]
    return out


def published_value(rec):
    pub = rec.get("published") or {}
    hm = pub.get("headline_model")
    mods = pub.get("models") or {}
    if hm in mods:
        return pub.get("metric"), mods[hm].get("accuracy"), mods[hm].get("macro_f1")
    return pub.get("metric"), None, None


def main():
    recs = {}
    for f in sorted(glob.glob(os.path.join(C.RES, "*.json"))):
        name = os.path.basename(f)[:-5]
        mt = re.match(r"^(NB\d\d|NEW_LR|ROBERTA_SAMH|ENSEMBLE|SOURCE_PROBE)_(P\w+)$", name)
        if not mt:
            continue
        recs[(mt.group(1), mt.group(2))] = json.load(open(f, encoding="utf-8"))
    p3_classes = [C.SAMH_CLASSES.index(c) for c in json.load(open(os.path.join(C.RES, "data_prep.json"), encoding="utf-8"))["SAMH"]["P3_design"]["test_classes"]]
    boots, rows = {}, []
    for (nb, cond), rec in sorted(recs.items(), key=lambda kv: (kv[0][0], ORDER.index(kv[0][1]) if kv[0][1] in ORDER else 99)):
        row = {"notebook": nb, "dataset": DATASET.get(nb, ""), "condition": cond}
        if rec.get("status") in ("failed", "skipped", "record_only"):
            row.update({"status": rec["status"], "notes": rec.get("reason", "")})
            rows.append(row)
            continue
        h = rec["headline"]
        files = pred_files(nb, cond, rec)
        b = boot_files(files)
        boots[(nb, cond)] = b
        sizes = rec.get("sizes", {})
        sel = rec.get("selected_model")
        n_seeds = len(rec.get("runs") or []) if (nb == "NB07" and cond == "P0") else len(rec.get("seeds") or [None])
        mrec = rec.get("models", {}).get(sel, {})
        test = mrec.get("test", {}) if isinstance(mrec, dict) else {}
        row.update({"status": "ok", "model": h.get("model"), "n_train": sizes.get("train", sizes.get("train_after_ros")), "n_val": sizes.get("val"),
                    "n_test": sizes.get("test", sizes.get("heldout")), "n_seeds_or_splits": n_seeds,
                    "accuracy": h["accuracy"], "accuracy_ci_lo": h["accuracy_ci95"][0], "accuracy_ci_hi": h["accuracy_ci95"][1],
                    "macro_f1": h["macro_f1"], "macro_f1_ci_lo": h["macro_f1_ci95"][0], "macro_f1_ci_hi": h["macro_f1_ci95"][1],
                    "weighted_f1": h.get("weighted_f1"),
                    "accuracy_sd_seeds": test.get("accuracy_sd_seeds", h.get("accuracy_sd_splits")),
                    "macro_f1_sd_seeds": test.get("macro_f1_sd_seeds", h.get("macro_f1_sd_splits")),
                    "test_classes": len(rec.get("test_labels") or []) or None,
                    "per_class_f1": json.dumps({k: round(v, 4) for k, v in (h.get("per_class_f1") or {}).items()})})
        metric, pub_acc, pub_f1 = published_value(rec)
        if cond.startswith("P0") or nb in ("NB01", "NB03", "NB04", "NB05", "NB06", "NB07", "NB08", "NB09", "NB10", "NB11", "NB12"):
            row.update({"published_metric": metric, "published_accuracy": pub_acc, "published_macro_f1": pub_f1})
        if cond.startswith("P0") and pub_acc is not None:
            row["p0_abs_diff_accuracy"] = abs(h["accuracy"] - pub_acc)
            row["p0_matches_published_0.01"] = bool(abs(h["accuracy"] - pub_acc) <= 0.01)
            if pub_f1 is not None:
                row["p0_abs_diff_macro_f1"] = abs(h["macro_f1"] - pub_f1)
        if DATASET.get(nb, "").startswith("SAMH") and nb != "SOURCE_PROBE" and cond in ("P0", "P0a", "P1", "P2"):
            br = boot_files(files, restrict=p3_classes)
            row["macro_f1_on_P3_classes"] = br["macro_f1"]
            row["accuracy_on_P3_classes"] = br["accuracy"]
        rows.append(row)
    # inflation
    infl = []
    for (nb, cond), b in boots.items():
        if cond not in ("P1", "P2", "P3", "P3LOSO"):
            continue
        p0key = (nb, "P0a") if (nb, "P0a") in boots else (nb, "P0")
        if p0key not in boots:
            continue
        d = C.diff_unpaired(boots[p0key], b)
        item = {"notebook": nb, "p0": p0key[1], "condition": cond, **d}
        infl.append(item)
        for r in rows:
            if r["notebook"] == nb and r["condition"] == cond:
                r["inflation_accuracy_P0_minus"] = d["accuracy_diff"]
                r["inflation_accuracy_ci_lo"], r["inflation_accuracy_ci_hi"] = d["accuracy_diff_ci95_unpaired"]
                r["inflation_macro_f1_P0_minus"] = d["macro_f1_diff"]
                r["inflation_macro_f1_ci_lo"], r["inflation_macro_f1_ci_hi"] = d["macro_f1_diff_ci95_unpaired"]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RES, "summary.csv"), index=False, float_format="%.4f")
    prep = json.load(open(os.path.join(C.RES, "data_prep.json"), encoding="utf-8"))
    out = {"rows": rows, "inflation": infl,
           "notes": {"intervals": "95 % percentile bootstrap, 1,000 resamples of test rows, seed 20261130; multi-seed runs resample the "
                                  "seed-averaged metric on the same rows; NB07 P0 uses one split seed (42)",
                     "inflation_interval": "unpaired bootstrap of P0 minus Px (different test sets)",
                     "selection": "P0 = model the notebook reports; P1-P3 = model chosen on validation (accuracy, the notebooks' criterion; macro-F1 for NEW_LR and ROBERTA_SAMH)"},
           "data_prep": {"SAMH_dedup": prep["SAMH"]["dedup"], "SAMH_P3_design": prep["SAMH"]["P3_design"],
                         "SAMH_source_coverage_dedup": prep["SAMH"]["source_coverage_dedup_rows"],
                         "tweets_keyword_depress": prep["tweets_gargmanas"].get("keyword_depress")}}
    json.dump(C.to_jsonable(out), open(os.path.join(C.RES, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["notebook", "condition", "model", "n_test", "accuracy", "macro_f1", "published_accuracy", "p0_matches_published_0.01",
            "inflation_accuracy_P0_minus", "inflation_macro_f1_P0_minus"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
