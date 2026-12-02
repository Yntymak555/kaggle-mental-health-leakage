# -*- coding: utf-8 -*-
"""Paper 1: numbers quoted in the text that are not columns of results/p1/summary.csv.

For every run JSON: the test scores of every candidate model (mean over seeds), so that the published model family
can be followed through P1-P3 even when validation selected another model. Also the copy/twin counts of P0 and the
source probe. Writes results/p1/facts.json.

    python -I src/p1_facts.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results", "p1")
out = {"candidates": {}, "selected": {}, "headline": {}}
for f in sorted(glob.glob(os.path.join(D, "NB*_P*.json")) + glob.glob(os.path.join(D, "NEW_LR_P*.json"))):
    tag = os.path.basename(f)[:-5]
    j = json.load(open(f, encoding="utf-8"))
    if "selected_model" in j:
        out["selected"][tag] = j["selected_model"]
    if "headline" in j:
        out["headline"][tag] = j["headline"] if not isinstance(j["headline"], dict) else {k: v for k, v in j["headline"].items() if not isinstance(v, (dict, list))}
    m = j.get("models")
    if isinstance(m, dict):
        r = {}
        for name, v in m.items():
            t = v.get("test") if isinstance(v, dict) else None
            if isinstance(t, dict) and "per_seed" in t:
                ps = t["per_seed"]
                r[name] = {"accuracy": round(float(np.mean([p["accuracy"] for p in ps])), 4),
                           "macro_f1": round(float(np.mean([p["macro_f1"] for p in ps])), 4), "n_seeds": len(ps)}
                if "val" in v and isinstance(v["val"], dict) and "per_seed" in v["val"]:
                    r[name]["val_accuracy"] = round(float(np.mean([p["accuracy"] for p in v["val"]["per_seed"]])), 4)
            elif isinstance(t, dict) and "accuracy" in t:
                r[name] = {"accuracy": round(float(t["accuracy"]), 4), "macro_f1": round(float(t.get("macro_f1", float("nan"))), 4)}
        if r:
            out["candidates"][tag] = r
for k in ("SOURCE_PROBE_P2", "NB08_split_sensitivity", "NEW_LR_P3LOSO"):
    p = os.path.join(D, k + ".json")
    if os.path.exists(p):
        j = json.load(open(p, encoding="utf-8"))
        out[k] = {a: b for a, b in j.items() if not isinstance(b, (list,)) and a not in ("library_versions",)}
json.dump(out, open(os.path.join(D, "facts.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for tag, r in out["candidates"].items():
    print(tag, "selected:", out["selected"].get(tag), {n: (v["accuracy"], v["macro_f1"], v.get("val_accuracy")) for n, v in r.items()})
