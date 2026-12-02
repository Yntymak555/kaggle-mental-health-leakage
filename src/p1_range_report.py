# -*- coding: utf-8 -*-
"""Paper 1: the ranges quoted in section 3.5 over the seven full-data SAMH models, read from results/p1/review_checks.json
(p3_alternatives). Run after src/p1_review_checks.py and compare with the text.

    python -I src/p1_range_report.py [review_checks.json]
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "p1", "review_checks.json")
J = json.load(open(f, encoding="utf-8"))
A = J["p3_alternatives"]
M = [k for k in A if not k.startswith("_")]


def rng(vals, d=3, pct=False):
    lo, hi = min(vals), max(vals)
    return ("%.0f–%.0f%%" % (100 * lo, 100 * hi)) if pct else ("%.*f–%.*f" % (d, lo, d, hi))


print("models:", M, "seeds:", {m: (A[m].get("n_seeds_P2"), A[m].get("n_seeds_P3")) for m in M})
print("majority baseline:", A.get("_majority_baseline"))
print("P2 acc future-test sources vs other:", {m: (round(A[m]["P2_acc_future_test_sources"], 3), round(A[m]["P2_acc_other_sources"], 3)) for m in M})
print("every model more accurate on future-test sources under P2:", all(A[m]["P2_acc_future_test_sources"] > A[m]["P2_acc_other_sources"] for m in M))
print("reweighted P3 to P2 mix:", rng([A[m]["P3_acc_reweighted_to_P2_mix"] for m in M], 2), {m: round(A[m]["P3_acc_reweighted_to_P2_mix"], 3) for m in M})
print("P3 acc:", {m: round(A[m]["P3_acc"], 3) for m in M})
print("balanced acc P2:", rng([A[m]["P2_balanced_acc_6"] for m in M], 2), " P3:", rng([A[m]["P3_balanced_acc_6"] for m in M], 2))
print("Dreaddit normal labelled normal:", rng([A[m]["P3_dreaddit_normal_predicted_as"]["Normal"] for m in M], pct=True))
print("Dreaddit block acc (unmatched):", rng([A[m]["P3_acc_by_source"]["unmatched"]["acc"] for m in M], 2))
oth = [v["acc"] for m in M for s, v in A[m]["P3_acc_by_source"].items() if s != "unmatched"]
print("other held-out sources acc:", rng(oth, 2))
print("suicidal recall P3:", rng([A[m]["P3_recall"]["Suicidal"] for m in M], pct=True), {m: round(A[m]["P3_recall"]["Suicidal"], 3) for m in M})
pb = J["paired_bootstrap"]
for k, v in pb.items():
    print("paired", k, v)
print("per-seed:", {k: v for k, v in J["per_seed_accuracy"].items() if "ROBERTA" in k})
