# -*- coding: utf-8 -*-
"""Paper 1, Figure 1: accuracy of each SAMH model as published and under P0-P3 (results/p1/summary.json).
Left: the three notebooks that copied rows before the split; right: notebooks that split first, the reference
LR and RoBERTa. 600 dpi PNG, Times New Roman, print-safe (distinct markers and a legend).

    python -I src/p1_figure.py
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper1", "figures")
os.makedirs(OUT, exist_ok=True)
S = [r for r in json.load(open(os.path.join(ROOT, "results", "p1", "summary.json"), encoding="utf-8"))["rows"] if r.get("status") == "ok"]
COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # colour-blind-safe hues; the markers differ too, for grey print
MARK = ["o", "s", "^", "D", "v"]
INK, MUTED, GRID = "#1f1f1e", "#5f5e5a", "#e4e3de"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.edgecolor": MUTED,
                     "xtick.color": INK, "ytick.color": INK})
X = ["Published", "P0", "P1", "P2", "P3"]


def series(nb):
    rows = {r["condition"]: r for r in S if r["notebook"] == nb}
    pub = next((r.get("published_accuracy") for r in rows.values() if r.get("published_accuracy") is not None), None)
    p0 = rows.get("P0") or rows.get("P0a")
    vals = [pub, p0 and p0["accuracy"]] + [rows[c]["accuracy"] if c in rows else None for c in ("P1", "P2", "P3")]
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else v for v in vals]


PANELS = [("Rows copied before the split", [("NB04", "NB04"), ("NB05", "NB05"), ("NB11", "NB11")]),
          ("Split first; our models", [("NB01", "NB01"), ("NB09", "NB09"), ("NB10", "NB10"),
                                                     ("NEW_LR", "Reference LR"), ("ROBERTA_SAMH", "RoBERTa")])]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for ax, (title, items) in zip(axes, PANELS):
    for k, (nb, name) in enumerate(items):
        v = series(nb)
        xs = [i for i, y in enumerate(v) if y is not None]
        ys = [v[i] for i in xs]
        ax.plot(xs, ys, color=COLS[k], marker=MARK[k], markersize=5, linewidth=1.6,
                markeredgecolor="white", markeredgewidth=0.8, label=name)
    ax.set_xticks(range(len(X)))
    ax.set_xticklabels(X)
    ax.set_xlim(-0.3, len(X) - 0.7)
    ax.legend(loc="lower left", frameon=False, fontsize=8, handlelength=2.2)
    ax.set_ylim(0.4, 1.0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Accuracy on the test part")
fig.tight_layout(w_pad=2.5)
p = os.path.join(OUT, "figure1_conditions.png")
fig.savefig(p, dpi=600, bbox_inches="tight")
print("saved", p)
