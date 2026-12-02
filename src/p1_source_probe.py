# -*- coding: utf-8 -*-
"""Source probe on SAMH: how much of the label is carried by the source dataset.

    python -I src/p1_source_probe.py

On the deduplicated rows with the canonical P2 roles (group-aware 70/10/20):
  1. text -> source: TF-IDF word 1-2-grams + LogisticRegression(class_weight='balanced'), C chosen on validation
     macro-F1; 9 source groups (8 downloaded sources + 'unmatched' = Dreaddit block);
  2. source -> label: the majority label of each source in the training part, applied to test rows (true source);
  3. text -> predicted source -> majority label of that source (a pure shortcut classifier);
  4. association between source and label on all deduplicated rows: normalised mutual information, Cramer's V,
     conditional entropy H(label | source) vs H(label).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C
from p1_new_lr import vec, fit_grid

NB = "SOURCE_PROBE"


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    from sklearn.metrics import normalized_mutual_info_score
    from scipy.stats import chi2_contingency
    t = C.Timer()
    df = C.load_samh()
    meta = C.samh_meta().loc[df.index]
    role = C.roles_for(meta, "P2")
    src = meta["source"].to_numpy()
    y = np.array([C.SAMH_CLASSES.index(s) for s in df["status"]])
    groups = sorted(set(src))
    s_code = np.array([groups.index(s) for s in src])
    text = df["statement"].astype(str).to_numpy()
    tr, va, te = role == 0, role == 1, role == 2
    v = vec()
    Xtr = v.fit_transform(text[tr])
    Xva, Xte = v.transform(text[va]), v.transform(text[te])
    m, best_c, f1 = fit_grid(Xtr, s_code[tr], Xva, s_code[va])
    sp = m.predict(Xte)
    probe, _ = C.evaluate_block(s_code[te], [sp], list(range(len(groups))), groups)
    C.save_pred(NB, "P2", "text_to_source", y_true=s_code[te], y_pred=sp[None], ids=df.index.to_numpy()[te],
                labels=np.arange(len(groups)), names=np.array(groups))
    # majority label of each source on the training part
    maj = pd.Series(y[tr]).groupby(src[tr]).agg(lambda s: s.value_counts().idxmax())
    y_from_src = maj.reindex(src[te]).to_numpy().astype(int)
    lab_from_src, _ = C.evaluate_block(y[te], [y_from_src], list(range(7)), C.SAMH_CLASSES)
    y_from_pred_src = maj.reindex(np.array(groups)[sp]).to_numpy().astype(int)
    lab_from_pred_src, _ = C.evaluate_block(y[te], [y_from_pred_src], list(range(7)), C.SAMH_CLASSES)
    # association on all deduplicated rows
    keep = role >= 0
    ct = pd.crosstab(src[keep], y[keep])
    chi2 = chi2_contingency(ct.values)[0]
    n = ct.values.sum()
    cv = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
    p_y = ct.values.sum(0) / n
    h_y = entropy(p_y)
    h_y_s = float(sum(ct.values[i].sum() / n * entropy(ct.values[i] / ct.values[i].sum()) for i in range(ct.shape[0])))
    rec = {"condition_text": "P2 deduplicated rows, canonical group-aware split", "groups": groups,
           "text_to_source": {**{k: probe[k] for k in ["accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "weighted_f1", "per_class_f1"]},
                              "C_selected": best_c, "val_macro_f1_by_C": {str(k): x for k, x in f1.items()},
                              "confusion": probe["per_seed"][0]["confusion"]},
           "source_majority_label_map": {s: C.SAMH_CLASSES[int(l)] for s, l in maj.items()},
           "label_from_true_source": {k: lab_from_src[k] for k in ["accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "weighted_f1", "per_class_f1"]},
           "label_from_predicted_source": {k: lab_from_pred_src[k] for k in ["accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "weighted_f1", "per_class_f1"]},
           "association_dedup_rows": {"n": int(n), "normalized_mutual_info": float(normalized_mutual_info_score(src[keep], y[keep])),
                                      "cramers_v": cv, "H_label_bits": h_y, "H_label_given_source_bits": h_y_s,
                                      "share_of_label_entropy_explained": 1 - h_y_s / h_y},
           "sizes": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
           "headline": {"model": "text_to_source", **{k: probe[k] for k in ["accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "weighted_f1", "per_class_f1"]}},
           "runtime_seconds": t()}
    C.save_run(NB, "P2", rec)
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB}: text->source acc {probe['accuracy']:.4f} macro-F1 {probe['macro_f1']:.4f}; "
             f"label from true source acc {lab_from_src['accuracy']:.4f} macro-F1 {lab_from_src['macro_f1']:.4f}; "
             f"via predicted source acc {lab_from_pred_src['accuracy']:.4f}; NMI {rec['association_dedup_rows']['normalized_mutual_info']:.3f}, {t()} s")


if __name__ == "__main__":
    main()
