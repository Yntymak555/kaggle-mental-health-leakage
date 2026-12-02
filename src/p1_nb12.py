# -*- coding: utf-8 -*-
"""NB12 shivams811/mental-health-state-classification-with-bert: data preparation (system python, imblearn).

    python -I src/p1_nb12.py prep        # writes data/p1/nb12_{P0,P1,P2,P3}.csv  (rid, text, label, role)
    <venv>/python -I src/p1_gpu.py nb12  # fine-tuning on the GPU

Published: dropna -> sample 6,000 rs=42 -> lower + keep letters/spaces (the notebook's stop-word step has no effect; kept as published) ->
LabelEncoder -> split 80/20 rs=42 -> RandomOverSampler(rs=42) on train (10,605 rows) -> BertForSequenceClassification
(bert-base-uncased, max_len 200), lr 2e-5, batch 16 x accumulation 2, 5 epochs, warmup 500, weight decay .01,
eval on the TEST split each epoch, best checkpoint by test eval_loss (epoch 4). Reported acc 0.79, macro-F1 0.75.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C


def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", '', text)
    words = text.split()
    return " ".join(words)          # the stop-word filtered list (wordss) is built but not returned in the notebook


def sample():
    df = C.load_samh()
    return df.sample(n=6000, random_state=42)


def ros(X, y):
    from imblearn.over_sampling import RandomOverSampler
    r = RandomOverSampler(sampling_strategy="auto", random_state=42)
    Xr, yr = r.fit_resample(X, y)
    return Xr, yr


def prep():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    s = sample()
    d = pd.DataFrame({"rid": s.index.to_numpy(), "statement": s["statement"].astype(str).apply(clean).to_numpy()})
    le = LabelEncoder()
    d["label"] = le.fit_transform(s["status"].to_numpy())
    assert list(le.classes_) == C.SAMH_CLASSES
    # P0
    X_train, X_test, y_train, y_test = train_test_split(d[["statement", "rid"]], d["label"], test_size=0.2, random_state=42)
    Xr, yr = ros(X_train, y_train)
    p0 = pd.concat([pd.DataFrame({"rid": Xr["rid"].to_numpy(), "text": Xr["statement"].to_numpy(), "label": np.asarray(yr), "role": 0}),
                    pd.DataFrame({"rid": X_test["rid"].to_numpy(), "text": X_test["statement"].to_numpy(), "label": y_test.to_numpy(), "role": 2})])
    p0.to_csv(os.path.join(C.CACHE, "nb12_P0.csv"), index=False)
    sizes = {"P0": {"train_after_ros": int(len(Xr)), "test": int(len(X_test)), "train_before_ros": int(len(X_train))}}
    meta = C.samh_meta().loc[s.index]
    for cond in ["P1", "P2", "P3"]:
        role = C.roles_for(meta, cond)
        tr = d[role == 0]
        Xr, yr = ros(tr[["statement", "rid"]], tr["label"])
        parts = [pd.DataFrame({"rid": Xr["rid"].to_numpy(), "text": Xr["statement"].to_numpy(), "label": np.asarray(yr), "role": 0})]
        for rv in (1, 2):
            x = d[role == rv]
            parts.append(pd.DataFrame({"rid": x["rid"].to_numpy(), "text": x["statement"].to_numpy(), "label": x["label"].to_numpy(), "role": rv}))
        pd.concat(parts).to_csv(os.path.join(C.CACHE, f"nb12_{cond}.csv"), index=False)
        sizes[cond] = {"train_before_ros": int(len(tr)), "train_after_ros": int(len(Xr)), "val": int((role == 1).sum()), "test": int((role == 2).sum())}
    print(sizes)
    import json
    with open(os.path.join(C.CACHE, "nb12_sizes.json"), "w") as f:
        json.dump(sizes, f)


if __name__ == "__main__":
    prep()
