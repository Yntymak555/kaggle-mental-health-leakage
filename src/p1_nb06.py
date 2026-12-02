# -*- coding: utf-8 -*-
"""NB06 mehakiftikhar/sentiment-analysis-lstm-accuracy-96 (gargmanas tweets, binary).

    python -I src/p1_nb06.py prep                    # system python: cleaning (bs4, emoji, NLTK) -> data/p1/nb06_prep.csv
    <venv>/python -I src/p1_nb06.py [P0 P1 P2]        # PyTorch re-implementation of the Keras model (CPU is enough)

Published: lower -> BeautifulSoup text -> URLs -> punctuation -> (chat words: no-op) -> NLTK stop words -> emoji.demojize ->
split 80/20 rs=42 -> Keras Tokenizer(oov 'nothing') fitted on train AND test -> pad to 75 (post) ->
LSTM(128, seq) -> Dropout .5 -> LSTM(128) -> Dropout .5 -> Dense 64 relu -> Dense 1 sigmoid, NO embedding layer
(the integer id is the input feature), Adam, BCE, 5 epochs, batch 32, validation_data = TEST split.
Reported: epoch-5 val_accuracy 0.9806 (title: 96 %). No seed was set: P0 runs seeds 42, 43, 44.
"""
import os
import re
import string
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

import p1_common as C

NB = "NB06"
NAMES = ["0", "1"]
PUBLISHED = {"metric": "accuracy (epoch-5 val_accuracy on the test split)", "headline_model": "LSTM_no_embedding", "test_n": 2063,
             "models": {"LSTM_no_embedding": {"accuracy": 0.9806}}, "title_claim": 0.96,
             "epoch_val_accuracy": [0.8017, 0.8522, 0.9302, 0.9607, 0.9806]}
DEVIATIONS = ["Keras 3 model re-implemented in PyTorch 2.6 (Keras initialisers: glorot_uniform kernels, orthogonal recurrent kernels, "
              "forget-gate bias 1; Adam eps 1e-7); trained on CPU", "Keras Tokenizer / pad_sequences re-implemented in Python with the same rules",
              "no seed in the notebook: seeds 42, 43, 44"]
FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'


def prep():
    import emoji
    import warnings
    from bs4 import BeautifulSoup
    warnings.filterwarnings("ignore")
    df = C.load_tweets_gargmanas().rename(columns={"message to examine": "Text", "label (depression result)": "Label"})
    s = df["Text"].astype(object).str.lower()
    s = s.apply(lambda t: BeautifulSoup(t, "html.parser").get_text())
    s = s.apply(lambda t: re.sub(r'http\S+|www\S+', '', t))
    s = s.apply(lambda t: t.translate(str.maketrans('', '', string.punctuation)))
    sw = set(C.STOP179)
    s = s.apply(lambda t: " ".join(w for w in t.split() if w not in sw))
    s = s.apply(lambda t: emoji.demojize(t))
    pd.DataFrame({"pos": np.arange(len(df)), "Text": s, "Label": df["Label"]}).to_csv(os.path.join(C.CACHE, "nb06_prep.csv"), index=False)
    print("prep written", len(df))


def load_prep():
    d = pd.read_csv(os.path.join(C.CACHE, "nb06_prep.csv"), keep_default_na=False)
    d["Text"] = d["Text"].astype(str)
    return d


# ---------------------------------------------------------------- Keras text utilities (same rules)
def text_to_word_sequence(text):
    text = text.lower().translate(str.maketrans({c: " " for c in FILTERS}))
    return [w for w in text.split(" ") if w]


class KerasTokenizer:
    def __init__(self, oov_token="nothing"):
        self.oov = oov_token
        self.word_counts = {}
        self.document_count = 0
        self.word_index = {}

    def fit_on_texts(self, texts):
        for t in texts:
            self.document_count += 1
            for w in text_to_word_sequence(t):
                self.word_counts[w] = self.word_counts.get(w, 0) + 1
        wc = list(self.word_counts.items())
        wc.sort(key=lambda x: x[1], reverse=True)        # stable: ties keep first-seen order
        voc = [self.oov] + [w for w, _ in wc]
        self.word_index = dict(zip(voc, range(1, len(voc) + 1)))

    def texts_to_sequences(self, texts):
        oov_i = self.word_index.get(self.oov)
        out = []
        for t in texts:
            v = []
            for w in text_to_word_sequence(t):
                i = self.word_index.get(w)
                if i is not None:
                    v.append(i)
                elif oov_i is not None:
                    v.append(oov_i)
            out.append(v)
        return out


def pad_post(seqs, maxlen):
    X = np.zeros((len(seqs), maxlen), np.int32)
    for k, s in enumerate(seqs):
        s = s[-maxlen:]                                    # truncating='pre' (Keras default)
        X[k, :len(s)] = s                                  # padding='post'
    return X


# ---------------------------------------------------------------- model
def build(seed):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.LSTM(1, 128, batch_first=True)
            self.l2 = nn.LSTM(128, 128, batch_first=True)
            self.d1 = nn.Linear(128, 64)
            self.d2 = nn.Linear(64, 1)
            self.drop = nn.Dropout(0.5)
            for lstm in (self.l1, self.l2):
                nn.init.xavier_uniform_(lstm.weight_ih_l0)                     # glorot_uniform over (in, 4*units)
                w = torch.empty(128, 4 * 128)
                nn.init.orthogonal_(w)
                lstm.weight_hh_l0.data.copy_(w.t())
                lstm.bias_ih_l0.data.zero_()
                lstm.bias_hh_l0.data.zero_()
                lstm.bias_ih_l0.data[128:256] = 1.0                           # unit_forget_bias
            for d in (self.d1, self.d2):
                nn.init.xavier_uniform_(d.weight)
                nn.init.zeros_(d.bias)

        def forward(self, x):
            h, _ = self.l1(x)
            h = self.drop(h)
            h, _ = self.l2(h)
            h = self.drop(h[:, -1, :])
            return self.d2(torch.relu(self.d1(h))).squeeze(-1)

    return Net()


def train_eval(Xtr, ytr, evals, seed, epochs=5, bs=32, monitor=None):
    """Keras-like training. `evals` = list of (X, y) scored after the last epoch; `monitor` = (X, y) scored each epoch."""
    import torch
    torch.set_num_threads(int(os.environ.get("P1_THREADS", "8")))
    rng = np.random.default_rng(seed)
    model = build(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-7)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32).unsqueeze(-1)
    yt = torch.tensor(ytr, dtype=torch.float32)
    hist = []

    def predict(X):
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32).unsqueeze(-1))).numpy()
        model.train()
        return p

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(len(Xt))
        tot, n = 0.0, 0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            n += len(b)
        h = {"epoch": ep + 1, "loss": tot / n, "seconds": round(time.time() - t0, 1)}
        if monitor is not None:
            p = predict(monitor[0])
            h["monitor_accuracy"] = float(((p > 0.5).astype(int) == monitor[1]).mean())
        hist.append(h)
        print(NB, "seed", seed, h, flush=True)
    outs = [predict(X) for X, _ in evals]
    return outs, hist


# ---------------------------------------------------------------- conditions
def run_p0():
    from sklearn.model_selection import train_test_split
    t = C.Timer()
    d = load_prep()
    X, y = d["Text"], d["Label"].to_numpy()
    X_train, X_test, y_train, y_test, i_tr, i_te = train_test_split(X, y, np.arange(len(d)), test_size=0.2, random_state=42)
    tok = KerasTokenizer("nothing")
    tok.fit_on_texts(X_train)
    tok.fit_on_texts(X_test)                                      # fitted on train AND test (as published)
    s_tr, s_te = tok.texts_to_sequences(X_train), tok.texts_to_sequences(X_test)
    maxlen = max(len(s) for s in s_tr)
    Ptr, Pte = pad_post(s_tr, maxlen), pad_post(s_te, maxlen)
    preds, probas, hists = [], [], []
    for seed in C.SEEDS_NEURAL:
        (p,), hist = train_eval(Ptr, y_train, [(Pte, y_test)], seed, monitor=(Pte, y_test))
        preds.append((p > 0.5).astype(int))
        probas.append(np.stack([1 - p, p], 1))
        hists.append(hist)
    rec = C.p0_record(NB, y_test, {"LSTM_no_embedding": preds}, [0, 1], NAMES, "LSTM_no_embedding", PUBLISHED,
                      {"split": "train_test_split(test_size=0.2, random_state=42)", "tokenizer_fitted_on": "train and test (as published)",
                       "document_count": tok.document_count, "maxlen": maxlen, "max_train_id_plus_1": int(Ptr.max() + 1), "vocab": len(tok.word_index)},
                      DEVIATIONS, t(), {"train": int(len(y_train)), "test": int(len(y_test))}, id_values=i_te,
                      proba_by_model={"LSTM_no_embedding": probas}, seeds=C.SEEDS_NEURAL,
                      extra={"epoch_history": hists, "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())}})
    C.save_run(NB, "P0", rec)
    h = rec["headline"]
    C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} {NB} P0: acc {h['accuracy']:.4f} mean of seeds {C.SEEDS_NEURAL} (published 0.9806), macro-F1 {h['macro_f1']:.4f}, "
             f"maxlen {maxlen} (published 75), max id+1 {int(Ptr.max() + 1)} (published 18978), {t()} s")


def fit_fn(tr, va, te, seed):
    tok = KerasTokenizer("nothing")
    tok.fit_on_texts(tr["Text"])                                 # training part only
    s_tr, s_va, s_te = (tok.texts_to_sequences(x["Text"]) for x in (tr, va, te))
    maxlen = max(len(s) for s in s_tr)
    P = [pad_post(s, maxlen) for s in (s_tr, s_va, s_te)]
    (pv, pt), hist = train_eval(P[0], tr["y"].to_numpy(), [(P[1], va["y"].to_numpy()), (P[2], te["y"].to_numpy())], seed,
                                monitor=(P[1], va["y"].to_numpy()))
    return {"models": {"LSTM_no_embedding": {"val_pred": (pv > 0.5).astype(int), "test_pred": (pt > 0.5).astype(int),
                                             "test_proba": np.stack([1 - pt, pt], 1),
                                             "info": {"maxlen": maxlen, "vocab": len(tok.word_index), "history": hist}}}}


def run_cond(cond):
    d = load_prep()
    d["y"] = d["Label"].astype(int)
    meta = C.single_meta("tweets_gargmanas")
    assert (meta["y"].to_numpy() == d["y"].to_numpy()).all()
    role = C.roles_for(meta, cond)
    C.run_condition(NB, cond, d, role, "y", [0, 1], NAMES, fit_fn, C.SEEDS_NEURAL,
                    {"pipeline": "same cleaning and architecture; tokenizer fitted on train only; validation monitored each epoch; fixed 5 epochs; test scored once"},
                    DEVIATIONS, PUBLISHED, id_col="pos")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["P0", "P1", "P2"]:
        if c == "prep":
            prep()
        elif c == "P0":
            run_p0()
        else:
            run_cond(c)
