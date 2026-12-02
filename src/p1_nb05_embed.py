# -*- coding: utf-8 -*-
"""NB05 step 1: frozen BERT-base-uncased pooled embeddings for the 20,000-row SAMH sample (rs=2024).

    <venv>/python -I src/p1_nb05_embed.py [--device cpu]

Stand-in for TF-Hub bert_en_uncased_preprocess/3 (seq_length 128) + bert_en_uncased_L-12_H-768_A-12/4
pooled_output: HF bert-base-uncased, truncation to 128 tokens, pooler_output (tanh dense over [CLS]).
Padding is dynamic (sorted batches); with the attention mask this gives the same vectors as padding to 128.
Reads data/p1/nb05_sample.csv (rids written by p1_nb05.py) and writes data/p1/nb05_emb.npz.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, BertModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "p1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rids = pd.read_csv(os.path.join(CACHE, "nb05_sample.csv"))["rid"].to_numpy()
    df = pd.read_csv(os.path.join(ROOT, "data_raw", "kaggle", "extracted", "samh", "Combined Data.csv"), index_col=0)
    texts = df.loc[rids, "statement"].astype(str).tolist()
    uniq = sorted(set(texts))
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "models", "bert-base-uncased"))
    model = BertModel.from_pretrained(os.path.join(ROOT, "models", "bert-base-uncased")).to(a.device).eval()
    lens = np.array([len(tok(t, truncation=True, max_length=128)["input_ids"]) for t in uniq])
    order = np.argsort(lens)
    emb = np.zeros((len(uniq), 768), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(order), a.bs):
            b = order[i:i + a.bs]
            enc = tok([uniq[j] for j in b], truncation=True, max_length=128, padding=True, return_tensors="pt").to(a.device)
            out = model(**enc)
            emb[b] = out.pooler_output.float().cpu().numpy()
            if (i // a.bs) % 50 == 0:
                print(f"{i}/{len(order)} {time.time() - t0:.0f} s", flush=True)
    pos = {t: k for k, t in enumerate(uniq)}
    full = emb[[pos[t] for t in texts]]
    np.savez_compressed(os.path.join(CACHE, "nb05_emb.npz"), rid=rids, emb=full,
                        info=np.array([f"bert-base-uncased pooler_output max_len 128 device {a.device} torch {torch.__version__} "
                                       f"unique texts {len(uniq)} seconds {time.time() - t0:.0f}"]))
    print("done", len(uniq), "unique texts", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
