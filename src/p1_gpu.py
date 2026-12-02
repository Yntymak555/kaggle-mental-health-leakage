# -*- coding: utf-8 -*-
"""Paper 1: transformer fine-tuning runs (plain PyTorch loop, no Trainer). Run with the GPU venv:

    <venv>/python -I src/p1_gpu.py nb12 [P0 P1 P2 P3]
    <venv>/python -I src/p1_gpu.py nb07 [P0 P1 P2]
    <venv>/python -I src/p1_gpu.py roberta_samh [P2 P3]
    add --smoke for a tiny CPU check of the code path (nothing is saved)

Common to all runs: AdamW (torch) with weight decay on all weights except biases and LayerNorm, linear schedule,
gradient clipping 1.0 (Trainer default), dynamic padding to the longest sequence in each batch (equivalent to fixed
padding under the attention mask), mixed precision fp16 autocast on the GPU (deviation: the notebooks trained in fp32).
"""
import argparse
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import p1_common as C

ROOT = C.ROOT
BERT = os.path.join(ROOT, "models", "bert-base-uncased")
ROBERTA = os.path.join(ROOT, "models", "roberta-base")
SMOKE = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_SEEDS = [int(x) for x in os.environ.get("P1_GPU_SEEDS", "42,43,44").split(",")]
AMP_DEV = ["fine-tuning in fp16 autocast with GradScaler (the notebooks used fp32 on a Kaggle GPU)",
           "plain PyTorch loop instead of HF Trainer (same optimiser, schedule, clipping, evaluation per epoch)",
           "dynamic padding per batch instead of padding to the maximum length (identical outputs under the attention mask)"]
if GPU_SEEDS != [42, 43, 44]:
    AMP_DEV.append(f"seeds reduced to {GPU_SEEDS} by the GPU time budget (protocol: 42, 43, 44 for P1-P3)")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_batches(enc, idx, bs, pad_id):
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        L = max(len(enc[j]) for j in b)
        ids = torch.full((len(b), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for k, j in enumerate(b):
            ids[k, :len(enc[j])] = torch.tensor(enc[j])
            mask[k, :len(enc[j])] = 1
        yield b, ids, mask


@torch.no_grad()
def logits_of(model, enc, pad_id, bs=64):
    model.eval()
    order = np.argsort([len(e) for e in enc])
    out = np.zeros((len(enc), model.config.num_labels), np.float32)
    for b, ids, mask in make_batches(enc, order, bs, pad_id):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            lg = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
        out[b] = lg.float().cpu().numpy()
    model.train()
    return out


def ce_loss(logits, y):
    lg = torch.tensor(logits)
    return float(torch.nn.functional.cross_entropy(lg, torch.tensor(y, dtype=torch.long)))


def finetune(model_dir, num_labels, tr_texts, tr_y, evals, test_texts, cfg, seed, select):
    """evals: {name: (texts, y)} scored every epoch; select: 'last' | 'loss:<name>' | 'macro_f1:<name>'.
    Returns logits on the test texts (and on every eval set) from the selected epoch, plus the history."""
    from sklearn.metrics import f1_score
    seed_all(seed)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=num_labels).to(DEVICE)
    pad_id = tok.pad_token_id
    enc = lambda texts: tok(list(texts), truncation=True, max_length=cfg["max_len"])["input_ids"]
    E_tr = enc(tr_texts)
    E_ev = {k: (enc(t), np.asarray(y)) for k, (t, y) in evals.items()}
    E_te = enc(test_texts) if test_texts is not None else None
    decay = [p for n, p in model.named_parameters() if not (n.endswith("bias") or "LayerNorm" in n or "layer_norm" in n)]
    no_decay = [p for n, p in model.named_parameters() if (n.endswith("bias") or "LayerNorm" in n or "layer_norm" in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8)
    n_batches = math.ceil(len(E_tr) / cfg["bs"])
    steps_per_epoch = math.ceil(n_batches / cfg.get("accum", 1))
    total = steps_per_epoch * cfg["epochs"]
    warm = cfg.get("warmup_steps", int(cfg.get("warmup_ratio", 0.0) * total))
    sch = get_linear_schedule_with_warmup(opt, warm, total)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    y_tr = torch.tensor(np.asarray(tr_y), dtype=torch.long)
    rng = np.random.default_rng(seed)
    hist, best, best_state, best_ev = [], None, None, None
    t0 = time.time()
    model.train()
    for ep in range(cfg["epochs"]):
        perm = rng.permutation(len(E_tr))
        tot, nb = 0.0, 0
        for bi, (b, ids, mask) in enumerate(make_batches(E_tr, perm, cfg["bs"], pad_id)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                out = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE))
                loss = torch.nn.functional.cross_entropy(out.logits.float(), y_tr[b].to(DEVICE)) / cfg.get("accum", 1)
            scaler.scale(loss).backward()
            tot += float(loss) * cfg.get("accum", 1)
            nb += 1
            if (bi + 1) % cfg.get("accum", 1) == 0 or bi + 1 == n_batches:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sch.step()
            if SMOKE and bi >= 2:
                break
        h = {"epoch": ep + 1, "train_loss": tot / max(nb, 1), "seconds": round(time.time() - t0, 1)}
        ev_logits = {}
        for k, (e, y) in E_ev.items():
            lg = logits_of(model, e, pad_id)
            ev_logits[k] = lg
            labs = sorted(set(y.tolist()))
            h[f"{k}_loss"] = ce_loss(lg, y)
            h[f"{k}_accuracy"] = float((lg.argmax(1) == y).mean())
            h[f"{k}_macro_f1"] = float(f1_score(y, lg.argmax(1), labels=labs, average="macro", zero_division=0))
        hist.append(h)
        print(cfg.get("tag", ""), "seed", seed, h, flush=True)
        if select != "last":
            crit, name = select.split(":")
            score = -h[f"{name}_loss"] if crit == "loss" else h[f"{name}_macro_f1"]
            if best is None or score > best:
                best = score
                best_ev = dict(ev_logits)
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                h["selected_so_far"] = True
    chosen = cfg["epochs"]
    if select != "last" and best_state is not None:
        model.load_state_dict(best_state)
        chosen = max(i + 1 for i, h in enumerate(hist) if h.get("selected_so_far"))
        ev_logits = best_ev
    test_logits = logits_of(model, E_te, pad_id) if E_te is not None else None
    del model
    torch.cuda.empty_cache()
    return {"test_logits": test_logits, "eval_logits": ev_logits, "history": hist, "chosen_epoch": chosen,
            "seconds": round(time.time() - t0, 1)}


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def smoke_cut(df, n=24):
    return pd.concat([g.head(n) for _, g in df.groupby("role")]) if SMOKE else df


# ---------------------------------------------------------------- NB12
NB12_PUB = {"metric": "accuracy", "headline_model": "BERT_finetuned", "test_n": 1200, "selected_checkpoint": "epoch 4 by test eval_loss",
            "models": {"BERT_finetuned": {"accuracy": 0.79, "macro_f1": 0.75, "weighted_f1": 0.79}},
            "per_class_f1": {"Anxiety": 0.81, "Bipolar": 0.74, "Depression": 0.76, "Normal": 0.94, "Personality disorder": 0.67, "Stress": 0.67, "Suicidal": 0.66},
            "epoch_eval_loss": [1.473653, 0.816679, 0.695655, 0.609927, 0.666633]}
NB12_CFG = {"lr": 2e-5, "bs": 16, "accum": 2, "epochs": 5, "wd": 0.01, "warmup_steps": 500, "max_len": 200, "tag": "NB12"}


def nb12(conds):
    for cond in conds:
        d = smoke_cut(pd.read_csv(os.path.join(C.CACHE, f"nb12_{cond}.csv"), keep_default_na=False))
        cfg = dict(NB12_CFG, epochs=1 if SMOKE else NB12_CFG["epochs"])
        tr, va, te = d[d.role == 0], d[d.role == 1], d[d.role == 2]
        if cond == "P0":
            t = C.Timer()
            r = finetune(BERT, 7, tr.text, tr.label, {"test": (te.text, te.label)}, None, cfg, 42, "loss:test")
            lg = r["eval_logits"]["test"]
            pred = lg.argmax(1)
            if SMOKE:
                print("smoke ok", r["chosen_epoch"]); continue
            rec = C.p0_record("NB12", te.label.to_numpy(), {"BERT_finetuned": [pred]}, list(range(7)), C.SAMH_CLASSES, "BERT_finetuned", NB12_PUB,
                              {**cfg, "selection": "best epoch by eval_loss on the TEST split (as published)", "chosen_epoch": r["chosen_epoch"]},
                              AMP_DEV, t(), {"train_after_ros": int(len(tr)), "test": int(len(te))}, id_values=te.rid.to_numpy(),
                              proba_by_model={"BERT_finetuned": [softmax(lg)]}, seeds=[42], extra={"history": r["history"]})
            C.save_run("NB12", "P0", rec)
            h = rec["headline"]
            C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} NB12 P0: acc {h['accuracy']:.4f} (published 0.79), macro-F1 {h['macro_f1']:.4f} (published 0.75), "
                     f"chosen epoch {r['chosen_epoch']} (published 4), {t()} s")
        else:
            def fit_fn(tr_, va_, te_, seed):
                r = finetune(BERT, 7, tr_.text, tr_.label, {"val": (va_.text, va_.label)}, te_.text, cfg, seed, "loss:val")
                return {"models": {"BERT_finetuned": {"val_pred": r["eval_logits"]["val"].argmax(1), "test_pred": r["test_logits"].argmax(1),
                                                      "test_proba": softmax(r["test_logits"]),
                                                      "info": {"chosen_epoch": r["chosen_epoch"], "history": r["history"], "seconds": r["seconds"]}}}}
            if SMOKE:
                print("smoke", fit_fn(tr, va, te, 42)["models"]["BERT_finetuned"]["info"]["chosen_epoch"]); continue
            role = d["role"].to_numpy()
            C.run_condition("NB12", cond, d.assign(y=d["label"].to_numpy()), role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, GPU_SEEDS,
                            {**cfg, "data": "the published 6,000-row sample (rs=42); each row keeps its canonical role; ROS(rs=42) on the training part only",
                             "selection": "best epoch by validation loss"}, AMP_DEV, NB12_PUB, id_col="rid")


# ---------------------------------------------------------------- NB07
NB07_PUB = {"metric": "accuracy (final epoch on the held-out 25 %)", "headline_model": "RoBERTa_finetuned", "test_n": 1933,
            "models": {"RoBERTa_finetuned": {"accuracy": 0.983445}}, "binary_f1": 0.982906,
            "per_epoch_accuracy": [0.958096, 0.981376, 0.983445]}
NB07_CFG = {"lr": 5e-5, "bs": 8, "accum": 1, "epochs": 3, "wd": 0.0, "warmup_steps": 0, "max_len": 512, "tag": "NB07"}


def nb07(conds):
    from sklearn.metrics import f1_score
    ds = C.load_depression_reddit().rename(columns={"is_depression": "label"})
    ds["pos"] = np.arange(len(ds))
    cfg = dict(NB07_CFG, epochs=1 if SMOKE else NB07_CFG["epochs"])
    for cond in conds:
        if cond == "P0":
            t = C.Timer()
            runs = []
            for s in GPU_SEEDS:                           # the notebook's split has no random_state: split seeds = GPU_SEEDS
                tr = ds.sample(frac=0.75, random_state=s)
                va = ds.drop(tr.index)
                if SMOKE:
                    tr, va = tr.head(24), va.head(24)
                r = finetune(ROBERTA, 2, tr.clean_text, tr.label, {"heldout": (va.clean_text, va.label)}, None, cfg, 42, "last")
                lg = r["eval_logits"]["heldout"]
                runs.append({"split_seed": s, "y": va.label.to_numpy(), "pred": lg.argmax(1), "proba": softmax(lg), "ids": va.pos.to_numpy(),
                             "history": r["history"], "binary_f1": float(f1_score(va.label, lg.argmax(1)))})
            if SMOKE:
                print("smoke ok nb07 P0"); continue
            per = []
            for rr in runs:
                ev, b = C.evaluate_block(rr["y"], [rr["pred"]], [0, 1], ["0", "1"])
                per.append((ev, b))
                C.save_pred("NB07", "P0", f"RoBERTa_finetuned_split{rr['split_seed']}", y_true=rr["y"], y_pred=rr["pred"][None], proba=rr["proba"][None],
                            ids=rr["ids"], labels=np.array([0, 1]), names=np.array(["0", "1"]), seeds=np.array([42]))
            acc_s = np.mean([b["_acc_samples"] for _, b in per], 0)
            f1_s = np.mean([b["_f1_samples"] for _, b in per], 0)
            accs = [ev["accuracy"] for ev, _ in per]
            f1s = [ev["macro_f1"] for ev, _ in per]
            head = {"model": "RoBERTa_finetuned", "accuracy": float(np.mean(accs)), "macro_f1": float(np.mean(f1s)),
                    "accuracy_ci95": [float(np.percentile(acc_s, 2.5)), float(np.percentile(acc_s, 97.5))],
                    "macro_f1_ci95": [float(np.percentile(f1_s, 2.5)), float(np.percentile(f1_s, 97.5))],
                    "weighted_f1": float(np.mean([ev["weighted_f1"] for ev, _ in per])),
                    "per_class_f1": {k: float(np.mean([ev["per_class_f1"][k] for ev, _ in per])) for k in ["0", "1"]},
                    "accuracy_sd_splits": float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
                    "macro_f1_sd_splits": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else None,
                    "binary_f1_mean": float(np.mean([rr["binary_f1"] for rr in runs])),
                    "match": {"accuracy": {"published": 0.983445, "reproduced": float(np.mean(accs)), "abs_diff": abs(float(np.mean(accs)) - 0.983445),
                                           "within_0.01": abs(float(np.mean(accs)) - 0.983445) <= 0.01}}}
            rec = {"condition_text": f"P0: as published; the unseeded 75/25 split is drawn with random_state {GPU_SEEDS} (training seed 42, Trainer default)",
                   "config": cfg, "deviations": AMP_DEV + [f"split seed(s) {GPU_SEEDS} for the unseeded DataFrame.sample(frac=0.75)"],
                   "sizes": {"train": int(len(tr)), "heldout": int(len(va))}, "test_labels": ["0", "1"],
                   "runs": [{"split_seed": rr["split_seed"], "eval": ev, "history": rr["history"], "binary_f1": rr["binary_f1"]} for rr, (ev, _) in zip(runs, per)],
                   "selected_model": "RoBERTa_finetuned", "headline": head, "published": NB07_PUB, "runtime_seconds": t(), "seeds": [42]}
            C.save_run("NB07", "P0", rec)
            C.runlog(f"- {pd.Timestamp.now():%Y-%m-%d %H:%M} NB07 P0: acc {head['accuracy']:.4f} over split seed(s) {GPU_SEEDS} (published 0.9834), "
                     f"binary F1 {head['binary_f1_mean']:.4f} (published 0.9829), {t()} s")
        else:
            meta = C.single_meta("depression_reddit")
            role = C.roles_for(meta, cond)
            d = ds.assign(y=ds["label"].to_numpy())
            if SMOKE:
                keep = np.zeros(len(d), bool)
                for rv in (0, 1, 2):
                    keep[np.where(role == rv)[0][:24]] = True
                role = np.where(keep, role, -1)

            def fit_fn(tr_, va_, te_, seed):
                r = finetune(ROBERTA, 2, tr_.clean_text, tr_.y, {"val": (va_.clean_text, va_.y)}, te_.clean_text, cfg, seed, "last")
                return {"models": {"RoBERTa_finetuned": {"val_pred": r["eval_logits"]["val"].argmax(1), "test_pred": r["test_logits"].argmax(1),
                                                         "test_proba": softmax(r["test_logits"]),
                                                         "info": {"history": r["history"], "seconds": r["seconds"]}}}}
            if SMOKE:
                print("smoke", cond, fit_fn(d[role == 0], d[role == 1], d[role == 2], 42)["models"]["RoBERTa_finetuned"]["info"]["seconds"]); continue
            C.run_condition("NB07", cond, d, role, "y", [0, 1], ["0", "1"], fit_fn, GPU_SEEDS,
                            {**cfg, "selection": "final epoch (as published); validation monitored only"}, AMP_DEV, NB07_PUB, id_col="pos")


# ---------------------------------------------------------------- RoBERTa on SAMH (new comparison model)
RS_CFG = {"lr": 2e-5, "bs": 16, "accum": 1, "epochs": 3, "wd": 0.01, "warmup_ratio": 0.06, "max_len": 256, "tag": "ROBERTA_SAMH"}


def roberta_samh(conds):
    df = C.load_samh()
    d = pd.DataFrame({"text": df["statement"].astype(str), "rid": df.index.to_numpy(), "y": [C.SAMH_CLASSES.index(s) for s in df["status"]]}, index=df.index)
    cfg = dict(RS_CFG, epochs=1 if SMOKE else RS_CFG["epochs"])
    for cond in conds:
        role = C.roles_for(C.samh_meta().loc[d.index], cond)
        if SMOKE:
            keep = np.zeros(len(d), bool)
            for rv in (0, 1, 2):
                keep[np.where(role == rv)[0][:24]] = True
            role = np.where(keep, role, -1)

        def fit_fn(tr_, va_, te_, seed):
            r = finetune(ROBERTA, 7, tr_.text, tr_.y, {"val": (va_.text, va_.y)}, te_.text, cfg, seed, "macro_f1:val")
            return {"models": {"RoBERTa_finetuned": {"val_pred": r["eval_logits"]["val"].argmax(1), "test_pred": r["test_logits"].argmax(1),
                                                     "test_proba": softmax(r["test_logits"]),
                                                     "info": {"chosen_epoch": r["chosen_epoch"], "history": r["history"], "seconds": r["seconds"]}}}}
        if SMOKE:
            print("smoke", cond, fit_fn(d[role == 0], d[role == 1], d[role == 2], 42)["models"]["RoBERTa_finetuned"]["info"]["chosen_epoch"]); continue
        C.run_condition("ROBERTA_SAMH", cond, d, role, "y", list(range(7)), C.SAMH_CLASSES, fit_fn, GPU_SEEDS,
                        {**cfg, "model": "roberta-base, raw statement, plain cross-entropy", "selection": "best epoch by validation macro-F1"},
                        AMP_DEV, None, id_col="rid", select_metric="macro_f1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["nb12", "nb07", "roberta_samh"])
    ap.add_argument("conds", nargs="*")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        SMOKE = True
        DEVICE = "cpu"
    elif DEVICE != "cuda":
        raise SystemExit("no CUDA device")
    torch.set_num_threads(8)
    {"nb12": lambda: nb12(a.conds or ["P0", "P1", "P2", "P3"]), "nb07": lambda: nb07(a.conds or ["P0", "P1", "P2"]),
     "roberta_samh": lambda: roberta_samh(a.conds or ["P2"])}[a.what]()
