# -*- coding: utf-8 -*-
"""Records for runs that are deliberately not executed (no numbers are produced for them).

    python -I src/p1_records.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import p1_common as C


def main():
    proto = {r["id"]: r for r in json.load(open(os.path.join(C.ROOT, "paper1_audit", "notebooks_protocol.json"), encoding="utf-8"))}
    nb02 = proto["NB02"]
    C.save_run("NB02", "P0", {
        "status": "record_only",
        "reason": "LLM notebook (Llama-3.1-8B-Instruct 4-bit QLoRA, gated weights); recorded only and not re-run",
        "published": {"metric": "accuracy", "test_n": 300, "classes": "4 (Normal, Depression, Anxiety, Bipolar)",
                      "zero_shot": nb02["metrics_reported"]["before_fine_tuning_zero_shot"],
                      "fine_tuned": {k: nb02["metrics_reported"]["after_fine_tuning"][k] for k in ("accuracy", "macro_f1", "weighted_f1")}},
        "leakage_flags": [f["pattern"] for f in nb02["leakage_flags"]]})
    C.save_run("NB04", "P0b", {
        "status": "skipped",
        "reason": "real en->fr->en back-translation not run: no offline MT model (e.g. Helsinki-NLP opus-mt-en-fr / fr-en) is available locally, "
                  "TextBlob.translate no longer exists, and translating 2 x 53,043 statements would need several GPU hours. "
                  "P0a (exact-copy augmentation, the most likely outcome of the published run) reproduces the "
                  "published accuracy within 0.01."})
    print("records written")


if __name__ == "__main__":
    main()
