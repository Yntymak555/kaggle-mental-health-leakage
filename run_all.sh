#!/bin/bash
# Paper 1: every run in the order used for the paper. Run from the repository root.
#   PYTHON      CPU environment (requirements.txt)
#   PYTHON_GPU  environment with torch/transformers (requirements-gpu.txt); NB05 embeddings and NB06 run on its CPU
#   P1_JOBS     threads for the CPU models
# Times on 32 CPU threads and one RTX 4060 (8 GB) are in results/p1/RUNLOG.md; the whole set takes about a day.
set -e
PYTHON=${PYTHON:-python}
PYTHON_GPU=${PYTHON_GPU:-python}
export P1_JOBS=${P1_JOBS:-8}

bash data_raw/download_data.sh             # Kaggle zips -> data_raw/kaggle/
$PYTHON -I src/p1_extract.py               # checks data_raw/kaggle/SHA256SUMS.txt, extracts
$PYTHON -I src/p1_prepare.py               # duplicates, P1/P2/P3 roles, SAMH source recovery -> data/p1/*_meta.csv
$PYTHON -I src/p1_records.py               # records of runs that are not executed (NB02, NB04 P0b)

$PYTHON -I src/p1_nb08.py P0 P1 P2
$PYTHON -I src/p1_split_sensitivity.py
$PYTHON -I src/p1_nb03.py P0 P1 P2 P3
$PYTHON -I src/p1_nb04.py P0a P1 P2 P3
$PYTHON -I src/p1_nb09.py P0 P1 P2 P3
$PYTHON -I src/p1_nb05.py sample
$PYTHON_GPU -I src/p1_nb05_embed.py --device cpu
$PYTHON -I src/p1_nb05.py P0 P1 P2 P3
$PYTHON -I src/p1_nb06.py prep
$PYTHON_GPU -I src/p1_nb06.py P0 P1 P2
$PYTHON -I src/p1_new_lr.py P1 P2 P3 LOSO
$PYTHON -I src/p1_nb10.py P0 P1 P2 P3
$PYTHON -I src/p1_nb01.py P0 P1 P2 P3
$PYTHON -I src/p1_nb11.py P0 P1 P2 P3
$PYTHON -I src/p1_source_probe.py
$PYTHON -I src/p1_nb12.py prep
P1_GPU_SEEDS=42 $PYTHON_GPU -I src/p1_gpu.py nb12 P0 P1 P2 P3
P1_GPU_SEEDS=42 $PYTHON_GPU -I src/p1_gpu.py nb07 P0 P1 P2
P1_GPU_SEEDS=42,43,44 $PYTHON_GPU -I src/p1_gpu.py roberta_samh P2 P3

$PYTHON -I src/p1_summary.py               # results/p1/summary.csv, summary.json
$PYTHON -I src/p1_facts.py
$PYTHON -I src/p1_review_checks.py         # paired bootstrap, alternative explanations of the P3 drop
$PYTHON -I src/p1_review_train.py A B C D E
$PYTHON -I src/p1_range_report.py
$PYTHON -I src/p1_table1.py
$PYTHON -I src/p1_figure.py
