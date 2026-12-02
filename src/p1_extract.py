# -*- coding: utf-8 -*-
"""Paper 1: verify SHA256 of the downloaded Kaggle zips and extract each into its own folder.

    python -I src/p1_extract.py

Each archive goes to data_raw/kaggle/extracted/<zip name without .zip>/. Member names are
checked for absolute paths and '..' before extraction. Nothing inside the data folders is run.
"""
import hashlib
import json
import os
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAG = os.path.join(ROOT, "data_raw", "kaggle")
OUT = os.path.join(KAG, "extracted")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sums = {}
    with open(os.path.join(KAG, "SHA256SUMS.txt"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                h, name = line.split()
                sums[name.lstrip("*")] = h
    report = {}
    for name in sorted(sums):
        path = os.path.join(KAG, name)
        got = sha256(path)
        if got != sums[name]:
            raise SystemExit(f"checksum mismatch: {name}")
        target = os.path.join(OUT, name[:-4])
        members = []
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                n = info.filename.replace("\\", "/")
                if n.startswith("/") or os.path.isabs(n) or ".." in n.split("/"):
                    raise SystemExit(f"unsafe member in {name}: {n}")
                members.append({"name": n, "size": info.file_size})
            if not os.path.isdir(target):
                os.makedirs(target)
                z.extractall(target)
        report[name] = {"sha256": got, "members": members}
        print(name, "ok", [(m["name"], m["size"]) for m in members])
    os.makedirs(os.path.join(ROOT, "results", "p1"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "p1", "extract_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
