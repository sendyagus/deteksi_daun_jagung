#!/usr/bin/env python3
"""
Tambahan data negatif untuk pemisah Bulai (putaran ke-2).

Latar: putaran 1 (train hanya daun latar-hitam) gagal total pada foto lab
Tahap 1 — 19/32 foto sehat/karat/hawar/bercak diprediksi "bulai"
(results/evaluasi-bulai.json v1: uji_tahap1 akurasi 0,41). Kelas negatif
harus mencakup penyakit lain + gaya foto lab, bukan cuma daun resistant
latar hitam. Jadi script ini:

1. Menambah 50 foto bulai ke train (25 per label sumber, dari baris yang
   BELUM dipakai di manifest.csv) -> train bulai 150 -> 200.
2. Mengambil foto AgML segar (Project-AgML/corn_maize_leaf_disease, dataset
   yang sama dengan Tahap 1) sebagai negatif tambahan — BARIS BERBEDA dari
   data/uji (Healthy 0-7, Gray 1162-1169, Blight 1736-1743, Rust 2882-2889)
   supaya data/uji tetap jadi uji held-out yang bersih:
     train 17/kelas (68), val 4/kelas (16), test 10/kelas (40).
   Disimpan di folder bukan_bulai yang sama (nama file agml_<label>_<row>.jpg)
   dan dicatat di data/bulai/manifest_agml.csv.

Jalankan dari root proyek:
  ~/venv_hf/bin/python scripts/fetch_bulai_negatif.py
"""
import csv
import hashlib
import random
import sys
from pathlib import Path

import requests

BASE = "https://datasets-server.huggingface.co"
OUT = Path(__file__).resolve().parent.parent / "data" / "bulai"
SEED = 43

# --- 1. Tambahan bulai (dataset shunshun2001) ---
BULAI_DS = "shunshun2001/Downy_Mildew_Corn_Thermal_and_RGB_Images"
BULAI_SRC = [(1, "HIGHLY SUSCEPTIBLE", 221, 419),
             (10, "SUSCEPTIBLE", 967, 1094)]
N_TAMBAH_PER_LABEL = 25

# --- 2. Negatif AgML ---
AGML_DS = "Project-AgML/corn_maize_leaf_disease"
AGML_LABELS = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]
AGML_BLOCKS = {"Healthy": (0, 1161), "Gray_Leaf_Spot": (1162, 1735),
               "Blight": (1736, 2881), "Common_Rust": (2882, 4187)}
AGML_N = {"train": 17, "val": 4, "test": 10}  # per kelas
AGML_SKIP_FIRST = 50  # jauhi baris data/uji (8 pertama tiap blok)


def get_rows(dataset, offset, length):
    r = requests.get(BASE + "/rows", params={
        "dataset": dataset, "config": "default", "split": "train",
        "offset": offset, "length": length}, timeout=60)
    r.raise_for_status()
    return r.json()["rows"]


def download(url: str, dest: Path) -> str:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return hashlib.sha256(r.content).hexdigest()


def main() -> int:
    rng = random.Random(SEED)
    # --- 1. bulai tambahan ---
    dipakai = set()
    with open(OUT / "manifest.csv", newline="") as f:
        for row in csv.DictReader(f):
            dipakai.add((row["sumber_label"], int(row["row_idx"])))
    new_rows = []
    with open(OUT / "manifest.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "kelas", "sumber_label",
                                          "row_idx", "url", "file", "sha256"])
        for label_id, label_name, start, end in BULAI_SRC:
            rows = []
            off = start
            while off <= end:
                for row in get_rows(BULAI_DS, off, min(50, end - off + 1)):
                    if row["row"]["label"] == label_id:
                        rows.append(row)
                off += 50
            bebas = [r for r in rows
                     if (label_name, r["row_idx"]) not in dipakai]
            rng.shuffle(bebas)
            for row in bebas[:N_TAMBAH_PER_LABEL]:
                dest = OUT / "train" / "bulai" / f"row{row['row_idx']}.jpg"
                sha = download(row["row"]["image"]["src"], dest)
                rec = {"split": "train", "kelas": "bulai",
                       "sumber_label": label_name, "row_idx": row["row_idx"],
                       "url": row["row"]["image"]["src"],
                       "file": str(dest.relative_to(OUT)), "sha256": sha}
                w.writerow(rec)
                new_rows.append(rec)
                print(f"train/bulai row{row['row_idx']} ({label_name})")
    print(f"bulai tambahan: {len(new_rows)} foto")

    # --- 2. negatif AgML ---
    agml_manifest = []
    for label in AGML_LABELS:
        lo, hi = AGML_BLOCKS[label]
        # kumpulkan kandidat (lewati 50 baris pertama blok)
        kandidat = []
        off = lo + AGML_SKIP_FIRST
        while off <= hi and len(kandidat) < 200:
            for row in get_rows(AGML_DS, off, min(50, hi - off + 1)):
                if row["row"]["label"] == AGML_LABELS.index(label):
                    kandidat.append(row)
            off += 50
        rng.shuffle(kandidat)
        ambil = {"train": kandidat[:17], "val": kandidat[17:21],
                 "test": kandidat[21:31]}
        for split, items in ambil.items():
            for row in items:
                dest = OUT / split / "bukan_bulai" / \
                    f"agml_{label}_{row['row_idx']}.jpg"
                sha = download(row["row"]["image"]["src"], dest)
                agml_manifest.append(
                    {"split": split, "kelas": "bukan_bulai",
                     "sumber": "Project-AgML/corn_maize_leaf_disease",
                     "sumber_label": label, "row_idx": row["row_idx"],
                     "url": row["row"]["image"]["src"],
                     "file": str(dest.relative_to(OUT)), "sha256": sha})
                print(f"{split}/bukan_bulai agml {label} row{row['row_idx']}")
    with open(OUT / "manifest_agml.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "kelas", "sumber",
                                          "sumber_label", "row_idx", "url",
                                          "file", "sha256"])
        w.writeheader()
        w.writerows(agml_manifest)
    print(f"\nOK: +{len(new_rows)} bulai train, +{len(agml_manifest)} AgML negatif")
    return 0


if __name__ == "__main__":
    sys.exit(main())
