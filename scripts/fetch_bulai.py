#!/usr/bin/env python3
"""
Tarik foto Bulai (downy mildew) RGB dari Hugging Face via Datasets Server API.

Sumber: shunshun2001/Downy_Mildew_Corn_Thermal_and_RGB_Images
  https://huggingface.co/datasets/shunshun2001/Downy_Mildew_Corn_Thermal_and_RGB_Images
  config=default, split=train, 2287 baris, 12 label (tingkat ketahanan genotipe).

PENTING — pemetaan label -> kelas biner (didokumentasikan di data/bulai/SUMBER.md):
  * Dataset ini BUKAN berlabel "bulai vs sehat". Labelnya adalah tingkat
    ketahanan genotipe jagung terhadap bulai, dan isinya campuran foto RGB
    dan foto THERMAL (FLIR) dalam folder berlabel sama (beda kapitalisasi).
  * Hanya foto RGB yang dipakai (baris 0-1094, label HURUF BESAR).
    Foto thermal (baris 1095-2286, label Title Case) TIDAK dipakai:
    model kamera RGB tidak bisa memakai citra thermal.
  * Kelas "bulai" = genotipe SUSCEPTIBLE (gejala klorosis sejajar tulang daun
    terverifikasi visual pada sampel) — HIGHLY SUSCEPTIBLE + SUSCEPTIBLE.
  * Kelas "bukan_bulai" = genotipe RESISTANT (daun hijau tanpa gejala,
    terverifikasi visual) — HIGHLY RESISTANT + RESISTANT.
  * Kelas MODERATE (MODERATELY SUSCEPTIBLE / MODERATELY RESISTANT) TIDAK
    dipakai training: gejalanya ringan/ambigu. Sebagian kecil dipakai hanya
    sebagai uji zona-abu-abu (test_moderat), dilaporkan terpisah.
  * Rentang baris per label terverifikasi via API (blok berurutan):
    HIGHLY RESISTANT 0-220, HIGHLY SUSCEPTIBLE 221-419,
    MODERATELY RESISTANT 420-594, MODERATELY SUSCEPTIBLE 595-751,
    RESISTANT 752-966, SUSCEPTIBLE 967-1094.

Hanya mengunduh foto yang dipilih (480 foto, ~50 MB), bukan zip 940 MB.
Manifest lengkap (row_idx + URL + sha256) ditulis ke data/bulai/manifest.csv.

Jalankan dari root proyek:
  ~/venv_hf/bin/python scripts/fetch_bulai.py
"""
import csv
import hashlib
import random
import sys
from pathlib import Path

import requests

BASE = "https://datasets-server.huggingface.co"
DATASET = "shunshun2001/Downy_Mildew_Corn_Thermal_and_RGB_Images"
OUT = Path(__file__).resolve().parent.parent / "data" / "bulai"
SEED = 42

# label HF (int) -> (nama label, rentang baris inklusif, kelas biner)
GROUPS = {
    "bulai": [(1, "HIGHLY SUSCEPTIBLE", 221, 419),
              (10, "SUSCEPTIBLE", 967, 1094)],
    "bukan_bulai": [(0, "HIGHLY RESISTANT", 0, 220),
                    (8, "RESISTANT", 752, 966)],
}
MODERAT = {
    "bulai_ringan": (5, "MODERATELY SUSCEPTIBLE", 595, 751),
    "bukan_bulai": (4, "MODERATELY RESISTANT", 420, 594),
}
# jumlah per kelompok: (train, val, test)
N_SPLIT = {"bulai": (150, 30, 40), "bukan_bulai": (150, 30, 40)}
N_MODERAT = 20


def fetch_rows(start: int, end: int) -> list[dict]:
    """Ambil row_idx + URL gambar untuk rentang baris [start, end]."""
    rows = []
    off = start
    while off <= end:
        length = min(50, end - off + 1)
        r = requests.get(BASE + "/rows", params={
            "dataset": DATASET, "config": "default", "split": "train",
            "offset": off, "length": length}, timeout=60)
        r.raise_for_status()
        for row in r.json()["rows"]:
            img = row["row"]["image"]
            rows.append({"row_idx": row["row_idx"], "label": row["row"]["label"],
                         "url": img["src"]})
        off += length
    assert len(rows) == end - start + 1, f"rentang {start}-{end}: dapat {len(rows)}"
    return rows


def sample_split(rows: list[dict], n_train: int, n_val: int, n_test: int, rng: random.Random):
    rng.shuffle(rows)
    return {"train": rows[:n_train],
            "val": rows[n_train:n_train + n_val],
            "test": rows[n_train + n_val:n_train + n_val + n_test]}


def download(url: str, dest: Path) -> str:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return hashlib.sha256(r.content).hexdigest()


def main() -> int:
    rng = random.Random(SEED)
    manifest = []
    for kelas, parts in GROUPS.items():
        n_train, n_val, n_test = N_SPLIT[kelas]
        total = n_train + n_val + n_test
        # sampling proporsional per label sumber
        picked = {"train": [], "val": [], "test": []}
        for label_id, label_name, start, end in parts:
            rows = fetch_rows(start, end)
            assert all(x["label"] == label_id for x in rows), "label tak cocok"
            share = len(rows) / sum(e - s + 1 for _, _, s, e in parts)
            n_t = round(n_train * share)
            n_v = round(n_val * share)
            n_e = round(n_test * share)
            sub = sample_split(rows, n_t, n_v, n_e, rng)
            for split in picked:
                for x in sub[split]:
                    picked[split].append({**x, "label_name": label_name})
        # rapikan jumlah (pembulatan bisa selisih 1): potong/isi dari train
        for split, target in (("train", n_train), ("val", n_val), ("test", n_test)):
            picked[split] = picked[split][:target]
            assert len(picked[split]) == target, (kelas, split, len(picked[split]))
        for split, items in picked.items():
            for x in items:
                dest = OUT / split / kelas / f"row{x['row_idx']}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                sha = download(x["url"], dest)
                manifest.append({"split": split, "kelas": kelas,
                                 "sumber_label": x["label_name"],
                                 "row_idx": x["row_idx"], "url": x["url"],
                                 "file": str(dest.relative_to(OUT)), "sha256": sha})
                print(f"{split}/{kelas} row{x['row_idx']} ({x['label_name']}) {dest.stat().st_size//1024} KB")
    for kelas, (label_id, label_name, start, end) in MODERAT.items():
        rows = fetch_rows(start, end)
        assert all(x["label"] == label_id for x in rows), "label tak cocok"
        rng.shuffle(rows)
        for x in rows[:N_MODERAT]:
            dest = OUT / "test_moderat" / kelas / f"row{x['row_idx']}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            sha = download(x["url"], dest)
            manifest.append({"split": "test_moderat", "kelas": kelas,
                             "sumber_label": label_name,
                             "row_idx": x["row_idx"], "url": x["url"],
                             "file": str(dest.relative_to(OUT)), "sha256": sha})
            print(f"test_moderat/{kelas} row{x['row_idx']} ({label_name})")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "kelas", "sumber_label",
                                          "row_idx", "url", "file", "sha256"])
        w.writeheader()
        w.writerows(manifest)
    print(f"\nOK: {len(manifest)} foto -> {OUT} (+ manifest.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
