"""Regression test pemisah biner Bulai (lihat docs/bulai.md).

- test_head_file: kepala model ada, bentuk bobot cocok dengan fitur 2048-dim,
  threshold di (0, 1).
- test_manifest: manifest mencatat semua foto yang ada di data/bulai/ dan
  split train/val/test terisi kedua kelas.
- test_predict_dua_foto: ujung-ke-ujung dengan backbone asli pada 2 foto
  test held-out (1 bulai, 1 bukan-bulai). Lambat (~1 menit, memuat ResNet50)
  tapi ini satu-satunya bukti skrip prediksi benar-benar jalan.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HEAD = ROOT / "models" / "bulai_classifier" / "bulai_head.npz"
DATA = ROOT / "data" / "bulai"


def test_head_file():
    assert HEAD.exists(), "models/bulai_classifier/bulai_head.npz hilang"
    d = np.load(HEAD, allow_pickle=False)
    assert int(d["feature_dim"][0]) == 2048
    assert d["coef"].shape == (1, 2048)
    assert d["scaler_mean"].shape == (2048,)
    assert list(d["classes"]) == ["bukan_bulai", "bulai"]
    thr = float(d["threshold"][0])
    assert 0.0 < thr < 1.0


def test_manifest():
    import csv

    rows = list(csv.DictReader(open(DATA / "manifest.csv")))
    assert len(rows) == 530, f"manifest.csv: {len(rows)} baris, harap 530"
    agml = list(csv.DictReader(open(DATA / "manifest_agml.csv")))
    assert len(agml) == 124, f"manifest_agml.csv: {len(agml)} baris, harap 124"
    for split in ("train", "val", "test"):
        for kelas in ("bulai", "bukan_bulai"):
            n_file = len(list((DATA / split / kelas).glob("*.jpg")))
            n_manifest = sum(1 for r in rows + agml
                             if r["split"] == split and r["kelas"] == kelas)
            assert n_file == n_manifest, (split, kelas, n_file, n_manifest)


def test_predict_dua_foto():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from bulai_predict import predict

    bulai = sorted((DATA / "test" / "bulai").glob("*.jpg"))
    bukan = sorted(p for p in (DATA / "test" / "bukan_bulai").glob("*.jpg")
                   if not p.name.startswith("agml_"))
    assert bulai and bukan
    hasil = predict([bulai[0], bukan[0]])
    assert len(hasil) == 2
    assert all("prob_bulai" in h and "prediksi" in h for h in hasil)
    # prediksi pertama (foto bulai) harus lebih yakin bulai daripada kedua
    assert hasil[0]["prob_bulai"] > hasil[1]["prob_bulai"]
