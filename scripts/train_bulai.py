#!/usr/bin/env python3
"""
Latih pemisah biner Bulai vs bukan-Bulai (kepala klasifikasi di atas backbone
ResNet50 Tahap 1 yang dibekukan).

Metode (dipilih karena data kecil + CPU tanpa GPU + RAM ketat):
  * Backbone: mesabo/agri-plant-disease-resnet50 (sudah terunduh di cache,
    dipakai Tahap 1) — bobot DIBEKUKAN, hanya ekstraksi fitur 2048-dim.
  * Kepala: LogisticRegression (scikit-learn) di atas fitur terstandarisasi.
    C dipilih grid-search di val; class_weight='balanced'.
  * TIDAK ada fine-tuning ujung-ke-ujung: hemat RAM, cepat, dan cukup untuk
    pemisah biner dengan ~300-400 foto latih.
  * Threshold dipilih di split val (balanced accuracy maks.), lalu dipakai
    apa adanya di test — tanpa tuning di test.

Putaran 2 (9 Des 2026): kelas negatif ditambah foto AgML (penyakit lain +
gaya foto lab) karena putaran 1 gagal total pada foto lab Tahap 1
(uji_tahap1 akurasi 0,41 — 19/32 diprediksi bulai). Lihat
scripts/fetch_bulai_negatif.py. Train bulai juga ditambah 150 -> 200.

Data: data/bulai/{train,val,test}/{bulai,bukan_bulai} + test_moderat
  (lihat scripts/fetch_bulai.py dan data/bulai/SUMBER.md).
Uji tambahan (di luar distribusi latih): data/uji/* (32 foto Tahap 1:
  sehat/karat/hawar/bercak_abu_abu) — semuanya harus diprediksi bukan_bulai.

Keluaran:
  * models/bulai_classifier/bulai_head.npz — bobot kepala + scaler + threshold
  * results/evaluasi-bulai.csv — prediksi per foto (test + moderat + uji)
  * results/evaluasi-bulai.json — ringkasan metrik terukur

Jalankan dari root proyek:
  ~/venv_hf/bin/python scripts/train_bulai.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "bulai"
UJI = ROOT / "data" / "uji"
MODEL_NAME = "mesabo/agri-plant-disease-resnet50"
OUT_DIR = ROOT / "models" / "bulai_classifier"
RESULTS = ROOT / "results"
BATCH = 2
SEED = 42


def load_backbone():
    import torch
    from transformers import AutoModelForImageClassification

    torch.set_num_threads(2)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME, local_files_only=True)
    model.eval()
    return model


def preprocess(paths):
    """Preprocessing persis Tahap 1 (lihat src/model.py _ManualProcessor)."""
    import torch
    from PIL import Image
    from torchvision import transforms

    t = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return torch.stack([t(Image.open(p).convert("RGB")) for p in paths])


def extract_features(model, items):
    """items: list[(path, split, kelas, subkelas)]. Kembalikan array fitur."""
    import torch

    feats = []
    with torch.no_grad():
        for i in range(0, len(items), BATCH):
            chunk = items[i:i + BATCH]
            x = preprocess([c[0] for c in chunk])
            out = model.resnet(pixel_values=x)
            pool = getattr(out, "pooler_output", None)
            if pool is None:  # fallback: rata-rata spasial
                pool = out.last_hidden_state.mean(dim=(2, 3))
            pool = pool.reshape(pool.shape[0], -1)  # (B,2048,1,1) -> (B,2048)
            feats.append(pool.cpu().numpy())
            if (i // BATCH) % 50 == 0:
                print(f"  fitur {i + len(chunk)}/{len(items)}", flush=True)
    return np.concatenate(feats, axis=0)


def collect():
    """Kumpulkan semua foto + labelnya. Label 1 = bulai, 0 = bukan_bulai."""
    items = []
    for split in ("train", "val", "test"):
        for kelas, y in (("bulai", 1), ("bukan_bulai", 0)):
            d = DATA / split / kelas
            for p in sorted(d.glob("*.jpg")):
                if p.name.startswith("agml_"):
                    # agml_<Label>_<row>.jpg, Label bisa mengandung _
                    label = "_".join(p.stem.split("_")[1:-1])
                    sub = f"agml:{label}"
                else:
                    sub = kelas
                items.append((p, split, kelas, y, sub))
    d = DATA / "test_moderat"
    for kelas, y in (("bulai_ringan", 1), ("bukan_bulai", 0)):
        for p in sorted((d / kelas).glob("*.jpg")):
            items.append((p, "test_moderat", kelas, y, kelas))
    for sub in sorted(UJI.iterdir()):
        if not sub.is_dir():
            continue
        for p in sorted(sub.glob("*.jpg")):
            items.append((p, "uji_tahap1", "bukan_bulai", 0, f"uji:{sub.name}"))
    return items


def metrics(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    acc = (tp + tn) / n if n else 0.0
    rec_pos = tp / (tp + fn) if (tp + fn) else 0.0  # bulai terdeteksi
    rec_neg = tn / (tn + fp) if (tn + fp) else 0.0  # bukan-bulai benar
    bal = (rec_pos + rec_neg) / 2
    return {"n": n, "akurasi": round(acc, 4), "bulai_recall": round(rec_pos, 4),
            "bukan_bulai_recall": round(rec_neg, 4),
            "balanced_accuracy": round(bal, 4),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn}


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    items = collect()
    print(f"total foto: {len(items)}")
    model = load_backbone()
    print("backbone dimuat, ekstraksi fitur...")
    X = extract_features(model, items)
    print(f"fitur: {X.shape}")
    y = np.array([it[3] for it in items])
    splits = np.array([it[1] for it in items])

    tr = splits == "train"
    va = splits == "val"
    scaler = StandardScaler().fit(X[tr])
    Xz = scaler.transform(X)
    # grid-search C di val (balanced accuracy), seri -> C terkecil
    best = None
    for C in (0.01, 0.05, 0.1, 0.5, 1.0):
        clf_c = LogisticRegression(C=C, max_iter=2000, random_state=SEED,
                                   class_weight="balanced")
        clf_c.fit(Xz[tr], y[tr])
        prob_c = clf_c.predict_proba(Xz[va])[:, 1]
        bal_c = max(metrics(y[va], prob_c, float(t))["balanced_accuracy"]
                    for t in np.arange(0.05, 0.96, 0.05))
        print(f"  C={C}: balanced acc val maks {bal_c:.4f}")
        if best is None or bal_c > best[0] + 1e-9:
            best = (bal_c, C, clf_c)
    _, best_C, clf = best
    prob = clf.predict_proba(Xz)[:, 1]
    print(f"C terpilih: {best_C}")

    # pilih threshold di val (balanced accuracy maks.), grid 0.05
    best_thr, best_bal = 0.5, -1.0
    for thr in np.arange(0.05, 0.96, 0.05):
        m = metrics(y[va], prob[va], float(thr))
        if m["balanced_accuracy"] > best_bal:
            best_thr, best_bal = float(thr), m["balanced_accuracy"]
    print(f"threshold val: {best_thr} (balanced acc val {best_bal:.4f})")
    print("val :", metrics(y[va], prob[va], best_thr))
    print("train:", metrics(y[tr], prob[tr], best_thr))

    # evaluasi: test utama + zona abu-abu + uji Tahap 1, dilaporkan terpisah
    summary = {"backbone": MODEL_NAME + " (dibekukan, fitur pooler 2048-d)",
               "kepala": (f"LogisticRegression(C={best_C}, "
                          "class_weight='balanced') atas fitur terstandarisasi"),
               "threshold": best_thr, "n_train": int(tr.sum()),
               "n_val": int(va.sum())}
    groups = [("test", splits == "test"),
              ("test_bulai", (splits == "test") & (y == 1)),
              ("test_bukan_bulai_rgb", (splits == "test") & (y == 0) &
               np.array([it[4] == "bukan_bulai" for it in items])),
              ("test_bukan_bulai_agml", (splits == "test") & (y == 0) &
               np.array([it[4].startswith("agml:") for it in items])),
              ("test_moderat", splits == "test_moderat"),
              ("uji_tahap1", splits == "uji_tahap1")]
    for name, mask in groups:
        m = metrics(y[mask], prob[mask], best_thr)
        summary[name] = m
        print(f"{name}: {m}")

    # simpan kepala model
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "bulai_head.npz",
             coef=clf.coef_.astype(np.float64),
             intercept=clf.intercept_.astype(np.float64),
             scaler_mean=scaler.mean_.astype(np.float64),
             scaler_scale=scaler.scale_.astype(np.float64),
             threshold=np.array([best_thr]),
             classes=np.array(["bukan_bulai", "bulai"]),
             backbone=np.array([MODEL_NAME]),
             feature_dim=np.array([X.shape[1]]))

    # CSV per foto (hanya split evaluasi, bukan train/val)
    RESULTS.mkdir(parents=True, exist_ok=True)
    import csv
    eval_mask = np.isin(splits, ["test", "test_moderat", "uji_tahap1"])
    with open(RESULTS / "evaluasi-bulai.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "kelas_benar", "subkelas",
                    "prob_bulai", "prediksi", "benar"])
        for it, p, yy, m in zip(items, prob, y, eval_mask):
            if not m:
                continue
            pred = "bulai" if p >= best_thr else "bukan_bulai"
            w.writerow([str(it[0].relative_to(ROOT)), it[1], it[2], it[4],
                        round(float(p), 4), pred, int(pred == it[2] or
                        (it[2] == "bulai_ringan" and pred == "bulai"))])
    with open(RESULTS / "evaluasi-bulai.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nOK: {OUT_DIR / 'bulai_head.npz'}")
    print(f"OK: {RESULTS / 'evaluasi-bulai.csv'} + evaluasi-bulai.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
