#!/usr/bin/env python3
"""
Prediksi Bulai vs bukan-Bulai untuk satu foto (RGB) dengan pemisah biner.

Memakai backbone Tahap 1 yang dibekukan (mesabo/agri-plant-disease-resnet50,
fitur pooler 2048-dim) + kepala LogisticRegression dari
models/bulai_classifier/bulai_head.npz (lihat scripts/train_bulai.py).

Contoh:
  ~/venv_hf/bin/python src/bulai_predict.py data/bulai/test/bulai/row225.jpg
  ~/venv_hf/bin/python src/bulai_predict.py data/lapangan/ --threshold 0.5

Keluaran: {"prediksi": "bulai"|"bukan_bulai", "prob_bulai": float,
"threshold": float}. Threshold default = yang dipilih di split val saat
training (tersimpan di .npz); bisa dioverride dengan --threshold.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HEAD = ROOT / "models" / "bulai_classifier" / "bulai_head.npz"
MODEL_NAME = "mesabo/agri-plant-disease-resnet50"


def load_head():
    d = np.load(HEAD, allow_pickle=False)
    return d


def preprocess(path):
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
    return t(Image.open(path).convert("RGB")).unsqueeze(0)


def predict(paths, threshold=None):
    import torch
    from transformers import AutoModelForImageClassification

    head = load_head()
    thr = float(threshold) if threshold is not None else float(head["threshold"][0])
    model = AutoModelForImageClassification.from_pretrained(
        str(head["backbone"][0]), local_files_only=True)
    model.eval()
    w = head["coef"][0]
    b = float(head["intercept"][0])
    mean, scale = head["scaler_mean"], head["scaler_scale"]
    out = []
    with torch.no_grad():
        for p in paths:
            x = preprocess(p)
            feat = model.resnet(pixel_values=x).pooler_output
            feat = feat.reshape(feat.shape[0], -1).cpu().numpy()[0]
            z = (feat - mean) / scale
            logit = float(z @ w + b)
            prob = 1.0 / (1.0 + np.exp(-logit))
            out.append({"file": str(p), "prediksi": "bulai" if prob >= thr else "bukan_bulai",
                        "prob_bulai": round(float(prob), 4), "threshold": thr})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", help="foto (.jpg/.png) atau folder berisi foto")
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()
    p = Path(args.path)
    if p.is_dir():
        paths = sorted([x for x in p.rglob("*")
                        if x.suffix.lower() in (".jpg", ".jpeg", ".png")])
    else:
        paths = [p]
    if not paths:
        print("tidak ada foto ditemukan", file=sys.stderr)
        return 1
    for r in predict(paths, args.threshold):
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
