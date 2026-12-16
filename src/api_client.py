"""
Tarik data via API, TANPA unduh dataset GB-an.

Dua API Hugging Face yang dipakai di sini:

1. Datasets Server API — untuk DATASET (foto uji)
   GET https://datasets-server.huggingface.co/rows
     ?dataset=Project-AgML/corn_maize_leaf_disease
     &config=default&split=train&offset=0&length=100
   - length maksimal 100 per panggilan.
   - Gambar dikembalikan sebagai URL bertanda tangan (src), bukan file.
     Kita unduh HANYA URL yang kita pilih, mis. 8 foto per kelas.
     Total untuk 32 foto 256x256: sekitar 1-2 MB, bukan 171 MB / 2 GB.
   - Dataset ini sudah terverifikasi via API 9 Des 2026:
     config=default, split=train, 4.188 baris,
     label: 0=Blight, 1=Common_Rust, 2=Gray_Leaf_Spot, 3=Healthy.
     Baris tersusun per blok kelas: Healthy (0-1161), Gray (1162-1735),
     Blight (1736-2881), Common_Rust (2882-4187) — terverifikasi via API.

2. Inference API — untuk PREDIKSI (model)
   POST https://api-inference.huggingface.co/models/<model>
   atau via huggingface_hub.InferenceClient.
   Model jalan di server Hugging Face, laptop kita TIDAK unduh bobot model.
   Butuh HF_TOKEN gratis dari https://huggingface.co/settings/tokens

Contoh:
  # Lihat 5 baris pertama, tanpa unduh gambar sama sekali:
  python -m src.api_client rows --offset 0 --length 5

  # Tarik 8 foto per kelas (total 32) via API, simpan ke data/uji/:
  python -m src.api_client fetch --per-kelas 8 --out data/uji

  # Prediksi 1 foto via Inference API (tanpa unduh model):
  HF_TOKEN=hf_xxx python -m src.api_client predict --image data/contoh/daun1.jpg

Butuh: pip install requests huggingface_hub
"""
import argparse
import os
from pathlib import Path

import requests

BASE = "https://datasets-server.huggingface.co"
DATASET = "Project-AgML/corn_maize_leaf_disease"
CONFIG = "default"
SPLIT = "train"

LABEL_NAMES = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]
LABEL_TO_FOLDER = {
    "Blight": "hawar",
    "Common_Rust": "karat",
    "Gray_Leaf_Spot": "bercak_abu_abu",
    "Healthy": "sehat",
}


def get_rows(offset: int = 0, length: int = 10) -> dict:
    """Satu panggilan /rows. Tidak mengunduh gambar, hanya JSON + URL gambar."""
    r = requests.get(
        f"{BASE}/rows",
        params={"dataset": DATASET, "config": CONFIG, "split": SPLIT,
                "offset": offset, "length": min(length, 100)},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def get_info() -> dict:
    """Info dataset: jumlah baris, ukuran total di server (bukan yang kita unduh)."""
    r = requests.get(f"{BASE}/size", params={"dataset": DATASET}, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_samples(per_kelas: int = 8, out: str | Path = "data/uji") -> dict:
    """
    Tarik hanya `per_kelas` foto per kelas via API.
    Hematnya: dataset tersusun per blok kelas, jadi kita lompat langsung
    ke awal tiap blok (terverifikasi 9 Des 2026), bukan scan 4.188 baris.
    Kalau blok bergeser, jatuh ke scan paginasi biasa.
    Lalu unduh HANYA URL gambar yang terpilih.
    """
    out = Path(out)
    from collections import Counter

    hitung: Counter[str] = Counter()
    terpilih: list[tuple[str, str, int]] = []

    hint_offset = {"Healthy": 0, "Gray_Leaf_Spot": 1162, "Blight": 1736,
                   "Common_Rust": 2882}

    def ambil_dari_offset(offset: int, label_target: str) -> bool:
        data = get_rows(offset=offset, length=100)
        dapat = 0
        for row in data.get("rows", []):
            label = LABEL_NAMES[row["row"]["label"]]
            if label != label_target or hitung[label] >= per_kelas:
                continue
            terpilih.append((label, row["row"]["image"]["src"], row["row_idx"]))
            hitung[label] += 1
            dapat += 1
            if hitung[label] >= per_kelas:
                break
        return dapat > 0

    for label in LABEL_NAMES:
        if hitung[label] >= per_kelas:
            continue
        if not ambil_dari_offset(hint_offset[label], label):
            offset = 0
            while offset < 4188 and hitung[label] < per_kelas:
                data = get_rows(offset=offset, length=100)
                rows = data.get("rows", [])
                if not rows:
                    break
                for row in rows:
                    lab = LABEL_NAMES[row["row"]["label"]]
                    if lab == label and hitung[lab] < per_kelas:
                        terpilih.append((lab, row["row"]["image"]["src"], row["row_idx"]))
                        hitung[lab] += 1
                offset += len(rows)

    total_bytes = 0
    tersimpan = 0
    for label, src, row_idx in terpilih:
        folder = LABEL_TO_FOLDER[label]
        tujuan = out / folder / f"api_{row_idx:04d}.jpg"
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(src, timeout=30)
        resp.raise_for_status()
        tujuan.write_bytes(resp.content)
        total_bytes += len(resp.content)
        tersimpan += 1
        print(f"  {tersimpan}. {label} (row {row_idx}) -> {tujuan} "
              f"({len(resp.content)/1024:.1f} KB)")

    print(f"\nSelesai: {tersimpan} foto, total {total_bytes/1024:.1f} KB "
          f"({total_bytes/1024/1024:.2f} MB) — bukan GB.")
    print(f"Per kelas: {dict(hitung)}")
    return {"tersimpan": tersimpan, "total_bytes": total_bytes,
            "per_kelas": dict(hitung), "out": str(out)}


def predict_via_api(image_path: str | Path, model: str = "mesabo/agri-plant-disease-resnet50",
                    token: str | None = None) -> list[dict]:
    """
    Prediksi via Inference API — model TIDAK diunduh ke laptop.
    Butuh HF_TOKEN gratis.
    """
    from huggingface_hub import InferenceClient

    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Butuh HF_TOKEN. Buat token gratis di "
            "https://huggingface.co/settings/tokens lalu jalankan:\n"
            "  HF_TOKEN=hf_xxx python -m src.api_client predict --image <file>"
        )
    client = InferenceClient(model=model, token=token)
    hasil = client.image_classification(str(image_path))
    return [{"label": h["label"], "score": float(h["score"])} for h in hasil]


def main():
    ap = argparse.ArgumentParser(description="Tarik data jagung via API (tanpa GB)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("rows", help="Lihat N baris via API, tanpa unduh gambar")
    pr.add_argument("--offset", type=int, default=0)
    pr.add_argument("--length", type=int, default=5)

    pf = sub.add_parser("fetch", help="Tarik N foto per kelas via API ke data/uji/")
    pf.add_argument("--per-kelas", type=int, default=8)
    pf.add_argument("--out", default="data/uji")

    pp = sub.add_parser("predict", help="Prediksi 1 foto via Inference API")
    pp.add_argument("--image", required=True)
    pp.add_argument("--model", default="mesabo/agri-plant-disease-resnet50")
    pp.add_argument("--token", default=None)

    pi = sub.add_parser("info", help="Info dataset di server")

    args = ap.parse_args()

    if args.cmd == "rows":
        data = get_rows(args.offset, args.length)
        print(f"Fitur: {data.get('features')}")
        for row in data.get("rows", []):
            lab = LABEL_NAMES[row["row"]["label"]]
            img = row["row"]["image"]
            print(f"row {row['row_idx']}: {lab} — {img['width']}x{img['height']} "
                  f"— URL gambar tersedia (belum diunduh)")
    elif args.cmd == "fetch":
        fetch_samples(per_kelas=args.per_kelas, out=args.out)
    elif args.cmd == "predict":
        hasil = predict_via_api(args.image, model=args.model, token=args.token)
        for h in hasil:
            print(f"{h['label']}: {h['score']*100:.2f}%")
    elif args.cmd == "info":
        info = get_info()
        size = info["size"]["dataset"]
        print(f"Dataset: {DATASET}")
        print(f"Baris: {size['num_rows']}")
        print(f"Ukuran total DI SERVER: {size['num_bytes_original_files']/1024/1024:.1f} MB")
        print("Yang kita tarik via API: hanya baris yang kita minta, bukan semuanya.")


if __name__ == "__main__":
    main()
