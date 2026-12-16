"""Prediksi satu foto (Tahap 1). Dipakai lewat main.py predict."""
import json
from pathlib import Path
from .config import load_config
from .labels import info_label
from .model import load_model, predict_image


def run_predict(image_path: str, topk: int | None = None, output: str | None = None,
                config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    topk = topk or cfg["model"].get("topk", 3)
    threshold = cfg["model"].get("confidence_threshold", 0.60)

    bundle = load_model(cfg)
    preds = predict_image(bundle, image_path, topk=topk)

    hasil = {
        "image": str(image_path),
        "model": cfg["model"]["name"],
        "backend": cfg["model"]["backend"],
        "threshold": threshold,
        "topk": [],
        "peringatan": None,
    }
    for p in preds:
        info = info_label(p["label"])
        hasil["topk"].append({
            "label_en": p["label"],
            "nama_id": info["nama_id"],
            "confidence_pct": round(p["confidence"] * 100, 2),
            "gejala": info["gejala"],
            "waktu": info["waktu"],
        })

    terbaik = hasil["topk"][0] if hasil["topk"] else None
    if terbaik and terbaik["confidence_pct"] / 100 < threshold:
        hasil["peringatan"] = (
            f"Keyakinan rendah ({terbaik['confidence_pct']}%). "
            "Foto ulang dengan cahaya cukup, latar polos, satu daun memenuhi frame, "
            "dan jarak dekat. Hasil ini jangan dipakai sebagai diagnosis."
        )
    hasil["prediksi_utama"] = terbaik

    if output:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(hasil, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Hasil disimpan ke {out}")

    return hasil


def cetak(hasil: dict) -> None:
    print(f"\nFoto: {hasil['image']}")
    print(f"Model: {hasil['model']} ({hasil['backend']})")
    for i, p in enumerate(hasil["topk"], 1):
        print(f"  {i}. {p['nama_id']} — {p['confidence_pct']}%")
        print(f"     Label: {p['label_en']} | Gejala: {p['gejala']} | Waktu: {p['waktu']}")
    if hasil.get("peringatan"):
        print(f"\nPERINGATAN: {hasil['peringatan']}")
