"""
Evaluasi Tahap 1 pada 20-30 foto lapangan.

Struktur data/uji/ yang diharapkan:
  data/uji/sehat/*.jpg
  data/uji/karat/*.jpg
  data/uji/bercak_abu_abu/*.jpg
  data/uji/hawar/*.jpg

Output: CSV di results/ + ringkasan akurasi di terminal.
Kolom CSV: file, label_benar, label_prediksi, nama_id, confidence_pct, benar,
catatan (isi manual: cahaya / latar / jarak / posisi daun).
"""
import csv
from collections import Counter
from pathlib import Path

from .config import load_config
from .labels import FOLDER_KE_LABEL, nama_indonesia
from .model import load_model, predict_image

GAMBAR_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def run_evaluate(data_dir: str | None = None, output: str | None = None,
                 config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    data = Path(data_dir or cfg["paths"]["data_uji"])
    out_csv = Path(output or Path(cfg["paths"]["results"]) / "evaluasi.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    bundle = load_model(cfg)

    rows = []
    benar = 0
    total = 0
    salah_detail = []

    for folder in sorted(p for p in data.iterdir() if p.is_dir()):
        label_benar = FOLDER_KE_LABEL.get(folder.name)
        if not label_benar:
            print(f"Lewati folder tidak dikenal: {folder.name} (tambahkan ke FOLDER_KE_LABEL)")
            continue
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in GAMBAR_EXT:
                continue
            total += 1
            preds = predict_image(bundle, f, topk=1)
            top = preds[0]
            is_benar = top["label"] == label_benar
            if is_benar:
                benar += 1
            else:
                salah_detail.append((str(f), label_benar, top["label"], top["confidence"]))

            rows.append({
                "file": str(f),
                "label_benar": label_benar,
                "label_prediksi": top["label"],
                "nama_id": nama_indonesia(top["label"]),
                "confidence_pct": round(top["confidence"] * 100, 2),
                "benar": "ya" if is_benar else "tidak",
                "catatan": "",
            })
            print(f"{'BENAR' if is_benar else 'SALAH'} {f.name}: "
                  f"prediksi {nama_indonesia(top['label'])} {top['confidence']*100:.1f}% "
                  f"(benar: {nama_indonesia(label_benar)})")

    akurasi = (benar / total * 100) if total else 0.0

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                           ["file", "label_benar", "label_prediksi", "nama_id",
                            "confidence_pct", "benar", "catatan"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nTotal: {total} foto | Benar: {benar} | Akurasi: {akurasi:.2f}%")
    print(f"CSV disimpan: {out_csv}")
    if salah_detail:
        print("\nFoto salah prediksi (cek cahaya / latar / jarak / posisi daun):")
        for f, b, p, c in salah_detail:
            print(f"  - {f}: benar {nama_indonesia(b)}, prediksi {nama_indonesia(p)} {c*100:.1f}%")

    # Per-kelas
    per_kelas = Counter()
    per_kelas_benar = Counter()
    for r in rows:
        per_kelas[r["label_benar"]] += 1
        if r["benar"] == "ya":
            per_kelas_benar[r["label_benar"]] += 1
    print("\nAkurasi per kelas:")
    for k, v in per_kelas.items():
        print(f"  - {nama_indonesia(k)}: {per_kelas_benar[k]}/{v} "
              f"({per_kelas_benar[k]/v*100:.1f}%)")

    return {"total": total, "benar": benar, "akurasi_pct": round(akurasi, 2),
            "csv": str(out_csv)}
