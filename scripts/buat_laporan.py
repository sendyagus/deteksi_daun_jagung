#!/usr/bin/env python3
"""Buat results/laporan-uji.md dari results/evaluasi.csv.

Dipakai setelah evaluasi selesai:
    python scripts/buat_laporan.py
    python scripts/buat_laporan.py --csv results/evaluasi.csv --out results/laporan-uji.md
    # Untuk foto lapangan (jangan timpa hasil lab):
    python scripts/buat_laporan.py --csv results/evaluasi-lapangan.csv \
        --out results/laporan-lapangan.md --sumber data/lapangan

Hanya memakai pustaka standar, jadi bisa jalan tanpa torch/transformers.
Kolom CSV yang dibaca sama dengan yang ditulis src/evaluate.py:
file, label_benar, label_prediksi, nama_id, confidence_pct, benar, catatan.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Label benar (Inggris, dari model) -> nama Indonesia. Sama dengan src/labels.py.
LABEL_BENAR_ID = {
    "Corn_(maize)___healthy": "Sehat",
    "Corn_(maize)___Common_rust_": "Karat daun",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Bercak daun abu-abu",
    "Corn_(maize)___Northern_Leaf_Blight": "Hawar daun",
}


def baca_csv(path_csv: Path) -> list[dict]:
    with open(path_csv, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def buat_laporan(baris: list[dict], sumber: str = "data/uji",
                 csv_nama: str = "results/evaluasi.csv") -> str:
    total = len(baris)
    benar = sum(1 for r in baris if r.get("benar") == "ya")
    akurasi = (benar / total * 100) if total else 0.0
    lapangan = sumber != "data/uji"

    per_kelas: dict[str, list[dict]] = defaultdict(list)
    for r in baris:
        # Kelompokkan berdasarkan label BENAR, bukan prediksi — kalau tidak,
        # foto yang salah prediksi akan mengacaukan akurasi per kelas.
        per_kelas[LABEL_BENAR_ID.get(r.get("label_benar", ""), r.get("label_benar", "?"))].append(r)

    salah = [r for r in baris if r.get("benar") != "ya"]
    # Nama file saja agar laporan mudah dibaca; path lengkap tetap ada di CSV.
    def nama_file(r: dict) -> str:
        return Path(r.get("file", "")).name

    out = []
    out.append("# Laporan Uji — Deteksi Penyakit Daun Jagung (Tahap 1)\n")
    out.append(f"Tanggal: {date.today().isoformat()}\n")
    out.append("Model: `mesabo/agri-plant-disease-resnet50` (ResNet50, 38 kelas, PlantVillage) — "
               "lihat `config.yaml` bila model diganti.\n")
    if lapangan:
        out.append(f"Data uji: {total} foto lapangan dari `{sumber}` "
                   "(Lampung, lihat `docs/panduan-foto-lapangan.md`).\n")
    else:
        out.append(f"Data uji: {total} foto dari `data/uji/`, ditarik via Hugging Face "
                   "Datasets Server API — tanpa unduh dataset GB-an.\n")
    out.append("## Hasil ringkas\n")
    out.append(f"- Total foto: **{total}**")
    out.append(f"- Benar: **{benar}**")
    out.append(f"- Akurasi: **{akurasi:.2f}%**\n")
    out.append("## Akurasi per kelas\n")
    out.append("| Kelas | Benar / Total | Akurasi |")
    out.append("|---|---|---|")
    for kelas in sorted(per_kelas):
        rows = per_kelas[kelas]
        b = sum(1 for r in rows if r.get("benar") == "ya")
        out.append(f"| {kelas} | {b}/{len(rows)} | {b / len(rows) * 100:.1f}% |")
    out.append("")
    out.append("## Foto salah prediksi\n")
    if not salah:
        out.append("Tidak ada — semua foto uji diprediksi benar.\n")
    else:
        out.append("| File | Benar | Prediksi | Keyakinan |")
        out.append("|---|---|---|---|")
        for r in salah:
            out.append(f"| {nama_file(r)} | {r.get('label_benar', '')} | "
                       f"{r.get('nama_id', r.get('label_prediksi', ''))} | "
                       f"{r.get('confidence_pct', '')}% |")
        out.append("")
        out.append(f"Untuk tiap foto di atas, isi kolom `catatan` di `{csv_nama}` "
                   "dengan penyebab yang terlihat: cahaya, latar, jarak, atau posisi daun.\n")
    out.append("## Batasan — baca sebelum memakai angka ini\n")
    if lapangan:
        out.append("- Foto uji ini foto lapangan Lampung (cahaya dan latar tidak terkontrol). "
                   "Bandingkan angkanya dengan `results/laporan-uji.md` (foto lab, 100%) — "
                   "penurunan akurasi di lapangan itu normal dan justru yang mau diukur.")
    else:
        out.append("- Foto uji ini foto lab berlatar polos (PlantVillage). Akurasi di foto "
                   "lapangan Lampung (21–56 HST, cahaya dan latar tidak terkontrol) "
                   "biasanya lebih rendah — itu normal.")
    out.append("- Bulai (downy mildew) **tidak** termasuk kelas model ini, jadi tidak "
               "teruji di sini. Butuh data lokal + fine-tuning.")
    out.append("- Prediksi di bawah threshold 60% di `config.yaml` sebaiknya "
               "dianggap kurang yakin dan difoto ulang, bukan dipakai sebagai diagnosis.")
    out.append("- Sistem ini alat bantu, bukan pengganti penyuluh pertanian.\n")
    out.append("## Berkas terkait\n")
    out.append(f"- `{csv_nama}` — hasil per foto (sumber laporan ini)")
    out.append("- `docs/dataset.md` — asal dataset dan cara API")
    out.append("- `docs/rencana-kerja.md` — langkah berikutnya (foto lapangan, YOLO, laporan akhir)\n")
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description="Buat laporan uji dari CSV evaluasi.")
    p.add_argument("--csv", default=str(ROOT / "results" / "evaluasi.csv"))
    p.add_argument("--out", default=str(ROOT / "results" / "laporan-uji.md"))
    p.add_argument("--sumber", default="data/uji",
                   help="Folder asal foto (data/uji untuk lab, data/lapangan untuk lapangan)")
    args = p.parse_args()

    path_csv = Path(args.csv)
    if not path_csv.exists():
        print(f"CSV belum ada: {path_csv}", file=sys.stderr)
        print("Jalankan dulu: python main.py evaluate --data data/uji "
              "--output results/evaluasi.csv", file=sys.stderr)
        return 1
    baris = baca_csv(path_csv)
    if not baris:
        print(f"CSV kosong: {path_csv}", file=sys.stderr)
        return 1

    path_out = Path(args.out)
    path_out.parent.mkdir(parents=True, exist_ok=True)
    try:
        csv_nama = str(path_csv.relative_to(ROOT))
    except ValueError:
        csv_nama = str(path_csv)
    path_out.write_text(buat_laporan(baris, sumber=args.sumber, csv_nama=csv_nama),
                        encoding="utf-8")
    total = len(baris)
    benar = sum(1 for r in baris if r.get("benar") == "ya")
    print(f"Laporan ditulis: {path_out} ({benar}/{total} benar, "
          f"{benar / total * 100:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
