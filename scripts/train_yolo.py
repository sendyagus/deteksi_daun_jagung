#!/usr/bin/env python3
"""
Persiapan training YOLO Tahap 2 (penyakit jagung, berlabel kotak).

Skrip ini TIDAK melatih apa-apa sendiri tanpa data — training YOLO
yang benar butuh dataset berlabel kotak (bounding box), dan itu belum
ada di proyek ini. Yang dilakukan skrip ini:

Update 2026-12-09: data SUDAH ada di data-yolo/ (subset jagung
PlantDoc-corrected, 3 kelas: karat, bercak_abu_abu, hawar; disiapkan
scripts/siapkan_data_yolo.py, lihat docs/latihan-yolo.md). Training
15 epoch di CPU sudah berhasil dan models/best.pt sudah terisi.

  1. Cek prasyarat: ultralytics terinstal, data.yaml ada, GPU/CPU.
  2. Kalau data belum ada, berhenti dengan instruksi jelas cara
     mendapatkan dataset (bukan klaim sudah terlatih).
  3. Kalau data sudah ada, latih YOLO nano, salin best.pt ke models/,
     dan ubah config.yaml yolo.weights ke models/best.pt.

Cara pakai di Google Colab (disarankan, GPU gratis):
    1. Upload folder proyek ini ke Colab, atau clone dari git.
    2. Siapkan dataset berlabel kotak, mis. Corn Leaf Infection
       Dataset di Kaggle (4.225 gambar, label kotak penyakit jagung).
       Format YOLO: folder data-yolo/ dengan train/images, train/labels,
       val/images, val/labels, plus data.yaml:
         train: data-yolo/train/images
         val: data-yolo/val/images
         nc: 4
         names: [sehat, karat, bercak_abu_abu, hawar]
       (Bulai tidak ada di dataset itu; kalau mau Bulai, label sendiri
       dari foto lapangan Lampung di data/lapangan/bulai/.)
    3. Jalankan:
         python scripts/train_yolo.py --data data-yolo/data.yaml --epochs 50
    4. Setelah selesai, best.pt ada di models/best.pt. Uji:
         python main.py yolo-upload --image data/contoh/karat_contoh.jpg
         python main.py yolo-kamera

Di laptop tanpa GPU, training akan sangat lambat — pakai Colab.
Jangan pakai yolov8n.pt bawaan dan mengklaim itu deteksi penyakit:
itu model COCO, bukan penyakit jagung.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    p = argparse.ArgumentParser(description="Training YOLO Tahap 2 (butuh data berlabel kotak)")
    p.add_argument("--data", required=True, help="Path data.yaml YOLO, mis. data-yolo/data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="Model awal, default yolov8n.pt (nano)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=0,
                   help="Dataloader workers; 0 = hemat RAM (wajib di CPU RAM kecil)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="models", help="Folder tujuan best.pt")
    args = p.parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"Data tidak ditemukan: {data_yaml}")
        print()
        print("Training YOLO butuh dataset berlabel kotak (bounding box).")
        print("Langkah yang benar:")
        print("  1. Unduh Corn Leaf Infection Dataset di Kaggle, atau label")
        print("     foto lapangan sendiri dengan LabelImg / Roboflow.")
        print("  2. Susun format YOLO (train/images, train/labels,")
        print("     val/images, val/labels) + data.yaml seperti di docstring")
        print("     skrip ini.")
        print("  3. Jalankan lagi: python scripts/train_yolo.py --data <data.yaml>")
        print()
        print("Sampai data itu ada, JANGAN klaim YOLO di proyek ini sudah")
        print("bisa mendeteksi penyakit jagung. Bobot saat ini (yolov8n.pt)")
        print("adalah model COCO bawaan.")
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics belum terinstal. Jalankan: pip install ultralytics")
        return 2

    print(f"Training YOLO: model={args.model} data={data_yaml} epochs={args.epochs} "
          f"imgsz={args.imgsz} batch={args.batch} workers={args.workers} device={args.device}")
    model = YOLO(args.model)
    hasil = model.train(data=str(data_yaml), epochs=args.epochs,
                        imgsz=args.imgsz, batch=args.batch,
                        workers=args.workers, device=args.device)
    best = Path(hasil.save_dir) / "weights" / "best.pt"
    if not best.exists():
        print(f"Training selesai tapi best.pt tidak ditemukan di {best}")
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tujuan = out_dir / "best.pt"
    shutil.copy2(best, tujuan)
    print(f"best.pt disalin ke {tujuan}")

    # Ubah config.yaml supaya kedua mode YOLO memakai best.pt
    cfg_path = Path("config.yaml")
    if cfg_path.exists():
        teks = cfg_path.read_text(encoding="utf-8")
        if 'weights: "models/yolov8n.pt"' in teks:
            teks = teks.replace('weights: "models/yolov8n.pt"', 'weights: "models/best.pt"')
            cfg_path.write_text(teks, encoding="utf-8")
            print('config.yaml diubah: yolo.weights -> "models/best.pt"')
        else:
            print("Ubah manual di config.yaml: yolo.weights: \"models/best.pt\"")
    print("Uji: python main.py yolo-upload --image data/contoh/karat_contoh.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
