#!/usr/bin/env python3
"""
Deteksi Penyakit Daun Jagung - CLI utama.

Cara API (disarankan, tanpa unduh GB-an):
  python main.py api-fetch --per-kelas 8 --out data/uji
  python main.py api-rows --offset 0 --length 5
  python main.py api-predict --image data/contoh/karat_contoh.jpg

Cara lokal (Tahap 1, model diunduh sekali 91 MB):
  python main.py predict --image data/contoh/daun1.jpg
  python main.py webcam
  python main.py evaluate --data data/uji --output results/evaluasi.csv
  python main.py yolo --image data/contoh/daun1.jpg

Dua mode YOLO (lihat docs/dua-mode-yolo.md):
  python main.py yolo-kamera                 # Mode 1: kamera realtime YOLO
  python main.py yolo-upload --image data/contoh/karat_contoh.jpg   # Mode 2: upload gambar
  python main.py app                         # Web: kedua mode di browser (http://127.0.0.1:5000)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    p = argparse.ArgumentParser(description="Deteksi Penyakit Daun Jagung")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("predict", help="Prediksi 1 foto (Tahap 1)")
    pp.add_argument("--image", required=True)
    pp.add_argument("--topk", type=int, default=None)
    pp.add_argument("--output", default=None)
    pp.add_argument("--config", default=None)

    pw = sub.add_parser("webcam", help="Kamera real-time (Tahap 1)")
    pw.add_argument("--camera", type=int, default=None)
    pw.add_argument("--interval", type=float, default=None)
    pw.add_argument("--config", default=None)

    pe = sub.add_parser("evaluate", help="Evaluasi 20-30 foto di data/uji")
    pe.add_argument("--data", default=None)
    pe.add_argument("--output", default=None)
    pe.add_argument("--config", default=None)

    py = sub.add_parser("yolo", help="Tahap 2 - YOLO (kerangka, lihat peringatan)")
    py.add_argument("--image", default=None)
    py.add_argument("--source", default=None)
    py.add_argument("--weights", default=None)
    py.add_argument("--config", default=None)

    # --- Dua mode YOLO (baru) ---
    pk = sub.add_parser("yolo-kamera", help="Mode 1 - Kamera realtime YOLO (jendela OpenCV, q=keluar, s=simpan)")
    pk.add_argument("--camera", type=int, default=None)
    pk.add_argument("--weights", default=None)
    pk.add_argument("--config", default=None)

    pu = sub.add_parser("yolo-upload", help="Mode 2 - Upload 1 gambar, deteksi YOLO + klasifikasi Tahap 1")
    pu.add_argument("--image", required=True, help="Path gambar yang diunggah, mis. data/contoh/karat_contoh.jpg")
    pu.add_argument("--weights", default=None)
    pu.add_argument("--output", default=None, help="Path gambar beranotasi, default results/yolo/<nama>_yolo.jpg")
    pu.add_argument("--tanpa-klasifikasi", action="store_true", help="Jangan jalankan klasifikasi Tahap 1")
    pu.add_argument("--config", default=None)

    pa_app = sub.add_parser("app", help="Web 2 mode YOLO di browser (upload + kamera), http://127.0.0.1:5000")
    pa_app.add_argument("--port", type=int, default=5000)
    pa_app.add_argument("--host", default="127.0.0.1")

    pa = sub.add_parser("api-fetch", help="Tarik foto uji via Datasets Server API (tanpa GB)")
    pa.add_argument("--per-kelas", type=int, default=8)
    pa.add_argument("--out", default="data/uji")

    pr = sub.add_parser("api-rows", help="Lihat baris dataset via API, tanpa unduh gambar")
    pr.add_argument("--offset", type=int, default=0)
    pr.add_argument("--length", type=int, default=5)

    pap = sub.add_parser("api-predict", help="Prediksi 1 foto via Inference API (butuh HF_TOKEN, lihat src/api_client.py)")
    pap.add_argument("--image", required=True)
    pap.add_argument("--model", default="mesabo/agri-plant-disease-resnet50")
    pap.add_argument("--token", default=None)

    args = p.parse_args()

    if args.cmd == "predict":
        from src.predict import run_predict, cetak
        hasil = run_predict(args.image, topk=args.topk, output=args.output,
                            config_path=args.config)
        cetak(hasil)
    elif args.cmd == "webcam":
        from src.webcam import run_webcam
        run_webcam(camera_index=args.camera, interval_sec=args.interval,
                   config_path=args.config)
    elif args.cmd == "evaluate":
        from src.evaluate import run_evaluate
        run_evaluate(data_dir=args.data, output=args.output, config_path=args.config)
    elif args.cmd == "yolo":
        from src.yolo_detect import run_yolo
        run_yolo(image=args.image, source=args.source, config_path=args.config,
                 weights=args.weights)
    elif args.cmd == "yolo-kamera":
        from src.yolo_modes import run_yolo_kamera
        run_yolo_kamera(camera_index=args.camera, weights=args.weights,
                        config_path=args.config)
    elif args.cmd == "yolo-upload":
        from src.yolo_modes import run_yolo_upload
        run_yolo_upload(args.image, weights=args.weights, output=args.output,
                        config_path=args.config,
                        dengan_klasifikasi=not args.tanpa_klasifikasi)
    elif args.cmd == "app":
        from app import jalankan_app
        jalankan_app(host=args.host, port=args.port)
    elif args.cmd == "api-fetch":
        from src.api_client import fetch_samples
        fetch_samples(per_kelas=args.per_kelas, out=args.out)
    elif args.cmd == "api-rows":
        from src.api_client import get_rows, LABEL_NAMES
        data = get_rows(args.offset, args.length)
        for row in data.get("rows", []):
            lab = LABEL_NAMES[row["row"]["label"]]
            img = row["row"]["image"]
            print(f"row {row['row_idx']}: {lab} — {img['width']}x{img['height']}")
    elif args.cmd == "api-predict":
        from src.api_client import predict_via_api
        hasil = predict_via_api(args.image, model=args.model, token=args.token)
        for h in hasil:
            print(f"{h['label']}: {h['score']*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
