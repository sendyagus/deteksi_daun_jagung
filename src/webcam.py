"""Kamera real-time (Tahap 1 + webcam). Dipakai lewat main.py webcam."""
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

from .config import load_config
from .labels import nama_indonesia
from .model import load_model, predict_image


def run_webcam(camera_index: int | None = None, interval_sec: float | None = None,
               config_path: str | None = None) -> None:
    import cv2

    cfg = load_config(config_path)
    cam_idx = camera_index if camera_index is not None else cfg["webcam"]["camera_index"]
    interval = interval_sec if interval_sec is not None else cfg["webcam"]["interval_sec"]
    threshold = cfg["model"].get("confidence_threshold", 0.60)

    bundle = load_model(cfg)
    cap = cv2.VideoCapture(cam_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["webcam"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["webcam"]["height"])

    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera index {cam_idx}. Coba --camera 1 atau 2.")

    print("Webcam jalan. Tekan 'q' untuk keluar, 's' untuk simpan frame + hasil.")
    print(f"Prediksi tiap {interval} detik. Threshold yakin: {threshold*100:.0f}%")

    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    teks = "Arahkan ke daun jagung..."
    warna = (255, 255, 255)
    last = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Gagal membaca frame kamera.")
                break

            now = time.time()
            if now - last >= interval:
                last = now
                # Simpan frame sementara ke memori via PIL (tanpa file)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                tmp = results_dir / "_webcam_tmp.jpg"
                pil.save(tmp)
                try:
                    preds = predict_image(bundle, tmp, topk=1)
                    top = preds[0]
                    nama = nama_indonesia(top["label"])
                    conf = top["confidence"] * 100
                    teks = f"{nama} — {conf:.1f}%"
                    warna = (0, 200, 0) if conf / 100 >= threshold else (0, 165, 255)
                    if conf / 100 < threshold:
                        teks += " (kurang yakin)"
                finally:
                    if tmp.exists():
                        tmp.unlink()
                print(teks)

            cv2.putText(frame, teks, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, warna, 2, cv2.LINE_AA)
            cv2.imshow("Deteksi Penyakit Daun Jagung - tekan q untuk keluar", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out = results_dir / f"webcam_{stamp}.jpg"
                cv2.imwrite(str(out), frame)
                print(f"Disimpan: {out} | {teks}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
