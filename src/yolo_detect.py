"""
Tahap 2 - Deteksi dengan YOLO (Ultralytics).

File ini dipertahankan untuk kompatibilitas (`main.py yolo` lama).
Logika dua mode yang baru ada di `src/yolo_modes.py`:
  - Mode 1: kamera realtime YOLO  -> `run_yolo_kamera()` / `main.py yolo-kamera`
  - Mode 2: upload gambar        -> `run_yolo_upload()`  / `main.py yolo-upload`

PENTING:
- `yolov8n.pt` / `yolo11n.pt` bawaan Ultralytics adalah model COCO umum
  (orang, mobil, dll), BUKAN model penyakit jagung.
- Jangan klaim hasil YOLO bawaan sebagai deteksi penyakit.
- Untuk Tahap 2 yang benar, latih YOLO dengan dataset penyakit jagung
  berlabel kotak, lalu ganti `yolo.weights` di config.yaml dengan
  `models/best.pt` hasil training.
"""
from .yolo_modes import run_yolo_kamera, run_yolo_upload


def run_yolo(image: str | None = None, source=None, config_path: str | None = None,
             weights: str | None = None):
    """Kompatibilitas lama: `yolo --image` = Mode 2, `yolo --source 0` = Mode 1."""
    if image is not None:
        return run_yolo_upload(image, weights=weights, config_path=config_path)
    if source is not None:
        try:
            cam = int(source)
        except (TypeError, ValueError):
            cam = None
        if cam is not None:
            return run_yolo_kamera(camera_index=cam, weights=weights, config_path=config_path)
        # source berupa path file/video -> perlakukan sebagai gambar
        return run_yolo_upload(str(source), weights=weights, config_path=config_path)
    raise ValueError("Isi --image <file> atau --source <0 untuk kamera / path>")


__all__ = ["run_yolo", "run_yolo_kamera", "run_yolo_upload"]
