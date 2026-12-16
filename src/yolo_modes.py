"""
Dua mode YOLO untuk proyek ini.

Mode 1 — Kamera realtime YOLO (`yolo-kamera` / web `/kamera`):
    Kamera laptop dibaca frame demi frame, tiap frame dideteksi YOLO,
    kotak + label digambar langsung di frame. Tekan `q` untuk keluar,
    `s` untuk simpan snapshot.

Mode 2 — Upload gambar (`yolo-upload` / web `/upload`):
    Satu file gambar diunggah / dipilih, YOLO mendeteksi kotak di gambar
    itu, hasilnya disimpan sebagai gambar beranotasi + JSON.

KOTAK KLASIFIKASI PER BENDA (baru, 9 Des 2026):
    Setiap kotak YOLO yang terdeteksi di-crop dari gambar asli, lalu
    crop itu diklasifikasi Tahap 1 (ResNet50) — jadi tiap kotak punya
    label penyakit + confidence sendiri, bukan cuma label YOLO-nya.
    Kotak digambar dengan label klasifikasi itu, mis. "Karat daun 98,3%".
    Di gambar beranotasi juga tertulis label YOLO asalnya, supaya jelas
    mana yang dari YOLO dan mana yang dari klasifikasi.

    Kalau YOLO menemukan 0 kotak (normal untuk bobot COCO bawaan di foto
    daun), dipakai 1 kotak fallback = seluruh gambar, lalu seluruh
    gambar itu diklasifikasi. Jadi user selalu melihat 1 kotak
    klasifikasi, bukan gambar kosong tanpa kotak.

PERINGATAN PENTING (berlaku untuk kedua mode):
- `yolov8n.pt` / `yolo11n.pt` bawaan Ultralytics adalah model COCO umum
  (orang, mobil, kursi, dll), BUKAN model penyakit jagung.
  Di foto daun jagung, YOLO bawaan biasanya menemukan 0 kotak — itu
  normal, bukan error. Jangan klaim kotak itu sebagai penyakit.
- Untuk deteksi penyakit yang benar, latih YOLO dengan dataset
  berlabel kotak, simpan `models/best.pt`, lalu isi
  `yolo.weights: "models/best.pt"` di config.yaml.
  Kalau file itu ada, kedua mode otomatis memakainya dan label
  kotaknya diterjemahkan ke Bahasa Indonesia.
- Klasifikasi Tahap 1 hanya mengenal 4 kelas jagung PlantVillage
  (sehat, karat, bercak abu-abu, hawar). Kalau kotak YOLO berisi benda
  lain (mis. orang, mobil), klasifikasinya tetap dipaksakan ke salah
  satu dari 4 kelas itu — itu keterbatasan klasifikasi, bukan bukti
  benda itu sakit. Bulai tetap tidak didukung.
"""
import json
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

from .config import load_config
from .labels import info_label, nama_indonesia

# Warna kotak (BGR, untuk OpenCV) per nama penyakit.
WARNA_KOTAK = {
    "Karat daun": (0, 140, 255),        # oranye
    "Hawar daun": (0, 100, 200),        # cokelat kemerahan
    "Bercak daun abu-abu": (180, 180, 180),  # abu-abu
    "Sehat": (0, 200, 0),               # hijau
    "Bukan daun jagung": (128, 128, 128),    # abu-abu gelap
    "Tidak yakin": (0, 165, 255),        # oranye terang
}
WARNA_DEFAULT = (255, 200, 0)


def _apakah_model_jagung(weights: str) -> bool:
    """True kalau bobot terlihat seperti hasil training sendiri."""
    w = Path(str(weights)).name.lower()
    return w in ("best.pt", "best_jagung.pt") or "jagung" in w or "corn" in w


def _peringatan_yolo(weights: str) -> str | None:
    if _apakah_model_jagung(weights):
        return None
    return (
        f"Bobot YOLO '{weights}' adalah model COCO bawaan, BUKAN model penyakit jagung. "
        "Kotak yang muncul (kalau ada) bukan diagnosis penyakit. "
        "Untuk deteksi penyakit, ganti dengan models/best.pt hasil training. "
        "Nama penyakit + confidence di tiap kotak berasal dari klasifikasi Tahap 1, bukan dari YOLO."
    )


def load_yolo(weights: str):
    """Muat model YOLO. Import ultralytics ditunda supaya `main.py --help` tetap jalan tanpa itu."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError(
            "ultralytics belum terinstal. Jalankan: pip install ultralytics"
        ) from e
    return YOLO(weights)


def _kotak_dari_hasil(model, result) -> list[dict]:
    """Kotak YOLO mentah: label + confidence YOLO saja, belum diklasifikasi."""
    kotak = []
    if result.boxes is None:
        return kotak
    for b in result.boxes:
        cls = int(b.cls[0])
        nama_en = model.names.get(cls, str(cls))
        kotak.append({
            "label_yolo_en": nama_en,
            "label_yolo_id": nama_indonesia(nama_en),
            "confidence_yolo_pct": round(float(b.conf[0]) * 100, 2),
            "xyxy": [round(float(v), 1) for v in b.xyxy[0].tolist()],
            "sumber_kotak": "yolo",
        })
    return kotak


def _klasifikasi_tahap1(image_path: str, config_path=None) -> dict | None:
    """Klasifikasi Tahap 1 untuk gambar yang sama. Kembalikan None kalau gagal."""
    try:
        from .predict import run_predict
        return run_predict(image_path, topk=3, output=None, config_path=config_path)
    except Exception as e:  # jangan gagalkan mode YOLO hanya karena Tahap 1 gagal
        print(f"  (Klasifikasi Tahap 1 gagal, YOLO tetap jalan: {e})")
        return None


def _crop_kotak(pil: Image.Image, xyxy: list, padding_pct: float = 0.05) -> Image.Image | None:
    """Crop gambar PIL pada kotak xyxy, dengan padding kecil, dijepit ke gambar.

    Kembalikan None kalau kotaknya terlalu kecil untuk diklasifikasi.
    """
    w, h = pil.size
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    pad_x = (x2 - x1) * padding_pct
    pad_y = (y2 - y1) * padding_pct
    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(w, int(x2 + pad_x))
    y2 = min(h, int(y2 + pad_y))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None
    return pil.crop((x1, y1, x2, y2))


def _klasifikasi_crop(bundle, crop: Image.Image, topk: int = 3,
                      threshold: float = 0.60) -> dict | None:
    """Klasifikasi Tahap 1 pada satu crop kotak. Kembalikan dict top-1 + top-k.

    Aturan tampil (supaya kotak tidak mengklaim penyakit dari benda lain):
    - prediksi teratas bukan kelas jagung -> "Bukan daun jagung"
    - prediksi jagung tapi confidence < threshold -> "Tidak yakin"
    - selain itu -> nama penyakit jagungnya
    """
    from .model import predict_pil

    try:
        preds = predict_pil(bundle, crop, topk=topk)
    except Exception as e:
        print(f"  (Klasifikasi crop gagal: {e})")
        return None
    if not preds:
        return None
    top = preds[0]
    info = info_label(top["label"])
    # Klasifikasi Tahap 1 hanya mengenal penyakit tanaman. Kalau prediksi
    # teratas BUKAN salah satu dari 4 kelas jagung (mis. Tomato, Orange),
    # artinya crop itu kemungkinan bukan daun jagung — jangan tampilkan
    # sebagai penyakit jagung. Tandai sebagai "Bukan daun jagung".
    from .labels import LABEL_INFO
    is_corn = top["label"] in LABEL_INFO
    conf = round(top["confidence"] * 100, 2)
    if not is_corn:
        nama_tampil = "Bukan daun jagung"
    elif conf / 100 < threshold:
        nama_tampil = "Tidak yakin"
    else:
        nama_tampil = info["nama_id"]
    return {
        "label_en": top["label"],
        "nama_id": info["nama_id"],
        "nama_tampil": nama_tampil,
        "is_corn": is_corn,
        "yakin": conf / 100 >= threshold,
        "confidence_pct": conf,
        "gejala": info["gejala"],
        "waktu": info["waktu"],
        "topk": [
            {"nama_id": info_label(p["label"])["nama_id"],
             "label_en": p["label"],
             "confidence_pct": round(p["confidence"] * 100, 2)}
            for p in preds
        ],
    }


def klasifikasikan_kotak(bundle, pil: Image.Image, kotak: list[dict],
                         threshold: float = 0.60) -> list[dict]:
    """Isi tiap kotak dengan klasifikasi Tahap 1 dari crop-nya.

    Kalau `kotak` kosong, buat 1 kotak fallback = seluruh gambar.
    Mengembalikan list kotak yang sama, ditambah kunci `klasifikasi`
    (dict di atas, atau None kalau crop gagal).
    """
    if not kotak:
        w, h = pil.size
        kotak = [{
            "label_yolo_en": None,
            "label_yolo_id": None,
            "confidence_yolo_pct": None,
            "xyxy": [0.0, 0.0, float(w), float(h)],
            "sumber_kotak": "fallback_seluruh_gambar",
        }]
    for k in kotak:
        crop = _crop_kotak(pil, k["xyxy"])
        k["klasifikasi"] = _klasifikasi_crop(bundle, crop, threshold=threshold) if crop is not None else None
    return kotak


def gambar_kotak_klasifikasi(pil: Image.Image, kotak: list[dict]):
    """Gambar kotak + label klasifikasi di atas gambar PIL, gaya plot YOLO
    (seperti contoh yang diunggah user: `bus 0.94`, `person 0.87`).

    Gaya itu, per kotak:
    - Kotak tebal, warna mengikuti penyakit klasifikasi.
    - Label 1 baris di ujung atas kotak, teks putih tebal di atas blok
      warna yang sama dengan kotaknya, format: "Nama 0.98"
      (nama penyakit + confidence desimal 2 angka, seperti contoh).
      Mis. "Karat daun 0.98", "Tidak yakin 0.21", "Bukan daun jagung 0.57".
    - Kalau kotak terlalu dekat dengan tepi atas gambar, label digambar
      di dalam kotak (bukan di luar), supaya tidak terpotong.
    - Kalau label terlalu lebar sampai tepi kanan, label digeser ke kiri
      supaya tetap terbaca (contoh aslinya malah terpotong di tepi).
    Info YOLO asal (label + confidence YOLO) tidak digambar di gambar —
    itu ada di JSON `results/yolo/<nama>.json` dan tabel web — supaya
    gambarnya tetap bersih 1 label per kotak, seperti contoh.

    Kembalikan array BGR (OpenCV) siap disimpan dengan cv2.imwrite.
    """
    import cv2
    import numpy as np

    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    h_img, w_img = img.shape[:2]
    # Skala mengikuti ukuran gambar, seperti plot YOLO: gambar kecil
    # (daun 256 px) pakai font 0.6, gambar besar (bus ~800 px) pakai ~0.85.
    skala = max(0.6, min(0.85, max(w_img, h_img) / 900.0))
    tebal_kotak = 3 if max(w_img, h_img) >= 500 else 2
    tebal_teks = 2
    for k in kotak:
        x1, y1, x2, y2 = [int(v) for v in k["xyxy"]]
        x1 = max(0, min(x1, w_img - 1))
        y1 = max(0, min(y1, h_img - 1))
        x2 = max(0, min(x2, w_img - 1))
        y2 = max(0, min(y2, h_img - 1))
        klas = k.get("klasifikasi") or {}
        nama = (klas.get("nama_tampil") or klas.get("nama_id") or "Tidak yakin")[:30]
        conf = klas.get("confidence_pct")
        # Format contoh: "bus 0.94" -> "Karat daun 0.98"
        label = f"{nama} {conf / 100:.2f}" if conf is not None else nama
        warna = WARNA_KOTAK.get(nama, WARNA_DEFAULT)
        cv2.rectangle(img, (x1, y1), (x2, y2), warna, tebal_kotak)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal_teks)
        pad = 6
        tinggi_label = th + pad * 2
        # Label di atas kotak, seperti contoh; kalau tidak muat di atas,
        # taruh di dalam kotak.
        if y1 - tinggi_label >= 0:
            y0_label, y1_label = y1 - tinggi_label, y1
        else:
            y0_label, y1_label = y1, y1 + tinggi_label
        # Geser ke kiri kalau label melewati tepi kanan gambar.
        x0_label = min(x1, max(0, w_img - tw - pad * 2))
        cv2.rectangle(img, (x0_label, y0_label),
                      (x0_label + tw + pad * 2, y1_label), warna, -1)
        cv2.putText(img, label, (x0_label + pad, y1_label - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, skala, (255, 255, 255),
                    tebal_teks, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Mode 2 — Upload gambar
# ---------------------------------------------------------------------------
def run_yolo_upload(image: str, weights: str | None = None, output: str | None = None,
                    config_path: str | None = None,
                    dengan_klasifikasi: bool = True) -> dict:
    """Deteksi YOLO pada satu gambar yang diunggah/dipilih, lalu tiap kotak
    diklasifikasi Tahap 1 (kotak klasifikasi per benda).

    Mengembalikan dict dan menyimpan:
      - gambar beranotasi ke results/yolo/<nama>_yolo.jpg (atau --output)
      - JSON ke results/yolo/<nama>.json
    """
    cfg = load_config(config_path)
    w = weights or cfg["yolo"]["weights"]
    conf = cfg["yolo"]["conf"]
    imgsz = cfg["yolo"]["imgsz"]
    src = Path(image)
    if not src.exists():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image}")

    peringatan = _peringatan_yolo(w)
    if peringatan:
        print(f"PERINGATAN: {peringatan}")

    model = load_yolo(w)
    results = model.predict(source=str(src), conf=conf, imgsz=imgsz, verbose=False)
    r = results[0]
    kotak = _kotak_dari_hasil(model, r)

    pil = Image.open(src).convert("RGB")
    bundle = None
    if dengan_klasifikasi:
        from .model import load_model
        print("Memuat model Tahap 1 untuk klasifikasi per kotak...")
        bundle = load_model(cfg)
        kotak = klasifikasikan_kotak(bundle, pil, kotak,
                                 threshold=cfg["model"].get("confidence_threshold", 0.60))
    else:
        for k in kotak:
            k["klasifikasi"] = None

    out_dir = Path(cfg["paths"]["results"]) / "yolo"
    out_dir.mkdir(parents=True, exist_ok=True)
    if output:
        anotasi = Path(output)
        anotasi.parent.mkdir(parents=True, exist_ok=True)
    else:
        anotasi = out_dir / f"{src.stem}_yolo.jpg"

    # Gambar beranotasi dengan kotak klasifikasi (bukan plot() bawaan YOLO)
    import cv2
    cv2.imwrite(str(anotasi), gambar_kotak_klasifikasi(pil, kotak))

    klasifikasi = _klasifikasi_tahap1(str(src), config_path) if dengan_klasifikasi else None

    hasil = {
        "mode": "yolo-upload",
        "image": str(src),
        "gambar_beranotasi": str(anotasi),
        "weights": str(w),
        "model_jagung": _apakah_model_jagung(w),
        "peringatan_yolo": peringatan,
        "jumlah_kotak": len(kotak),
        "kotak": kotak,
        "klasifikasi_tahap1": klasifikasi,
    }
    json_path = out_dir / f"{src.stem}.json"
    json_path.write_text(json.dumps(hasil, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nGambar: {src}")
    print(f"Bobot YOLO: {w}  |  Kotak: {len(kotak)}")
    for i, k in enumerate(kotak, 1):
        klas = k.get("klasifikasi") or {}
        nama_tampil = klas.get("nama_tampil") or klas.get("nama_id", "?")
        yolo_txt = (f"YOLO: {k.get('label_yolo_id')} {k.get('confidence_yolo_pct')}%"
                    if k.get("label_yolo_id") else "YOLO: - (fallback seluruh gambar)")
        print(f"  Kotak {i}: {nama_tampil} {klas.get('confidence_pct', '?')}%  |  "
              f"{yolo_txt}  |  box={k['xyxy']}")
    if klasifikasi and klasifikasi.get("prediksi_utama"):
        u = klasifikasi["prediksi_utama"]
        print(f"Klasifikasi seluruh gambar (Tahap 1): {u['nama_id']} — {u['confidence_pct']}%")
    print(f"Gambar beranotasi: {anotasi}")
    print(f"JSON: {json_path}")
    return hasil


# ---------------------------------------------------------------------------
# Mode 1 — Kamera realtime YOLO (dengan klasifikasi per kotak, dibatasi)
# ---------------------------------------------------------------------------
def run_yolo_kamera(camera_index: int | None = None, weights: str | None = None,
                    config_path: str | None = None) -> None:
    """Kamera realtime YOLO, jendela OpenCV. `q` keluar, `s` simpan snapshot.

    Tiap kotak YOLO diklasifikasi Tahap 1, tapi dibatasi: klasifikasi
    hanya diulang tiap 1 detik pada kotak terbesar, hasilnya dipakai
    sampai klasifikasi berikutnya (supaya video tetap lancar di CPU).
    """
    import cv2

    cfg = load_config(config_path)
    w = weights or cfg["yolo"]["weights"]
    cam_idx = camera_index if camera_index is not None else cfg["yolo"].get(
        "camera_index", cfg["webcam"]["camera_index"])

    peringatan = _peringatan_yolo(w)
    if peringatan:
        print(f"PERINGATAN: {peringatan}")

    model = load_yolo(w)
    from .model import load_model
    print("Memuat model Tahap 1 untuk klasifikasi per kotak...")
    bundle = load_model(cfg)

    cap = cv2.VideoCapture(cam_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["webcam"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["webcam"]["height"])
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera index {cam_idx}. Coba --camera 1 atau 2.")

    out_dir = Path(cfg["paths"]["results"]) / "yolo"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Mode 1 — Kamera realtime YOLO + klasifikasi per kotak jalan.")
    print("Tekan 'q' untuk keluar, 's' untuk simpan snapshot ke results/yolo/.")
    print(f"Bobot: {w} | conf: {cfg['yolo']['conf']} | imgsz: {cfg['yolo']['imgsz']}")
    print("Klasifikasi per kotak diulang tiap 1 detik pada kotak terbesar (supaya CPU tidak berat).")
    if peringatan:
        print("Ingat: kotak dari bobot COCO bawaan BUKAN diagnosis penyakit jagung.")

    teks_klasifikasi = ""
    terakhir_klasifikasi = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Gagal membaca frame kamera.")
                break
            results = model.predict(source=frame, conf=cfg["yolo"]["conf"],
                                    imgsz=cfg["yolo"]["imgsz"], verbose=False)
            kotak = _kotak_dari_hasil(model, results[0])

            now = time.time()
            if now - terakhir_klasifikasi >= 1.0:
                terakhir_klasifikasi = now
                pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                kotak_klas = klasifikasikan_kotak(bundle, pil, kotak,
                                          threshold=cfg["model"].get("confidence_threshold", 0.60))
                # Simpan hasil klasifikasi ke kotak yang sedang digambar
                kotak = kotak_klas
                terbesar = max(kotak_klas,
                               key=lambda k: (k["xyxy"][2] - k["xyxy"][0]) * (k["xyxy"][3] - k["xyxy"][1]))
                klas = terbesar.get("klasifikasi") or {}
                nama_tampil = klas.get("nama_tampil") or klas.get("nama_id", "?")
                teks_klasifikasi = (f"{nama_tampil} {klas.get('confidence_pct', '?')}%"
                                    if klas else "")

            anotasi = gambar_kotak_klasifikasi(
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), kotak)
            cv2.putText(anotasi, f"{teks_klasifikasi} | q=keluar s=simpan",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Mode 1 - Kamera Realtime YOLO + Klasifikasi (tekan q untuk keluar)", anotasi)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out = out_dir / f"yolo_kamera_{stamp}.jpg"
                cv2.imwrite(str(out), anotasi)
                print(f"Snapshot disimpan: {out} | {teks_klasifikasi}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def gen_frame_kamera(camera_index: int = 0, weights: str | None = None,
                     config_path: str | None = None):
    """Generator MJPEG untuk web `/video_feed`: frame YOLO sebagai JPEG bytes.

    Dipakai app.py. Berhenti saat kamera gagal dibuka.
    Klasifikasi per kotak dibatasi tiap 1,5 detik pada kotak terbesar,
    supaya stream tetap lancar.
    """
    import cv2

    cfg = load_config(config_path)
    w = weights or cfg["yolo"]["weights"]
    model = load_yolo(w)
    from .model import load_model
    bundle = load_model(cfg)
    cam_idx = camera_index if camera_index is not None else cfg["yolo"].get(
        "camera_index", cfg["webcam"]["camera_index"])
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera index {camera_index}.")
    terakhir_klasifikasi = 0.0
    kotak_terakhir: list[dict] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = model.predict(source=frame, conf=cfg["yolo"]["conf"],
                                    imgsz=cfg["yolo"]["imgsz"], verbose=False)
            kotak = _kotak_dari_hasil(model, results[0])
            now = time.time()
            if now - terakhir_klasifikasi >= 1.5:
                terakhir_klasifikasi = now
                pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                kotak_terakhir = klasifikasikan_kotak(bundle, pil, kotak,
                                              threshold=cfg["model"].get("confidence_threshold", 0.60))
            else:
                # Di antara klasifikasi, pakai kotak YOLO terbaru dengan
                # label klasifikasi terakhir (berdasarkan urutan kotak)
                for i, k in enumerate(kotak):
                    if i < len(kotak_terakhir):
                        k["klasifikasi"] = kotak_terakhir[i].get("klasifikasi")
                kotak_terakhir = kotak
            anotasi = gambar_kotak_klasifikasi(
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), kotak_terakhir)
            ok, buf = cv2.imencode(".jpg", anotasi)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Mode 1 versi browser: kamera dibuka browser (getUserMedia, minta izin),
# frame dikirim ke server untuk dideteksi, kotak dikembalikan sebagai JSON
# dan digambar browser di atas video. Dipakai app.py POST /api/frame.
# ---------------------------------------------------------------------------
import threading

_cache_frame = {"model": None, "bundle": None, "cfg": None}
_kunci_frame = threading.Lock()

# Warna kotak versi RGB (untuk canvas browser), mengikuti WARNA_KOTAK.
WARNA_KOTAK_RGB = {
    "Karat daun": "#ff8c00",
    "Hawar daun": "#c86400",
    "Bercak daun abu-abu": "#b4b4b4",
    "Sehat": "#00c800",
    "Bukan daun jagung": "#808080",
    "Tidak yakin": "#ffa500",
}


def _muat_model_frame(config_path: str | None = None):
    if _cache_frame["model"] is None:
        cfg = load_config(config_path)
        _cache_frame["cfg"] = cfg
        _cache_frame["model"] = load_yolo(cfg["yolo"]["weights"])
        from .model import load_model
        _cache_frame["bundle"] = load_model(cfg)
    return _cache_frame["cfg"], _cache_frame["model"], _cache_frame["bundle"]


def deteksi_frame(pil: Image.Image, config_path: str | None = None) -> dict:
    """Deteksi YOLO + klasifikasi per kotak pada 1 frame dari browser.

    Mengembalikan dict siap-JSON: kotak dengan koordinat ternormalisasi
    0..1 (relatif terhadap ukuran frame), label tampil, confidence
    desimal, dan warna kotak. Model dimuat sekali lalu di-cache.
    """
    with _kunci_frame:
        cfg, model, bundle = _muat_model_frame(config_path)
        results = model.predict(source=pil, conf=cfg["yolo"]["conf"],
                                imgsz=cfg["yolo"]["imgsz"], verbose=False)
        kotak = _kotak_dari_hasil(model, results[0])
        kotak = klasifikasikan_kotak(
            bundle, pil, kotak,
            threshold=cfg["model"].get("confidence_threshold", 0.60))
    w, h = pil.size
    hasil = []
    for k in kotak:
        kl = k.get("klasifikasi") or {}
        nama = kl.get("nama_tampil", "Tidak yakin")
        x1, y1, x2, y2 = k["xyxy"]
        hasil.append({
            "x1": round(x1 / w, 4), "y1": round(y1 / h, 4),
            "x2": round(x2 / w, 4), "y2": round(y2 / h, 4),
            "label": nama,
            "confidence": round(kl.get("confidence_pct", 0) / 100, 2),
            "warna": WARNA_KOTAK_RGB.get(nama, "#ffc800"),
            "label_yolo": k.get("label_yolo_id"),
            "confidence_yolo": (round(k["confidence_yolo_pct"] / 100, 2)
                                if k.get("confidence_yolo_pct") is not None else None),
            "sumber_kotak": k.get("sumber_kotak"),
        })
    return {"kotak": hasil, "lebar": w, "tinggi": h}
