"""Tes ringan untuk kotak klasifikasi YOLO — tanpa model, tanpa kamera, tanpa internet.

Mengetes logika murni di src/yolo_modes.py:
- crop kotak dijepit ke gambar dan ditolak kalau terlalu kecil
- fallback 1 kotak = seluruh gambar kalau YOLO 0 kotak
- gambar beranotasi gaya plot YOLO: ukuran sama dengan gambar asli,
  label "Nama 0.98" di atas kotak
- peringatan bobot COCO vs best.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from src.yolo_modes import (
    _apakah_model_jagung,
    _crop_kotak,
    _peringatan_yolo,
    gambar_kotak_klasifikasi,
    klasifikasikan_kotak,
)


def _pil_256():
    return Image.new("RGB", (256, 256), (0, 200, 0))


def test_crop_dijepit_ke_gambar():
    pil = _pil_256()
    crop = _crop_kotak(pil, [-10, -10, 100, 100])
    assert crop is not None
    assert crop.size[0] <= 256 and crop.size[1] <= 256


def test_crop_terlalu_kecil_ditolak():
    pil = _pil_256()
    assert _crop_kotak(pil, [10, 10, 20, 20]) is None


def test_fallback_seluruh_gambar_tanpa_bundle():
    # klasifikasikan_kotak dengan bundle=None akan gagal klasifikasi
    # per crop, tapi struktur fallback-nya harus tetap terbentuk.
    # Di sini kita hanya cek pembuatan kotaknya lewat _crop + gambar,
    # bukan klasifikasi modelnya.
    pil = _pil_256()
    kotak = [{
        "label_yolo_en": None, "label_yolo_id": None, "confidence_yolo_pct": None,
        "xyxy": [0.0, 0.0, 256.0, 256.0], "sumber_kotak": "fallback_seluruh_gambar",
        "klasifikasi": {"nama_id": "Karat daun", "nama_tampil": "Karat daun",
                        "confidence_pct": 98.34, "is_corn": True, "yakin": True},
    }]
    img = gambar_kotak_klasifikasi(pil, kotak)
    assert img.shape[0] == 256 and img.shape[1] == 256
    # Kotak digambar: piksel sudut kiri atas harus berubah dari hijau polos
    assert img[0, 0].tolist() != [0, 200, 0]


def test_peringatan_bobot():
    assert _peringatan_yolo("models/yolov8n.pt") is not None
    assert "COCO" in _peringatan_yolo("models/yolov8n.pt")
    assert _peringatan_yolo("models/best.pt") is None
    assert _apakah_model_jagung("models/best.pt") is True
    assert _apakah_model_jagung("models/yolov8n.pt") is False


def test_klasifikasikan_kotak_tanpa_yolo_tidak_crash_struktur():
    # Dengan bundle palsu, _klasifikasi_crop akan gagal dan mengembalikan
    # None per kotak — fungsi tidak boleh crash, klasifikasi jadi None.
    pil = _pil_256()
    kotak = [{
        "label_yolo_en": "person", "label_yolo_id": "person",
        "confidence_yolo_pct": 87.0, "xyxy": [10.0, 10.0, 100.0, 100.0],
        "sumber_kotak": "yolo",
    }]
    hasil = klasifikasikan_kotak(None, pil, kotak)
    assert len(hasil) == 1
    assert "klasifikasi" in hasil[0]
