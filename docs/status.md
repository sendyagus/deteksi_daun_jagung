# Status Proyek — 9 Des 2026 (FINAL, diperbarui setelah 3 pekerjaan terakhir)

Dibangun berdasarkan riset 8-9 Des 2026 (lihat docs/dataset.md).
Laporan akhir: `docs/laporan-akhir.md`.

## Kesimpulan: semua pekerjaan yang diizinkan sudah selesai, kecuali uji webcam

Pada 9 Des 2026 pengguna mengizinkan semua pekerjaan tersisa **kecuali
uji webcam**. Ketiga pekerjaan itu sudah dikerjakan dan teruji hari ini
(lihat bawah). Yang masih butuh pengguna: uji webcam di laptopnya
sendiri, dan foto lapangan asli dari kebun Lampung (evaluasi lapangan
di bawah ini memakai dataset publik sebagai proksi, bukan Lampung).

## Yang sudah selesai

- [x] Struktur proyek lengkap di `deteksi-daun-jagung/`
- [x] Tahap 1: klasifikasi lokal (`src/model.py`, `src/predict.py`, `src/webcam.py`)
  - Default: `mesabo/agri-plant-disease-resnet50` (ResNet50, 38 kelas, 91 MB)
  - Alternatif ConvNeXt via `timm` di `config.yaml`
- [x] Dataset via API, tanpa unduh GB (`src/api_client.py`)
  - Dataset: `Project-AgML/corn_maize_leaf_disease`, 4.188 gambar total
  - **32 foto uji sudah ditarik via API ke `data/uji/` pada 9 Des 2026**
  - Per kelas 8 foto: sehat 8, karat 8, bercak_abu_abu 8, hawar 8
  - Total: **473,1 KB (0,46 MB)** — bukan GB
  - 4 foto contoh disalin ke `data/contoh/`: sehat, karat, hawar, bercak
- [x] Tahap 2: YOLO (`src/yolo_detect.py`, `src/yolo_modes.py`) — awalnya
  kerangka dengan bobot COCO bawaan; sejak 9 Des 2026 sudah ada
  `models/best.pt` hasil training penyakit jagung (lihat bawah)
- [x] Evaluasi: `src/evaluate.py` + `main.py evaluate`
- [x] `main.py` sekarang punya perintah API: `api-fetch`, `api-rows`, `api-predict`

## Yang sudah selesai (update: 3 pekerjaan terakhir, 9 Des 2026)

- [x] Evaluasi lapangan (proksi, BUKAN Lampung): 24 foto lapangan asli
  (PlantDoc + Mahindinet, 6 per kelas), **akurasi 45,83% (11/24)**,
  confidence rata-rata 55,93%. Per kelas: Bercak abu-abu 6/6, Sehat 4/6,
  Hawar 1/6, Karat 0/6. Sumber tiap foto di `data/lapangan/SUMBER.md`,
  hasil di `results/evaluasi-lapangan.csv` dan `results/laporan-lapangan.md`.
  Hasil lab tidak berubah (md5 `results/evaluasi.csv` tetap
  `d09602894fb0dd5dd598d0be4c35adfd`). Ini membuktikan model PlantVillage
  gagal menggeneralisasi ke foto lapangan — sebelum dipakai di kebun,
  Tahap 1 butuh fine-tuning pada foto lapangan.
- [x] Model YOLO penyakit `best.pt`: dataset KeenForgeAI/PlantDoc-corrected,
  subset jagung 314 gambar train / 488 kotak, 15 epoch CPU (~16 menit),
  imgsz 416, batch 8. `models/best.pt` (6,2 MB), `config.yaml` kini
  `yolo.weights: "models/best.pt"`. Validasi: Precision 0,586 / Recall
  0,516 / **mAP50 0,580** / mAP50-95 0,436; split test: mAP50 0,782.
  Uji `yolo-upload`: foto karat 2 kotak (label YOLO salah jadi hawar,
  klasifikasi per kotak benar Karat 86,64% dan 99,95%); foto lapangan
  bercak 2 kotak YOLO benar (68,52%/31,16%), klasifikasi per kotak
  92,88%/90,50%. Dokumentasi: `docs/latihan-yolo.md`. Caveat: label kelas
  YOLO sendiri belum bisa diandalkan penuh; bercak recall val hanya 0,127.
- [x] Bulai — sebagai pemisah biner terpisah (BUKAN kelas ke-5 Tahap 1):
  dataset `shunshun2001/Downy_Mildew_Corn_Thermal_and_RGB_Images` (foto
  RGB saja, 654 foto, 53 MB), backbone ResNet50 dibekukan + kepala
  LogisticRegression. Model: `models/bulai_classifier/bulai_head.npz`
  (51 KB). Test 120 foto (tidak dipakai training): **akurasi 89,17%
  (107/120), recall Bulai 82,5% (33/40), recall bukan-Bulai 92,5%
  (74/80)**; 32 foto lab Tahap 1 semuanya benar bukan-Bulai. Kasus
  moderat (gejala ringan) hanya 60%. Cara pakai:
  `python src/bulai_predict.py <foto>`. Dokumentasi: `docs/bulai.md`,
  tes unit `tests/test_bulai.py` 3/3 lolos. Belum: integrasi kelas ke-5,
  kelas Bulai di YOLO, uji foto lapangan Lampung.
- [x] Laporan akhir: `docs/laporan-akhir.md` (tujuan, metode, hasil, batasan, yang belum, saran)
- [x] Tes unit 11/11 lolos: `tests/test_labels.py` (3) + `tests/test_yolo_modes.py` (5) + `tests/test_bulai.py` (3)
  - Mode 1 Kamera Realtime YOLO: `python main.py yolo-kamera` (CLI) atau web `/kamera`
  - Mode 2 Upload Gambar: `python main.py yolo-upload --image <foto>` (CLI) atau web `/upload`
  - Web gabungan: `python main.py app` → http://127.0.0.1:5000
  - Mode 2 teruji 9 Des 2026 pada `data/contoh/karat_contoh.jpg`: Kotak YOLO 0 (normal, bobot COCO bawaan),
    klasifikasi Tahap 1 Karat daun 98,34%; hasil di `results/yolo/karat_contoh_yolo.jpg` + `.json`
    (sebelum `best.pt` ada). Setelah `best.pt` dilatih, Mode 2 diuji ulang:
    foto karat 2 kotak (klasifikasi per kotak Karat 86,64% dan 99,95%),
    foto lapangan bercak 2 kotak (klasifikasi per kotak 92,88%/90,50%).
  - Mode 1 tidak bisa diuji di server ini (tidak ada kamera) — kodenya gagal dengan pesan jelas
    "Tidak bisa membuka kamera index 0", dan akan jalan di laptop pengguna.
    **Uji webcam dikecualikan pengguna pada 9 Des 2026 dan tidak dijalankan
    dalam putaran penyelesaian ini.**
    Bobot YOLO kini `models/best.pt` (6,2 MB, hasil training penyakit jagung);
    `models/yolov8n.pt` (COCO bawaan) tetap tersimpan dan tidak ditimpa.
- [x] Evaluasi lokal 32 foto dengan model ResNet50: **32/32 benar, akurasi 100,00%, rata-rata confidence 95,68%**
  - Hasil: `results/evaluasi.csv`, `results/laporan-uji.md`, `results/prediksi_contoh.json`
  - Foto contoh karat: Karat daun, 98,34%
  - **Peringatan: ini BUKAN akurasi lapangan.** Foto uji dari distribusi yang sama dengan data latih model (PlantVillage/PlantDoc), foto lab latar polos. Uji lapangan Lampung masih harus dilakukan.
  - Catatan: Inference API HF dicoba 9 Des 2026 dan **tidak tersedia** untuk model-model ini
    (`No Inference Provider available for model mesabo/...`), jadi prediksi Tahap 1
    harus lokal. Itu tetap ringan: model 91 MB sekali, bukan dataset GB.
  - Perbaikan teknis saat evaluasi: `src/model.py` ditambah fallback preprocessing manual karena `AutoImageProcessor` gagal di transformers 5.27.0 untuk model ini.

## Yang masih butuh pengguna

- [ ] Foto lapangan ASLI dari kebun Lampung (20-30 foto, 21-56 HST).
  Evaluasi lapangan yang sudah dilakukan memakai dataset publik
  (PlantDoc + Mahindinet) sebagai proksi — hasilnya 45,83% dan itu
  BUKAN akurasi Lampung. Foto Lampung asli tetap dibutuhkan untuk
  mengukur dan menaikkan akurasi di kebun sendiri. Panduan:
  `docs/panduan-foto-lapangan.md`; taruh di `data/lapangan/`, lalu
  `python main.py evaluate --data data/lapangan --output results/evaluasi-lapangan.csv`.
- [ ] Uji webcam di laptop pengguna — **dikecualikan pengguna pada
  9 Des 2026, tidak dijalankan dalam putaran ini.** Perintahnya:
  `python main.py webcam` (Tahap 1) dan `python main.py yolo-kamera`
  (Mode 1), tekan `q` keluar, `s` simpan.
- [ ] Bulai sebagai kelas ke-5 Tahap 1 + kelas YOLO — pemisah biner
  sudah ada dan teruji (89,17%), tapi belum terintegrasi ke Tahap 1
  atau ke `best.pt`. Lihat `docs/bulai.md` bagian "Yang belum dilakukan".
- [ ] Perbaikan lanjutan (opsional): tambah epoch/data bercak abu-abu
  untuk YOLO (recall val bercak hanya 0,127) — paling masuk akal di
  Colab GPU; evaluasi YOLO sistematis di 24 foto `data/lapangan/`.

## Cara jalan cepat (di laptop)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Data sudah ada di data/uji/ (32 foto, 0,46 MB)
# Kalau mau tarik ulang via API:
python main.py api-fetch --per-kelas 8 --out data/uji

# Prediksi 1 foto (lokal):
python main.py predict --image data/contoh/karat_contoh.jpg

# Evaluasi 32 foto:
python main.py evaluate --data data/uji --output results/evaluasi.csv

# Webcam:
python main.py webcam
```
