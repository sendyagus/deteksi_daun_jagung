# Laporan Akhir — Deteksi Penyakit Daun Jagung Berbasis Computer Vision dengan Kamera Real-Time

Tanggal: 9 Desember 2026
Fokus: jagung di Lampung, foto umur 21–56 HST
Status: **Semua pekerjaan yang diizinkan sudah selesai, kecuali uji
webcam (dikecualikan pengguna).** Evaluasi lapangan proksi, training
YOLO `best.pt`, dan pemisah Bulai sudah dikerjakan dan teruji hari ini.
Yang masih butuh pengguna: uji webcam di laptopnya, dan foto lapangan
asli dari kebun Lampung (bukan proksi dataset publik). Detailnya di
bagian "Yang belum selesai".

## 1. Tujuan

Mengenali penyakit daun jagung dari foto atau kamera real-time memakai
model pretrained, tanpa training dari nol, di laptop biasa. Sistem ini
alat bantu, bukan pengganti penyuluh pertanian.

## 2. Metode

### Tahap 1 — Klasifikasi (selesai, teruji)
- Model: `mesabo/agri-plant-disease-resnet50` (ResNet50, 38 kelas, 91 MB),
  via `transformers`, CPU saja. Opsi ConvNeXt via `timm` di `config.yaml`.
- 4 kelas jagung: Sehat, Karat daun, Bercak daun abu-abu, Hawar daun.
- Threshold keyakinan 60%, top-k 3.
- Dataset uji ditarik via API, bukan unduh GB: Hugging Face
  `Project-AgML/corn_maize_leaf_disease` (4.188 gambar total),
  Datasets Server API, hanya 32 foto yang diunduh (473 KB).

### Tahap 2 — YOLO, 2 mode (selesai, termasuk model penyakit `best.pt`)
- Mode 1 Kamera Realtime YOLO: `python main.py yolo-kamera`, web `/kamera`
- Mode 2 Upload Gambar: `python main.py yolo-upload --image <foto>`, web `/upload`
- Web gabungan: `python main.py app` → http://127.0.0.1:5000
- Tiap kotak YOLO di-crop lalu diklasifikasi Tahap 1, jadi tiap kotak
  punya nama penyakit + confidence sendiri. Gaya gambar beranotasi
  mengikuti plot YOLO standar (`Karat daun 0.98`, seperti `bus 0.94`).
- Kalau YOLO 0 kotak, dipakai 1 kotak fallback = seluruh gambar.
- Kotak bukan kelas jagung → `Bukan daun jagung`; confidence jagung
  < 60% → `Tidak yakin`.
- Bobot saat ini `models/best.pt` (6,2 MB), hasil training penyakit
  jagung 9 Des 2026: dataset KeenForgeAI/PlantDoc-corrected, subset
  jagung 314 gambar train / 488 kotak, 3 kelas (karat, bercak abu-abu,
  hawar — tanpa kelas sehat), 15 epoch CPU, imgsz 416, batch 8.
  Validasi: Precision 0,586 / Recall 0,516 / mAP50 0,580 / mAP50-95 0,436;
  split test: mAP50 0,782. Detail: `docs/latihan-yolo.md`,
  `scripts/train_yolo.py`. `models/yolov8n.pt` (COCO bawaan) tetap
  tersimpan dan tidak ditimpa.

## 3. Hasil

### Evaluasi lab Tahap 1 (teruji 9 Des 2026)
| Ukuran | Nilai |
|---|---|
| Total foto | 32 (8 per kelas) |
| Benar | 32 |
| **Akurasi** | **100,00%** |
| Rata-rata confidence | 95,68% |
| Confidence terendah | 78,79% (Bercak abu-abu, tetap benar) |

Per kelas: Sehat 8/8 (99,61%), Karat 8/8 (98,25%), Bercak abu-abu 8/8
(92,50%), Hawar 8/8 (92,37%). Tidak ada foto yang salah prediksi.
Foto contoh karat: Karat daun, 98,34%.
File: `results/evaluasi.csv`, `results/laporan-uji.md`, `results/prediksi_contoh.json`.

### Uji Mode 2 YOLO (teruji 9 Des 2026)
- Sebelum `best.pt` (bobot COCO): foto karat contoh 1 kotak fallback,
  Karat daun 0.98; foto tes bus (COCO) 6 kotak, semuanya `Tidak yakin` /
  `Bukan daun jagung` (confidence 11–57%). Benar — kotak itu bukan daun.
- Setelah `best.pt`: foto karat contoh 2 kotak (label YOLO salah jadi
  hawar 30,43%/27,29%, klasifikasi per kotak benar Karat 86,64% dan
  99,95%); foto lapangan bercak abu-abu 2 kotak YOLO benar
  (68,52%/31,16%), klasifikasi per kotak 92,88%/90,50%.
  Hasil: `results/yolo/karat_contoh_yolo.jpg` + `.json`,
  `results/yolo/plantdoc_gray_1886_yolo.jpg` + `.json`.
- Web: `/`, `/upload`, `/kamera` HTTP 200; POST `/upload` HTTP 200
  berisi hasil Karat daun; `/video_feed` tanpa kamera mengembalikan
  500 dengan pesan jelas.
- Tes unit: 11/11 lolos (`tests/test_labels.py`, `tests/test_yolo_modes.py`,
  `tests/test_bulai.py`).
- Webcam Tahap 1 dan YOLO-kamera: **tidak diuji — dikecualikan pengguna
  9 Des 2026 dan tidak dijalankan dalam putaran penyelesaian ini.**
  Di server ini tidak ada kamera; kodenya gagal dengan pesan jelas
  "Tidak bisa membuka kamera index 0. Coba --camera 1 atau 2."
  dan akan jalan di laptop pengguna.

### Evaluasi lapangan Tahap 1 — proksi, BUKAN Lampung (teruji 9 Des 2026)
- 24 foto lapangan asli (PlantDoc + Mahindinet, 6 per kelas, total 2,4 MB),
  sumber tiap foto di `data/lapangan/SUMBER.md`.
- **Akurasi: 45,83% (11/24)**, confidence rata-rata 55,93%.
  Per kelas: Bercak abu-abu 6/6 (100%, conf 89,7%), Sehat 4/6 (66,7%),
  Hawar 1/6 (16,7%, 4 dari 5 yang salah diprediksi bercak abu-abu),
  Karat 0/6 (0%, semua salah — 4 diprediksi bercak, 2 hawar).
- File: `results/evaluasi-lapangan.csv`, `results/laporan-lapangan.md`.
  Hasil lab tidak berubah.
- Kesimpulan: model PlantVillage gagal menggeneralisasi ke foto lapangan.
  Sebelum dipakai di kebun Lampung, Tahap 1 butuh fine-tuning pada
  foto lapangan. Uji Lampung sesungguhnya tetap butuh foto yang diambil
  sendiri di kebun Lampung.

### Pemisah Bulai (teruji 9 Des 2026)
- Bukan kelas ke-5 Tahap 1, melainkan pemisah biner terpisah:
  backbone ResNet50 dibekukan + kepala LogisticRegression,
  `models/bulai_classifier/bulai_head.npz` (51 KB),
  `src/bulai_predict.py` (contoh: foto bulai test → bulai 0,9843;
  foto karat → bukan_bulai 0,0201).
- Test 120 foto (tidak dipakai training): **akurasi 89,17% (107/120),
  recall Bulai 82,5% (33/40), recall bukan-Bulai 92,5% (74/80)**;
  32 foto lab Tahap 1 semuanya benar bukan-Bulai. Kasus moderat
  (gejala ringan) hanya 60%. Detail + caveat: `docs/bulai.md`,
  hasil: `results/evaluasi-bulai.csv`, `results/evaluasi-bulai.json`.

## 4. Batasan — baca sebelum memakai angka 100%

1. **100% itu BUKAN akurasi lapangan.** 32 foto uji dari distribusi
   yang sama dengan data latih model (PlantVillage/PlantDoc), foto lab
   latar polos, satu daun. Angka ini membuktikan sistem jalan dan
   konsisten, bukan terbukti di kebun. Akurasi lapangan proksi yang
   terukur 9 Des 2026 adalah **45,83% (11/24)** — dan itu pun bukan
   Lampung. Akurasi Lampung sesungguhnya belum diukur.
2. **Bulai bukan kelas Tahap 1, tapi sudah ada pemisah biner terpisah.**
   Bulai (10–30 HST) tidak ada di kelas PlantVillage. Sejak 9 Des 2026 ada
   pemisah biner Bulai vs bukan-Bulai (`models/bulai_classifier/bulai_head.npz`,
   `src/bulai_predict.py`, detail + angka terukur di `docs/bulai.md`):
   test 120 foto akurasi 89,17%, recall Bulai 82,5%. Ini BUKAN kelas ke-5
   Tahap 1 dan BUKAN akurasi lapangan Lampung.
3. **Label kelas YOLO `best.pt` belum bisa diandalkan penuh.**
   `best.pt` sudah terlatih dan teruji (val mAP50 0,580), tapi pada
   foto karat contoh label YOLO-nya salah (hawar, bukan karat) —
   hasil akhir ditopang klasifikasi Tahap 1 per kotak. Bercak
   abu-abu recall val hanya 0,127 (data paling sedikit). Akurasi
   lapangan YOLO belum diukur sistematis (baru 1 foto lapangan).
4. **Sampel kecil.** 32 foto, 8 per kelas — cukup untuk uji jalan-tidaknya
   sistem, belum cukup untuk klaim statistik yang kuat.
5. **Inference API HF tidak tersedia** untuk model-model ini
   (`No Inference Provider available`), jadi prediksi Tahap 1 harus
   lokal (model 91 MB sekali, bukan dataset GB).

## 5. Yang belum selesai (butuh langkah di luar server ini)

| # | Yang belum | Yang dibutuhkan | Perintah / panduan setelah itu |
|---|---|---|---|
| 1 | Evaluasi lapangan **Lampung** (yang sudah dilakukan 9 Des 2026 adalah proksi dataset publik: 24 foto, akurasi 45,83% — lihat `results/laporan-lapangan.md`) | 20–30 foto lapangan asli dari kebun Lampung, 21–56 HST | Taruh di `data/lapangan/`, lalu `python main.py evaluate --data data/lapangan --output results/evaluasi-lapangan.csv`, lalu `python scripts/buat_laporan.py --csv results/evaluasi-lapangan.csv --out results/laporan-lapangan.md --sumber data/lapangan` |
| 2 | Uji webcam di laptop | Laptop + kamera, 1 daun jagung asli — **dikecualikan pengguna 9 Des 2026, tidak dijalankan** | `python main.py webcam` (Tahap 1) dan `python main.py yolo-kamera` (Mode 1), tekan `q` keluar, `s` simpan |
| 3 | Model YOLO penyakit (`best.pt`) — **SELESAI 9 Des 2026**: `models/best.pt` (KeenForgeAI/PlantDoc-corrected, 314 gambar train, 15 epoch CPU), val mAP50 0,580, test mAP50 0,782; `config.yaml` sudah memakai `best.pt`. Yang belum: evaluasi YOLO sistematis di 24 foto lapangan + tambah data bercak (recall val 0,127) | Data/epoch tambahan, paling masuk akal di Colab GPU | `python scripts/train_yolo.py --data data-yolo/data.yaml --epochs 50`, lalu uji ulang Mode 2 di foto yang sama |
| 4 | Bulai sebagai kelas ke-5 Tahap 1 + kelas YOLO + uji lapangan Lampung | Pemisah biner sudah ada sejak 9 Des 2026 (test 89,17%, recall Bulai 82,5% — lihat `docs/bulai.md`); yang belum: integrasi kelas ke-5, kotak YOLO Bulai, dan 20–30 foto lapangan Lampung | `~/venv_hf/bin/python src/bulai_predict.py <foto>` untuk cek Bulai terpisah; integrasi kelas ke-5 lihat `docs/bulai.md` bagian "Yang belum dilakukan" |

## 6. Saran pengembangan

- Fine-tuning Tahap 1 dengan data lokal Lampung (termasuk Bulai).
- Aplikasi HP (model ringan MobileNetV3 / YOLO nano, atau API).
- Grad-CAM untuk menjelaskan area daun mana yang dilihat model.
- Data per varietas, cuaca, dan kelembapan.

## 7. Cara jalan cepat (di laptop)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py predict --image data/contoh/karat_contoh.jpg
python main.py webcam
python main.py yolo-upload --image data/contoh/karat_contoh.jpg
python main.py yolo-kamera
python main.py app   # http://127.0.0.1:5000
```

## 8. File utama

- `main.py`, `app.py`, `config.yaml`, `requirements.txt`
- `src/model.py`, `src/predict.py`, `src/webcam.py`, `src/evaluate.py`,
  `src/yolo_modes.py`, `src/yolo_detect.py`, `src/api_client.py`,
  `src/bulai_predict.py`
- `scripts/buat_laporan.py`, `scripts/train_yolo.py`,
  `scripts/siapkan_data_yolo.py`, `scripts/fetch_bulai.py`,
  `scripts/fetch_bulai_negatif.py`, `scripts/train_bulai.py`
- `docs/dataset.md`, `docs/rencana-kerja.md`, `docs/status.md`,
  `docs/dua-mode-yolo.md`, `docs/panduan-foto-lapangan.md`,
  `docs/latihan-yolo.md`, `docs/bulai.md`,
  `docs/laporan-akhir.md` (file ini)
- `results/evaluasi.csv`, `results/laporan-uji.md`,
  `results/evaluasi-lapangan.csv`, `results/laporan-lapangan.md`,
  `results/evaluasi-bulai.csv`, `results/evaluasi-bulai.json`,
  `results/yolo/karat_contoh_yolo.jpg`, `results/yolo/karat_contoh.json`,
  `results/yolo/plantdoc_gray_1886_yolo.jpg`, `results/yolo/plantdoc_gray_1886.json`
- `data-yolo/` (dataset YOLO + `data.yaml`), `models/best.pt`,
  `models/bulai_classifier/bulai_head.npz`
- `tests/test_labels.py`, `tests/test_yolo_modes.py`, `tests/test_bulai.py`
