# Bulai — Pemisah Biner (Bulai vs bukan-Bulai)

Status 9 Desember 2026: **Bulai sudah bisa dicek sebagai pemisah biner terpisah,
BUKAN sebagai kelas ke-5 Tahap 1.** Tahap 1 (`mesabo/agri-plant-disease-resnet50`,
4 kelas) tidak berubah. YOLO `best.pt` juga tidak berubah (tidak ada kelas Bulai).

## Ringkasan hasil terukur

Evaluasi pada foto yang TIDAK dipakai training (threshold 0,8, dipilih di val):

| Kelompok uji | n | Hasil |
|---|---:|---|
| Test utama (bulai + bukan-bulai) | 120 | akurasi **89,17%** (107/120) |
| — Bulai saja (recall) | 40 | **82,5%** (33/40 terdeteksi) |
| — Bukan-Bulai RGB saja | 40 | 87,5% (35/40) |
| — Bukan-Bulai AgML saja (karat/hawar/bercak/sehat gaya lab) | 40 | 97,5% (39/40) |
| Foto lab Tahap 1 (`data/uji`, 32 foto) | 32 | **100%** benar bukan-Bulai |
| Zona abu-abu / moderat | 40 | 60,0% (gejala ringan memang sulit) |
| Val (pemilih threshold + C) | 76 | akurasi 93,4%, balanced acc 92,8% |

File hasil: `results/evaluasi-bulai.csv` (prediksi per foto) dan
`results/evaluasi-bulai.json` (ringkasan). Jangan percaya angka di atas tanpa
membuka kedua file itu.

### Catatan jujur

- **Putaran 1 GAGAL pada foto lab** (uji Tahap 1 hanya 40,6%: 19/32 foto
  sehat/karat/hawar/bercak diprediksi "bulai"). Penyebab: kelas negatif
  putaran 1 hanya berisi daun resistant berlatar hitam, jadi model belajar
  sebagian dari latar/gaya foto, bukan gejala. Putaran 2 memperbaikinya
  dengan menambah negatif AgML (penyakit lain + gaya foto lab) — uji Tahap 1
  jadi 32/32. Kegagalan putaran 1 sengaja dicatat di sini supaya tidak
  terulang.
- **Train 100% tapi test 89%.** Dengan fitur 2048-dim dan ~418 foto latih,
  kepala logistik menghafal train. Val/test tetap bertahan, tapi angka test
  lebih bisa dipercaya daripada train.
- **Kelemahan utama: recall Bulai 82,5%.** 7 dari 40 foto bulai test
  terlewat (diprediksi bukan-Bulai). Gejala bulai ringan/samar adalah
  penyebabnya — terlihat juga di zona moderat yang hanya 60%.
- **Bukan akurasi lapangan Lampung.** Semua foto uji berlatar hitam atau
  gaya lab PlantVillage/AgML. Foto lapangan Lampung yang sebenarnya
  (pencahayaan, latar tanah/tanaman lain) belum diuji.
- Label "bulai" diturunkan dari tingkat ketahanan genotipe + verifikasi
  visual gejala (bukan diagnosis patologis per foto). Lihat
  `data/bulai/SUMBER.md`.

## Metode (yang dipilih dan kenapa)

**Pemisah biner, bukan kelas ke-5.** Alasan: data Bulai yang didapat hanya
punya 2 kelompok yang bisa dipertanggungjawabkan (susceptible vs resistant),
sementara kelas ke-5 butuh latih ulang Tahap 1 dengan data keempat kelas
lain yang sebanding + evaluasi gabungan — belum tersedia dalam batas
waktu/RAM tugas ini. Pemisah biner menjawab pertanyaan yang paling
dibutuhkan di lapangan: "apakah ini bulai atau bukan?"

**Kepala logistik di atas backbone beku, bukan fine-tuning ujung-ke-ujung.**
Backbone ResNet50 Tahap 1 dibekukan, diambil fitur pooler 2048-dim, lalu
dilatif LogisticRegression (C=0,5, class_weight='balanced', dipilih
grid-search C di val). Alasan: CPU tanpa GPU + RAM ~8 GB; fine-tuning
penuh ResNet50 boros dan tidak perlu untuk pemisah biner dengan ~400 foto.

## Data

Sumber: `shunshun2001/Downy_Mildew_Corn_Thermal_and_RGB_Images`
(Hugging Face). Detail lengkap + sumber lain yang diperiksa dan ditolak ada
di `data/bulai/SUMBER.md`. Ringkasnya:

- Hanya foto **RGB** yang dipakai (baris 0–1094). Foto **thermal** FLIR
  (baris 1095–2286) dibuang — tidak relevan untuk kamera RGB.
- `bulai` = HIGHLY SUSCEPTIBLE + SUSCEPTIBLE (gejala klorosis sejajar
  tulang daun, terverifikasi visual). `bukan_bulai` = HIGHLY RESISTANT +
  RESISTANT (daun hijau tanpa gejala).
- Kelas MODERATE tidak dipakai training (gejala ambigu); 20+20 foto dipakai
  sebagai uji zona abu-abu saja.
- Negatif tambahan putaran 2: 124 foto AgML segar
  (`Project-AgML/corn_maize_leaf_disease`, baris berbeda dari `data/uji`).

Jumlah foto (seed 42/43, manifest di `data/bulai/manifest.csv` dan
`data/bulai/manifest_agml.csv`):

| Split | Bulai | Bukan-Bulai (RGB) | Bukan-Bulai (AgML) | Moderat |
|---|---:|---:|---:|---:|
| train | 200 | 150 | 68 | — |
| val | 30 | 30 | 16 | — |
| test | 40 | 40 | 40 | 20 + 20 |
| **total** | **270** | **220** | **124** | **40** |

Total foto di `data/bulai/`: 654 (+ 32 foto `data/uji` sebagai uji tambahan).

## File

- Model: `models/bulai_classifier/bulai_head.npz` (bobot kepala logistik +
  scaler + threshold 0,8 + nama backbone). Backbone-nya tetap model Tahap 1
  dari cache Hugging Face, bukan file baru.
- Prediksi: `src/bulai_predict.py` (tidak mengubah `src/model.py` / Tahap 1).
- Latih ulang: `scripts/train_bulai.py` (ekstraksi fitur + latih kepala).
- Ambil data: `scripts/fetch_bulai.py`, `scripts/fetch_bulai_negatif.py`.
- Dokumen ini + `data/bulai/SUMBER.md`.

## Cara pakai

```bash
# satu foto (keluaran JSON: prediksi + prob_bulai + threshold)
~/venv_hf/bin/python src/bulai_predict.py data/bulai/test/bulai/row1012.jpg
# {"file": "...", "prediksi": "bulai", "prob_bulai": 0.9843, "threshold": 0.8}

# satu folder (semua .jpg/.png di dalamnya, rekursif)
~/venv_hf/bin/python src/bulai_predict.py data/lapangan/ --threshold 0.5
```

Aturan baca hasil: `prob_bulai >= threshold` (default 0,8) berarti "bulai".
Di bawah threshold berarti "bukan_bulai" — BUKAN berarti "sehat"; bisa jadi
karat/hawar/bercak/daun lain. Untuk menentukan penyakitnya, lanjutkan ke
Tahap 1 (`main.py predict`).

## Yang belum dilakukan

- Integrasi sebagai kelas ke-5 Tahap 1 (butuh latih ulang + evaluasi gabungan).
- Kelas Bulai di YOLO `best.pt` (butuh data berkotak).
- Uji foto lapangan Lampung yang sebenarnya (20–30 foto, lihat
  `docs/panduan-foto-lapangan.md`). Sampai itu dilakukan, jangan klaim
  akurasi lapangan.
- Perbaikan recall Bulai (82,5%) — kandidat: tambah foto bulai gejala
  ringan ke train, atau threshold lebih rendah dengan mengorbankan
  false-positive (dipilih di val, bukan di test).
