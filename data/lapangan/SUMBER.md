# SUMBER.md — Asal Foto Lapangan (data/lapangan/)

Diperbarui: 2026-12-09. Total **24 foto** (6 per kelas). Setiap foto diunduh
SATU PER SATU via Hugging Face Datasets Server API (`/rows` + URL gambar),
bukan unduh dataset utuh. Label diambil dari label dataset sumber per baris
(kolom `label` / `row_idx` di bawah) — bukan ditebak dari tampilan.
Semua 24 foto diperiksa visual sebelum evaluasi (contact sheet per kelas).

## Sumber

### 1. PlantDoc — 18 foto (bercak_abu_abu, hawar, karat)

- Dataset: `Project-AgML/plant_doc_classification`
- URL: https://huggingface.co/datasets/Project-AgML/plant_doc_classification
- Asal: PlantDoc (Singh et al. 2020, CoDS-COMAD) — foto daun di kondisi nyata
  (latar kebun, cahaya alami, bukan studio PlantVillage). Lisensi: CC BY 4.0
  (cermin geraldmc/plantdoc-full).
- Kelas PlantDoc -> folder: `Corn Gray leaf spot` -> `bercak_abu_abu`,
  `Corn leaf blight` -> `hawar`, `Corn rust leaf` -> `karat`.
- Peringatan jujur: PlantDoc dikumpulkan dari internet (web-scraped), jadi labelnya
  bisa mengandung noise. Dua foto awal yang meragukan sudah diganti sebelum evaluasi:
  `plantdoc_gray_1926.jpg` (lesi tampak seperti karat) dan `plantdoc_gray_1936.jpg`
  (latar polos, bukan lapangan) diganti `plantdoc_gray_1940.jpg` dan
  `plantdoc_gray_1948.jpg` (keduanya bercak abu-abu khas, latar kebun).
  Satu foto karat (`plantdoc_rust_2015.jpg`) berlatar gelap polos tapi daunnya jelas
  berkarat berat; tetap dipakai karena label PlantDoc + gejala visual cocok.

### 2. Mahindinet / AgML Maize — 6 foto (sehat)

- Dataset: `InriaXagriscienceFM/maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi`
- URL: https://huggingface.co/datasets/InriaXagriscienceFM/maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi
- Asal: foto tanaman jagung sehat di kebun (label `Healthy Maize`), bagian dari
  koleksi AgML/InriaX AgML. Catatan: foto-foto ini memotret TANAMAN UTUH di kebun
  (bukan close-up satu daun seperti PlantVillage), jadi uji ini lebih berat daripada
  foto lab — itu disengaja sebagai uji lapangan yang jujur.
- PlantDoc TIDAK punya kelas jagung sehat, jadi kelas sehat diambil dari dataset ini.
  Sumber sehat lain yang DITOLAK setelah diperiksa: `Prachi1234/corn-leaf-disease`,
  `Spitblaze/Corn_or_Maize_Leaf_Disease_Dataset`, `Lindll/maize-leaf-disease`,
  `AlvaroVasquezAI/Maize_Leaf_Diseases` (semua turunan PlantVillage/lab, 256x256 atau
  daun di atas meja lab); `surfiniaburger/maize-leaf-health-dataset` (label
  `maize_healthy`-nya berisi foto tongkol jagung di pasar, bukan daun);
  `InriaXagriscienceFM/maize_corn_planthead_healthy_and_pathogen_affected_classific`
  (daun sehatnya difoto di atas kertas polos, bukan in-situ — ditolak sebagai foto
  lapangan). Foto lab di `data/uji/` TIDAK dipakai ulang.

## Daftar foto (file — dataset — split — row_idx — label sumber)

| File | Dataset | row_idx | Label sumber | Ukuran |
|---|---|---|---|---|
| `plantdoc_gray_1886.jpg` | plant_doc_classification | 1886 | Corn Gray leaf spot (label 7) | 640x480, 51 KB |
| `plantdoc_gray_1896.jpg` | plant_doc_classification | 1896 | Corn Gray leaf spot (label 7) | 1024x681, 103 KB |
| `plantdoc_gray_1906.jpg` | plant_doc_classification | 1906 | Corn Gray leaf spot (label 7) | 420x378, 28 KB |
| `plantdoc_gray_1916.jpg` | plant_doc_classification | 1916 | Corn Gray leaf spot (label 7) | 300x225, 14 KB |
| `plantdoc_gray_1940.jpg` | plant_doc_classification | 1940 | Corn Gray leaf spot (label 7) | 700x394, 37 KB |
| `plantdoc_gray_1948.jpg` | plant_doc_classification | 1948 | Corn Gray leaf spot (label 7) | 432x324, 26 KB |
| `plantdoc_blight_391.jpg` | plant_doc_classification | 391 | Corn leaf blight (label 8) | 675x1200, 88 KB |
| `plantdoc_blight_420.jpg` | plant_doc_classification | 420 | Corn leaf blight (label 8) | 800x532, 75 KB |
| `plantdoc_blight_450.jpg` | plant_doc_classification | 450 | Corn leaf blight (label 8) | 606x404, 58 KB |
| `plantdoc_blight_480.jpg` | plant_doc_classification | 480 | Corn leaf blight (label 8) | 751x1001, 114 KB |
| `plantdoc_blight_510.jpg` | plant_doc_classification | 510 | Corn leaf blight (label 8) | 1200x1600, 310 KB |
| `plantdoc_blight_540.jpg` | plant_doc_classification | 540 | Corn leaf blight (label 8) | 770x534, 48 KB |
| `plantdoc_rust_1954.jpg` | plant_doc_classification | 1954 | Corn rust leaf (label 9) | 300x200, 7 KB |
| `plantdoc_rust_1975.jpg` | plant_doc_classification | 1975 | Corn rust leaf (label 9) | 320x388, 27 KB |
| `plantdoc_rust_1995.jpg` | plant_doc_classification | 1995 | Corn rust leaf (label 9) | 672x832, 128 KB |
| `plantdoc_rust_2015.jpg` | plant_doc_classification | 2015 | Corn rust leaf (label 9) | 2048x1152, 301 KB |
| `plantdoc_rust_2035.jpg` | plant_doc_classification | 2035 | Corn rust leaf (label 9) | 750x350, 42 KB |
| `plantdoc_rust_2055.jpg` | plant_doc_classification | 2055 | Corn rust leaf (label 9) | 390x280, 18 KB |
| `mahindinet_healthy_219.jpg` | maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi | 219 | Healthy Maize (label 1) | 224x224, 9 KB |
| `mahindinet_healthy_319.jpg` | maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi | 319 | Healthy Maize (label 1) | 224x224, 13 KB |
| `mahindinet_healthy_419.jpg` | maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi | 419 | Healthy Maize (label 1) | 224x224, 8 KB |
| `mahindinet_healthy_519.jpg` | maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi | 519 | Healthy Maize (label 1) | 224x224, 8 KB |
| `mahindinet_healthy_619.jpg` | maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi | 619 | Healthy Maize (label 1) | 224x224, 8 KB |
| `mahindinet_healthy_931.jpg` | maize_corn_mahindinet_maize_leaf_pest_and_disease_d_classifi | 931 | Healthy Maize (label 1) | 3056x3056, 768 KB |

## Yang TIDAK ada

- `bulai/` tetap kosong: Bulai tidak didukung Tahap 1 dan tidak ada foto lapangan
  Bulai yang andal dari sumber di atas. Foto Bulai TIDAK masuk hitungan akurasi.
- Foto-foto ini BUKAN dari Lampung (PlantDoc: berbagai sumber internet; Mahindinet:
  koleksi AgML). Evaluasi lapangan Lampung yang sesungguhnya tetap butuh 20-30 foto
  yang diambil sendiri di kebun Lampung — lihat `docs/panduan-foto-lapangan.md`.
  Hasil di `results/laporan-lapangan.md` adalah uji lapangan PROKSI (dataset lapangan
  publik), bukan uji Lampung.

