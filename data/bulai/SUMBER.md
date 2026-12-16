# SUMBER — Data Bulai (Downy Mildew) untuk Pemisah Biner

## Dataset sumber

- **Nama:** Downy_Mildew_Corn_Thermal_and_RGB_Images
- **Pemilik:** shunshun2001 (Hugging Face Datasets)
- **URL:** https://huggingface.co/datasets/shunshun2001/Downy_Mildew_Corn_Thermal_and_RGB_Images
- **Akses:** Datasets Server API (`https://datasets-server.huggingface.co/rows`),
  config `default`, split `train`, 2.287 baris. Hanya foto yang dipilih yang
  diunduh (480 foto, ~50 MB) — BUKAN zip utuh 940 MB (RGB) / 2,1 GB (thermal).
- **Lisensi:** tidak dinyatakan di halaman dataset (field license kosong).
  Dipakai untuk riset internal proyek ini; bukan untuk distribusi ulang.
- **Kartu dataset:** tidak ada (no dataset card). Tidak ada publikasi yang
  dirujuk dari halaman dataset.
- **Diambil:** 9 Desember 2026, via `scripts/fetch_bulai.py` (seed 42).

## Sifat label — BACA DULU, ini penting

Label asli dataset ini **bukan** "bulai vs sehat". Labelnya adalah **tingkat
ketahanan genotipe jagung terhadap bulai** (12 label, duplikat karena beda
kapitalisasi folder):

| Label HF (id) | Jumlah | Modalitas |
|---|---|---|
| HIGHLY RESISTANT (0) | 221 | RGB |
| HIGHLY SUSCEPTIBLE (1) | 199 | RGB |
| Highly Resistant (2) | 223 | thermal (FLIR) |
| Highly Susceptible (3) | 182 | thermal (FLIR) |
| MODERATELY RESISTANT (4) | 175 | RGB |
| MODERATELY SUSCEPTIBLE (5) | 157 | RGB |
| Moderately Resistant (6) | 259 | thermal (FLIR) |
| Moderately Susceptible (7) | 206 | thermal (FLIR) |
| RESISTANT (8) | 215 | RGB |
| Resistant (9) | 156 | thermal (FLIR) |
| SUSCEPTIBLE (10) | 128 | RGB |
| Susceptible (11) | 166 | thermal (FLIR) |

Dua temuan dari pemeriksaan isi (bukan dari kartu dataset):

1. **Campuran RGB + thermal.** Folder berlabel HURUF BESAR berisi foto RGB
   (baris 0–1094); folder berlabel Title Case berisi citra thermal FLIR
   (baris 1095–2286, ada overlay suhu "35.5°C" dan logo FLIR). Keduanya
   tercampur dalam satu split `train` tanpa penanda modalitas.
   -> **Hanya foto RGB yang dipakai.** Foto thermal tidak relevan untuk
   model kamera RGB dan akan menjadi jalan pintas (shortcut) yang menipu.
2. **Label = ketahanan genotipe, bukan diagnosis per foto.** Pemetaan ke
   kelas biner di bawah ini adalah interpretasi yang didokumentasikan, dan
   **diverifikasi visual** pada sampel tiap kelompok (lihat bawah): foto
   genotipe susceptible menampakkan klorosis sejajar tulang daun — gejala
   khas bulai (Peronosclerospora spp., antara lain P. maydis / P. sorghi) —
   sedangkan foto genotipe resistant tampak hijau tanpa gejala.

## Pemetaan ke kelas biner (yang dipakai training)

| Kelas biner | Label sumber (RGB saja) | Jumlah total | Dipakai |
|---|---|---|---|
| `bulai` | HIGHLY SUSCEPTIBLE (1) + SUSCEPTIBLE (10) | 199 + 128 = 327 | train 150, val 30, test 40 |
| `bukan_bulai` | HIGHLY RESISTANT (0) + RESISTANT (8) | 221 + 215 = 436 | train 150, val 30, test 40 |
| (zona abu-abu, uji saja) | MODERATELY SUSCEPTIBLE (5) -> `bulai_ringan` | 157 | test_moderat 20 |
| (zona abu-abu, uji saja) | MODERATELY RESISTANT (4) -> `bukan_bulai` | 175 | test_moderat 20 |

Kelas MODERATE **tidak dipakai training** karena gejalanya ringan/ambigu
(verifikasi visual: MODERATELY SUSCEPTIBLE menampakkan garis klorosis samar;
MODERATELY RESISTANT tampak sehat). Keduanya hanya jadi uji zona-abu-abu
dan hasilnya dilaporkan terpisah dari akurasi utama.

## Verifikasi visual (9 Des 2026, sampel diperiksa langsung)

- row 0 (HIGHLY RESISTANT): daun jagung hijau, latar hitam, RGB.
- row 221 (HIGHLY SUSCEPTIBLE): garis klorosis kuning-hijau sejajar tulang
  daun, jelas — gejala khas bulai.
- row 500 (MODERATELY RESISTANT): hijau, tanpa gejala.
- row 600 (MODERATELY SUSCEPTIBLE): garis klorosis samar.
- row 1318 (Highly Susceptible): citra thermal FLIR (palsu-warna, ada suhu).
- row 1500 (Moderately Resistant): citra thermal FLIR.
- row 1095 (Highly Resistant): thermal 480x640 — batas RGB/thermal ada di
  antara baris 1094 dan 1095.

## Ketertelusuran tiap foto

`manifest.csv` di folder ini mencatat tiap foto: split, kelas biner,
label sumber, `row_idx` di dataset HF, URL bertanda tangan yang dipakai
saat unduh, nama file lokal, dan sha256. Contoh baris pertama tercantum di
file tersebut; total 480 baris (440 train/val/test + 40 test_moderat).

## Sumber lain yang diperiksa dan TIDAK dipakai

- **Project-AgML/corn_maize_leaf_disease** (dipakai Tahap 1, 4.188 foto):
  kelasnya Blight / Common_Rust / Gray_Leaf_Spot / Healthy — tidak ada Bulai.
- **PlantVillage / PlantDoc / Kaggle "Corn or Maize Leaf Disease Dataset"**
  (Smaranjit Ghose, 4.188 foto): kelas yang sama, tanpa Bulai.
- **muAtarist/maize_foliar_diseases** (998 foto): CommonRust, CornLeafBlight,
  GreyLeafSpot, NoFoliarSymptoms, PhaeosphaeriaLeafSpot, UnidentifiedDisease
  — tanpa Bulai.
- **PLOS ONE 2026, G et al., "AI-Driven detection ... of maize downy
  mildew"** (doi:10.1371/journal.pone.0343517): dataset 6.252 foto
  (3.100 sehat + 3.152 terinfeksi) dengan label sehat vs bulai yang ideal,
  TETAPI data availability statement-nya menyatakan semua data sudah ada di
  dalam naskah — foto mentahnya **tidak dibagikan**. Tidak bisa diunduh.
- **AlvaroVasquezAI/Maize_Leaf_Diseases, Spitblaze/...,
  InriaXagriscienceFM/...**: kelas-kelas jagung standar tanpa Bulai.

## Keterbatasan yang harus diingat

- Foto-foto ini berlatar hitam (daun difoto di atas latar gelap), bukan foto
  lapangan ala kadarnya di Lampung. Akurasi di sini BUKAN akurasi lapangan.
- Label "bulai" diturunkan dari ketahanan genotipe + verifikasi visual gejala,
  bukan dari diagnosis patologis per foto (mis. PCR/mikroskop).
- Train/test diambil acak dari blok baris yang sama; ada kemungkinan foto
  dari tanaman yang sama muncul di kedua sisi (tidak bisa dipastikan dari
  metadata). Karena itu hasil test di sini adalah estimasi optimistis.
- Model yang dihasilkan adalah **pemisah biner Bulai vs bukan-Bulai**, bukan
  kelas ke-5 Tahap 1. Integrasi sebagai kelas ke-5 butuh data latih keempat
  kelas lain yang sebanding + evaluasi gabungan — belum dilakukan.
