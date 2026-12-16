# Deteksi Penyakit Daun Jagung Berbasis Computer Vision

Sistem alat bantu untuk mengenali penyakit pada daun jagung dari foto atau kamera real-time, memakai model pretrained tanpa training dari nol, dan dapat berjalan di laptop biasa.

Lokasi fokus: Lampung. Foto disarankan pada umur tanaman sekitar 21-56 HST.

> Sistem ini alat bantu, bukan pengganti penyuluh pertanian. Konfirmasi lapangan tetap diperlukan sebelum perlakuan.

## Penyakit yang dikenali (Tahap 1, model PlantVillage)

Model utama mencakup 4 kelas jagung:

| Label model (Inggris) | Nama Indonesia | Gejala di daun | Perkiraan waktu muncul |
|---|---|---|---|
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | Bercak daun abu-abu | Bercak persegi panjang abu-abu di antara tulang daun | 5-9 minggu |
| Corn_(maize)___Common_rust_ | Karat daun | Bintik kecil cokelat kemerahan seperti serbuk karat | 5-9 minggu |
| Corn_(maize)___Northern_Leaf_Blight | Hawar daun | Bercak panjang berbentuk cerutu, abu-abu kecokelatan | 4-8 minggu |
| Corn_(maize)___healthy | Sehat | Tidak ada gejala penyakit | - |

**Catatan penting tentang Bulai:** Bulai (downy mildew, 10-30 HST, garis kuning pucat sejajar tulang daun, tanaman kerdil) **tidak ada** di kelas PlantVillage. Model Tahap 1 tidak bisa mendeteksi Bulai secara andal. Untuk Bulai dibutuhkan data lokal + fine-tuning (lihat `docs/rencana-kerja.md`).

## Dua tahap

| Tahap | Metode | Output |
|---|---|---|
| 1 | Klasifikasi dengan model pretrained Hugging Face (default: `mesabo/agri-plant-disease-resnet50`, ResNet50, 38 kelas) | Nama penyakit + persentase keyakinan, untuk 1 daun per gambar |
| 1-alt | Klasifikasi dengan ConvNeXt via `timm` (sesuai ringkasan proyek) | Sama seperti Tahap 1, backbone berbeda |
| 2 (opsional) | Deteksi dengan YOLO (Ultralytics, `yolov8n.pt` / `yolo11n.pt`) | Kotak pada daun + label penyakit |

Model ConvNeXt khusus jagung yang ditemukan saat riset: `Luna-Skywalker/corn_dtect` (timm/fastai). Halaman modelnya minim dokumentasi pemuatan, jadi di proyek ini ia dijadikan opsi di `config.yaml`, bukan default. Default yang teruji dokumentasinya adalah model ResNet50 di atas.

## Struktur proyek

```
deteksi-daun-jagung/
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
├── main.py                 # CLI: predict / webcam / evaluate / yolo
├── src/
│   ├── __init__.py
│   ├── config.py           # baca config.yaml + mapping label Indonesia
│   ├── labels.py           # info penyakit, gejala, HST, saran awal
│   ├── model.py            # load model Tahap 1 (transformers / timm)
│   ├── predict.py          # prediksi 1 foto
│   ├── webcam.py           # kamera real-time (OpenCV)
│   ├── evaluate.py         # evaluasi 20-30 foto, hitung akurasi
│   └── yolo_detect.py      # Tahap 2 (YOLO)
├── data/
│   ├── contoh/             # taruh 1-3 foto contoh di sini
│   ├── lapangan/           # foto lapangan 21-56 HST
│   └── uji/                # foto uji, per subfolder = label benar
│       ├── sehat/
│       ├── karat/
│       ├── bercak_abu_abu/
│       └── hawar/
├── models/                 # model yang diunduh manual (opsional)
├── results/                # hasil prediksi + CSV evaluasi
├── docs/
│   └── rencana-kerja.md
└── tests/
    └── test_labels.py
```

## Instalasi

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Butuh Python 3.10+. Di laptop tanpa GPU tetap bisa jalan, tapi lebih lambat. YOLO model besar bisa lambat tanpa GPU.

## Cara pakai

### 1. Prediksi satu foto (Tahap 1)

```bash
python main.py predict --image data/contoh/daun1.jpg
python main.py predict --image data/contoh/daun1.jpg --topk 3
python main.py predict --image data/contoh/daun1.jpg --output results/prediksi.json
```

### 2. Kamera real-time / webcam

```bash
python main.py webcam
python main.py webcam --camera 0 --interval 1.0
```

Tekan `q` untuk keluar, `s` untuk menyimpan frame + hasil ke `results/`.

### 3. Evaluasi 20-30 foto

Susun `data/uji/` per subfolder sesuai label benar, lalu:

```bash
python main.py evaluate --data data/uji --output results/evaluasi.csv
```

Ini untuk foto uji lab yang sudah ada. Untuk foto lapangan Lampung,
pakai jalur terpisah di `data/lapangan/` supaya hasil lab tidak tertimpa —
lihat `docs/panduan-foto-lapangan.md`.

Output: akurasi sederhana, confusion matrix teks, dan daftar foto yang salah prediksi beserta penyebab yang dicatat (cahaya, latar, jarak, posisi daun).

### 4. Dua mode YOLO — Kamera Realtime & Upload Gambar (baru)

Lihat panduan lengkap: `docs/dua-mode-yolo.md`.

**Mode 1 — Kamera realtime YOLO:**

```bash
python main.py yolo-kamera              # jendela OpenCV, q=keluar, s=simpan snapshot
python main.py yolo-kamera --camera 1   # kalau kamera 0 tidak bisa dibuka
```

**Mode 2 — Upload gambar:**

```bash
python main.py yolo-upload --image data/contoh/karat_contoh.jpg
```

Hasil: gambar beranotasi di `results/yolo/<nama>_yolo.jpg` + JSON di `results/yolo/<nama>.json`.
Mode ini juga menjalankan klasifikasi Tahap 1, jadi selalu ada nama penyakit + confidence.

**Web — kedua mode di browser:**

```bash
python main.py app
# buka http://127.0.0.1:5000  ->  /kamera  dan  /upload
```

> ⚠️ `yolov8n.pt` bawaan Ultralytics **bukan** model penyakit jagung, jadi di foto daun
> YOLO bawaan biasanya menemukan 0 kotak — itu normal, bukan error. Untuk deteksi
> penyakit yang benar, ganti `yolo.weights` di `config.yaml` dengan `models/best.pt`
> hasil training. Lihat `docs/dua-mode-yolo.md`.

### 5. Tahap 2 - YOLO (perintah lama, tetap jalan)

```bash
python main.py yolo --image data/contoh/daun1.jpg
python main.py yolo --source 0   # webcam
```

Butuh bobot YOLO yang sudah dilatih untuk penyakit jagung. `yolov8n.pt` bawaan Ultralytics **bukan** model penyakit jagung, jadi file ini hanya kerangka + peringatan. Lihat `src/yolo_detect.py`.

## Konfigurasi

Ubah model, threshold, dan bahasa label di `config.yaml`:

```yaml
model:
  name: "mesabo/agri-plant-disease-resnet50"
  backend: "transformers"   # transformers | timm
  timm_model: "convnext_tiny"
```

## Pengujian (sesuai ringkasan)

- Foto daun jagung diambil langsung di lapangan pada umur tanaman sekitar 21-56 HST.
- Uji minimal 20-30 foto, lalu hitung akurasi sederhana.
- Bandingkan hasil klasifikasi dan deteksi pada foto yang sama (jika Tahap 2 dikerjakan).
- Catat faktor penyebab salah deteksi: cahaya, latar, jarak, dan posisi daun.

## Batasan

- Tahap 1 hanya mengklasifikasi satu daun per gambar, tanpa kotak.
- Hanya mengenali penyakit yang ada pada data latih model.
- Akurasi di kebun bisa lebih rendah daripada angka di kartu model; model belum diuji langsung di lapangan Lampung.
- YOLO bisa lambat di laptop tanpa GPU, terutama model berukuran besar.

## Referensi model

- `mesabo/agri-plant-disease-resnet50` — https://huggingface.co/mesabo/agri-plant-disease-resnet50
- `Luna-Skywalker/corn_dtect` — https://huggingface.co/Luna-Skywalker/corn_dtect
- `joggwr/crop_leaf_diseases_vit` — https://huggingface.co/joggwr/crop_leaf_diseases_vit
