# Latihan YOLO Tahap 2 — 9 Des 2026

Training YOLO pertama yang benar-benar berlabel penyakit jagung (bukan
lagi bobot COCO `yolov8n.pt`). Semua angka di bawah diukur dari file
hasil yang ada, bukan klaim.

## Dataset

**KeenForgeAI/PlantDoc-corrected** — https://huggingface.co/datasets/KeenForgeAI/PlantDoc-corrected
- Versi PlantDoc yang dibersihkan (lisensi CC BY 4.0): 2.565 gambar,
  29 kelas, 8.887 kotak; sudah berformat YOLO TXT + CSV per split
  (`train` 2.096 / `val` 233 / `test` 236 gambar).
- Yang dipakai di proyek ini hanya **subset jagung** (3 kelas penyakit;
  tidak ada kelas "daun jagung sehat" di dataset ini — daun sehat =
  tidak ada deteksi, ditangani klasifikasi Tahap 1 per kotak):

  | Kelas YOLO | Asal PlantDoc | Train | Val | Test |
  |---|---|---|---|---|
  | 0 `karat` | Corn Rust Leaf | 95 gambar / 105 kotak | 10 / 11 | 10 / 10 |
  | 1 `bercak_abu_abu` | Corn Gray Leaf Spot | 52 / 59 | 9 / 13 | 4 / 4 |
  | 2 `hawar` | Corn Leaf Blight | 167 / 324 | 12 / 33 | 12 / 12 |
  | **Total** | | **314 / 488** | **31 / 57** | **26 / 26** |

- Total unduhan subset: 124 MB (371 gambar). File: `data-yolo/`
  (`train|val|test` / `images` + `labels`) dan `data-yolo/data.yaml`
  (`nc: 3`, `names: [karat, bercak_abu_abu, hawar]`).
- Label YOLO dibuat dari CSV resmi repo (koordinat piksel
  xmin/ymin/xmax/ymax + width/height -> format YOLO ternormalisasi).
  Verifikasi: 6 label acak (3 train + 3 val) **cocok persis** dengan
  file label upstream setelah pemetaan ulang id kelas.
  Skrip penyiap: `scripts/siapkan_data_yolo.py`.
  File sumber (CSV + data.yaml upstream): `data-yolo-src/`.

### Kenapa bukan dataset lain

- **Corn Leaf Infection Dataset (Kaggle, Acharya)** — butuh akun/API
  Kaggle (tidak tersedia di mesin ini), 4.225 gambar resolusi
  3456×4608 (ukuran GB-an), dan labelnya hanya biner
  sehat/terinfeksi (bukan per penyakit). Tidak dipakai.
- **Roboflow Universe** (mis. `daunjagung/corn-diseases`, kelas
  Corn Rust / Grey Leaf Spot / Leaf Blight) — halaman diblokir
  Cloudflare untuk curl dan unduhan butuh API key Roboflow.
  Tidak dipakai.
- **InriaXagriscienceFM/maize_corn_corn_leaf_disease_detection** (HF)
  — klasifikasi saja (1 label per gambar, tanpa kotak), 1,7 GB.
  Tidak dipakai.

## Training

Perintah (dijalankan dari root proyek):

```bash
python scripts/train_yolo.py --data data-yolo/data.yaml \
  --model models/yolov8n.pt --epochs 15 --imgsz 416 \
  --batch 8 --workers 0 --device cpu
```

- Model awal: `models/yolov8n.pt` (COCO, tidak ditimpa).
- `workers=0` wajib di mesin ini (RAM sempat tinggal ~115–500 MB
  available selama training; 4 CPU, tanpa GPU).
- Dependensi yang sempat kurang di venv dan diinstal
  (`pip install --timeout 300 --retries 10 ...`):
  `pyparsing`, `fonttools`, `kiwisolver`, `cycler`, `contourpy`
  (untuk matplotlib), `polars`, `ultralytics-thop` (untuk ultralytics).
  Torch tidak diinstal ulang.
- Durasi: 15 epoch dalam **0,269 jam (~16 menit)**, ~65 detik/epoch.
- Log lengkap: `runs/detect/train/results.csv`
  (+ `runs/detect/train/weights/best.pt` dan `last.pt`).
- `scripts/train_yolo.py` juga ditambah opsi `--workers` dan
  `--device` (default `workers=0`, `device=cpu`).

## Hasil training (validasi, split `val`: 31 gambar, 57 instance)

Validasi akhir `models/best.pt` (angka resmi yang dilaporkan):

| Kelas | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | **0,586** | **0,516** | **0,580** | **0,436** |
| karat | 0,762 | 0,877 | 0,923 | 0,764 |
| bercak_abu_abu | 0,608 | 0,127 | 0,453 | 0,330 |
| hawar | 0,388 | 0,545 | 0,364 | 0,214 |

Catatan: epoch 10 sempat mencapai mAP50 0,621 (lihat
`runs/detect/train/results.csv`), tapi validasi akhir `best.pt`
yang tersimpan mengukur 0,580 — angka 0,580 itulah yang dipakai.
`bercak_abu_abu` paling lemah (recall val hanya 0,127): wajar,
kelas ini hanya punya 52 gambar train.

### Cek tambahan — split `test` (26 gambar, 26 instance, tidak pernah dipakai training/val)

| Kelas | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | **0,587** | **0,867** | **0,782** | **0,677** |
| karat | 0,634 | 1,000 | 0,942 | 0,812 |
| bercak_abu_abu | 0,574 | 0,684 | 0,664 | 0,570 |
| hawar | 0,555 | 0,917 | 0,741 | 0,650 |

## Bobot hasil

- `models/best.pt` — **6.473.258 byte (~6,2 MB)**, disalin otomatis
  oleh `scripts/train_yolo.py` dari `runs/detect/train/weights/best.pt`.
- `config.yaml` sudah diubah: `yolo.weights: "models/best.pt"`.
- `models/yolov8n.pt` (6.549.796 byte) **tidak ditimpa**.
- Kelas di dalam `best.pt`: `{0: karat, 1: bercak_abu_abu, 2: hawar}`.

## Uji `yolo-upload` (2 foto, sesudah training)

### 1. `data/contoh/karat_contoh.jpg` (contoh lab, karat)

- YOLO (`models/best.pt`): **2 kotak**, keduanya berlabel YOLO
  `hawar` dengan confidence rendah (30,43% dan 27,29%) —
  **label kelas YOLO salah di foto ini**, tapi kotaknya menemukan
  area berkarat.
- Klasifikasi Tahap 1 per kotak (yang digambar di anotasi):
  kotak 1 **Karat daun 86,64%**, kotak 2 **Karat daun 99,95%**.
- Klasifikasi seluruh gambar (Tahap 1): **Karat daun 98,34%**.
- Hasil: `results/yolo/karat_contoh_yolo.jpg`,
  `results/yolo/karat_contoh.json`.

### 2. `data/lapangan/bercak_abu_abu/plantdoc_gray_1886.jpg` (foto lapangan)

- YOLO: **2 kotak**, keduanya berlabel YOLO `bercak_abu_abu`
  (68,52% dan 31,16%) — **kelas YOLO benar**.
- Klasifikasi Tahap 1 per kotak: **Bercak daun abu-abu 92,88%**
  dan **90,50%**.
- Klasifikasi seluruh gambar (Tahap 1): **Bercak daun abu-abu 87,89%**.
- Hasil: `results/yolo/plantdoc_gray_1886_yolo.jpg`,
  `results/yolo/plantdoc_gray_1886.json`.

## Batasan — dibaca sebelum memakai `best.pt`

1. Dataset kecil (314 gambar train) dan hanya 15 epoch: model ini
   bukti konsep yang sudah terukur, bukan model produksi.
2. Label kelas YOLO sendiri belum bisa diandalkan penuh (lihat uji
   karat: 2 kotak berlabel `hawar` 0,27–0,30). Yang menyelamatkan
   hasil akhir adalah klasifikasi Tahap 1 per kotak.
3. `bercak_abu_abu` paling sedikit datanya (52 gambar train) dan
   recall val-nya rendah — butuh data tambahan untuk kelas ini.
4. Akurasi **lapangan** YOLO belum diukur sistematis (baru 1 foto
   lapangan diuji di atas). Evaluasi lapangan Tahap 1
   (`results/evaluasi-lapangan.csv`, 45,83%) tidak berubah dan
   tidak disentuh.
5. Tidak ada kelas Bulai — sesuai ruang lingkup (Bulai butuh data
   lokal + fine-tuning terpisah).
6. Langkah berikut yang masuk akal: tambah epoch (mis. 50) di Colab
   GPU, tambah data `bercak_abu_abu`, lalu evaluasi YOLO di 24 foto
   `data/lapangan/` dan bandingkan dengan Tahap 1.
