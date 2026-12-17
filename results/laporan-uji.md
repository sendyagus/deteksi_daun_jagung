# Laporan Uji — Tahap 1 (Klasifikasi Lokal)

Tanggal uji: 9 Desember 2026
Proyek: Deteksi Penyakit Daun Jagung Berbasis Computer Vision dengan Kamera Real-Time

## Metode

- Model: `mesabo/agri-plant-disease-resnet50` (ResNet50, 23,6 juta parameter, 38 kelas)
  via `transformers` — `AutoModelForImageClassification`, backend `transformers`
  di `config.yaml`, threshold keyakinan 0,60, top-k 3.
- Preprocessing: fallback manual di `src/model.py` (lihat "Masalah yang ditemui"):
  Resize sisi terpendek 256, CenterCrop 224, normalisasi ImageNet
  (mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]),
  sesuai nilai `preprocessor_config.json` model ini.
- Data uji: 32 foto dari `data/uji/`, ditarik via Datasets Server API
  (dataset `Project-AgML/corn_maize_leaf_disease`, 4.188 foto total),
  8 foto per kelas, total 473 KB. Bukan unduhan GB-an.
- Perintah yang dijalankan:
  ```bash
  ~/venv_hf/bin/python main.py evaluate --data data/uji --output results/evaluasi.csv
  ~/venv_hf/bin/python main.py predict --image data/contoh/karat_contoh.jpg \
      --output results/prediksi_contoh.json
  ```
- Lingkungan: Python 3.12.3, torch 2.15.0+cpu, transformers 5.27.0,
  timm 1.0.32, torchvision 0.29.2+cpu, CPU saja (tanpa GPU), venv `~/venv_hf`.

## Hasil

| Ukuran | Nilai |
|---|---|
| Total foto | 32 |
| Benar | 32 |
| **Akurasi** | **100,00%** |
| Rata-rata confidence | 95,68% |
| Confidence terendah | 78,79% (`data/uji/bercak_abu_abu/api_1162.jpg`, tetap benar) |

### Akurasi per kelas

| Kelas (Indonesia) | Benar / Total | Akurasi | Confidence rata-rata | Confidence terendah |
|---|---|---|---|---|
| Bercak daun abu-abu | 8 / 8 | 100% | 92,50% | 78,79% |
| Hawar daun | 8 / 8 | 100% | 92,37% | 86,93% |
| Karat daun | 8 / 8 | 100% | 98,25% | 90,07% |
| Sehat | 8 / 8 | 100% | 99,61% | 98,88% |

### Daftar salah prediksi

Tidak ada. 0 dari 32 foto salah prediksi.

### Foto contoh

`data/contoh/karat_contoh.jpg` → **Karat daun, 98,34%** (benar).
Hasil lengkap di `results/prediksi_contoh.json`.
Top-3: Karat daun 98,34%, Squash Powdery mildew 0,8%, Tomato healthy 0,18%.

## Keterbatasan — baca ini sebelum memakai angka 100%

**Angka 100% ini BUKAN akurasi lapangan dan tidak boleh diklaim sebagai akurasi di kebun.**

1. **Foto uji berasal dari distribusi yang sama dengan data latih model.**
   Dataset uji (`Project-AgML/corn_maize_leaf_disease`, 4.188 foto) dibuat dari
   PlantVillage + PlantDoc — sumber yang sama dengan data latih model
   `mesabo/agri-plant-disease-resnet50` (PlantVillage, 54.305 foto).
   Foto-foto ini kemungkinan sudah pernah dilihat model saat training
   (tidak bisa dipastikan per foto, tapi sumbernya sama), jadi hasil ini
   lebih tepat dibaca sebagai "model berjalan dan konsisten", bukan
   "model terbukti di lapangan".
2. **Foto lab, bukan foto lapangan.** Semua 32 foto: satu daun, latar polos,
   cahaya terkontrol, ukuran 256x256. Belum diuji pada foto lapangan Lampung
   umur 21-56 HST dengan cahaya, latar, jarak, dan posisi daun yang bervariasi.
   Akurasi di lapangan diperkirakan turun — itu normal dan harus diukur
   terpisah dengan 20-30 foto lapangan asli.
3. **Bulai tidak didukung.** Model hanya mengenal 4 kelas jagung di atas.
   Bulai (downy mildew, 10-30 HST) tidak ada di kelas PlantVillage,
   jadi sistem ini tidak bisa mendeteksi Bulai secara andal.
   Butuh data lokal + fine-tuning.
4. **Sampel kecil.** 32 foto, 8 per kelas, cukup untuk uji jalan-tidaknya
   sistem, belum cukup untuk klaim statistik yang kuat.
5. **Threshold.** Semua prediksi di atas threshold 0,60. Foto dengan
   confidence terendah (78,79%) masih di atas threshold, tapi di lapangan
   foto buram / latar ramai bisa jatuh di bawah threshold dan harus difoto ulang.

Langkah selanjutnya yang disarankan: kumpulkan 20-30 foto lapangan asli
di Lampung, susun di `data/lapangan/` dengan label benar, jalankan
`python main.py evaluate --data data/lapangan --output results/evaluasi-lapangan.csv`
(dan `scripts/buat_laporan.py` dengan `--sumber data/lapangan`), lalu
bandingkan akurasinya dengan angka di laporan ini. Jangan taruh foto
lapangan di `data/uji/` — itu akan menimpa CSV lab ini.

## Masalah yang ditemui saat uji (dan cara mengatasinya)

Semua sudah diatasi; tidak ada yang menghalangi hasil di atas.

1. **Venv `/tmp/venv_hf` tidak muat torch.** `/tmp` adalah tmpfs 512 MB
   (tersisa 440 MB), sedangkan torch CPU + dependensinya ~1,5 GB.
   Solusi: venv disalin ke `~/venv_hf` (disk home, 149 GB tersedia),
   instalasi dilakukan di sana dengan `python -m pip`.
2. **`pip install timm` menarik torch CUDA ~2 GB.** `timm` bergantung pada
   `torch`, dan pip dari PyPI menarik wheel CUDA besar. Proses dihentikan,
   cache dibersihkan, lalu torch CPU diinstal dulu
   (`pip install torch --index-url https://download.pytorch.org/whl/cpu`),
   baru `transformers, timm, numpy, scikit-learn, pandas`.
3. **Download torch CPU timeout (default pip 15 detik).** Koneksi ke
   `download.pytorch.org` sempat putus berulang. Solusi:
   `pip install --timeout 300 --retries 10 --resume-retries 10`.
   Torch 2.15.0+cpu (209,5 MB) akhirnya terunduh dengan kecepatan ~2,5 MB/s.
4. **`torchvision` 0.29.2 (PyPI) tidak cocok dengan torch 2.15.0.**
   Import `torchvision`/`timm` gagal: `RuntimeError: operator
   torchvision::nms does not exist`. Solusi: instal ulang torchvision
   dari indeks CPU PyTorch (`torchvision 0.29.2+cpu`), setelah itu
   `import timm` berhasil.
5. **`AutoImageProcessor` gagal di transformers 5.27.0.**
   Error persis: `ValueError: Unrecognized image processor in
   mesabo/agri-plant-disease-resnet50` — `preprocessor_config.json`
   model ini memakai tipe lawas `ConvNextFeatureExtractor` yang tidak
   dikenali lagi di transformers 5. Bobot modelnya sendiri tetap bisa
   dimuat (`ResNetForImageClassification`, 23,6 jt parameter).
   Solusi: fallback preprocessing manual di `src/model.py`
   (`_ManualProcessor`, nilai persis dari `preprocessor_config.json`).
   File yang diubah: hanya `src/model.py`. `src/api_client.py` dan
   `docs/dataset.md` tidak diubah.

## File hasil

- `results/evaluasi.csv` — 32 baris, kolom: file, label_benar,
  label_prediksi, nama_id, confidence_pct, benar, catatan.
- `results/prediksi_contoh.json` — prediksi foto contoh karat.
- `results/laporan-uji.md` — file ini.
