# Rencana Kerja Singkat

Sesuai ringkasan proyek, 5 langkah:

## 1. Install library dan jalankan model dengan satu foto
```bash
pip install -r requirements.txt
python main.py predict --image data/contoh/daun1.jpg
```
Taruh 1-3 foto contoh di `data/contoh/`. Foto ideal: satu daun, latar polos, cahaya cukup, daun memenuhi frame.

Cek: apakah nama penyakit + confidence muncul? Kalau confidence < 60%, foto ulang.

## 2. Lanjut ke webcam
```bash
python main.py webcam
```
Tekan `q` keluar, `s` simpan frame. Catat: apakah prediksi stabil saat daun digerakkan? Apakah cahaya ruangan membuat prediksi loncat?

## 3. Kumpulkan foto lapangan dan evaluasi akurasi
- Foto di lapangan, umur tanaman 21-56 HST (per penyakit beda jendelanya,
  lihat `docs/panduan-foto-lapangan.md`).
- Minimal 20-30 foto.
- **Jangan taruh di `data/uji/`** — itu akan menimpa hasil lab 32 foto.
  Susun di `data/lapangan/` per subfolder label benar: `sehat/`, `karat/`,
  `bercak_abu_abu/`, `hawar/`. Foto Bulai (kalau ada) ke `data/lapangan/bulai/`
  sebagai arsip — tidak dinilai model Tahap 1.
- Jalankan (file hasil terpisah dari hasil lab):
```bash
python main.py evaluate --data data/lapangan --output results/evaluasi-lapangan.csv
python scripts/buat_laporan.py --csv results/evaluasi-lapangan.csv \
    --out results/laporan-lapangan.md --sumber data/lapangan
```
- Isi kolom `catatan` di CSV untuk foto yang salah: cahaya, latar, jarak, posisi daun.

Target realistis: akurasi lapangan akan lebih rendah dari angka kartu model (95%+ di PlantVillage, foto lab berlatar polos). Itu normal.

## 4. Coba YOLO bila laptop mendukung (Tahap 2)
Jangan langsung pakai `yolov8n.pt` bawaan dan mengklaim itu deteksi penyakit.

Yang benar:
1. Siapkan dataset berlabel kotak (bounding box) penyakit jagung, mis. Corn Leaf Infection Dataset (Kaggle).
2. Training YOLO di Google Colab (GPU gratis) kalau laptop tanpa GPU.
3. Simpan `best.pt` ke `models/`, ubah `yolo.weights` di `config.yaml`.
4. Uji di foto yang sama dengan Tahap 1, bandingkan.

Mulai dari model nano (`yolov8n` / `yolo11n`) supaya tidak lambat di laptop.

## 5. Susun laporan dan saran pengembangan
Isi laporan: tujuan, metode, hasil evaluasi (akurasi + contoh salah prediksi), batasan, saran.

Saran pengembangan lanjutan:
- Fine-tuning dengan data lokal Lampung (termasuk Bulai, yang tidak ada di PlantVillage).
- Aplikasi HP (model ringan seperti MobileNetV3 / YOLO nano, atau API).
- Tambah Grad-CAM untuk menjelaskan area daun mana yang dilihat model.
- Kumpulkan data per varietas, cuaca, dan kelembapan — angka waktu muncul penyakit di ringkasan bersifat perkiraan.

## Checklist sebelum demo / sidang (diperbarui 9 Des 2026)
- [x] 1 foto contoh berhasil diprediksi — Karat daun 98,34% (`results/prediksi_contoh.json`)
- [ ] Webcam jalan, `q` dan `s` berfungsi — kode selesai, BELUM bisa diuji di server ini (tidak ada kamera); uji di laptop: `python main.py webcam`, `python main.py yolo-kamera`
- [x] 20-30 foto uji lab terkumpul dan dievaluasi — 32 foto, 32/32 benar, `results/evaluasi.csv`
- [ ] 20-30 foto LAPANGAN terkumpul dan dievaluasi — kit siap (`docs/panduan-foto-lapangan.md`, `data/lapangan/`), foto belum ada; lihat `docs/laporan-akhir.md` bagian 5
- [x] CSV evaluasi + contoh salah prediksi didokumentasikan — lab: 0 salah prediksi; `results/laporan-uji.md`
- [x] Batasan (termasuk Bulai) ditulis jujur di laporan — `docs/laporan-akhir.md` bagian 4, `results/laporan-uji.md`
