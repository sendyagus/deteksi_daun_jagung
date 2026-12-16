# Dua Mode YOLO — Kamera Realtime & Upload Gambar

Dibuat 9 Des 2026. Dua mode ini memakai kode yang sama di `src/yolo_modes.py`,
jadi hasilnya konsisten antara CLI dan web.

## Mode 1 — Kamera Realtime YOLO

Kamera laptop dibaca frame demi frame, YOLO mendeteksi tiap frame,
kotak + label digambar langsung di video.

### Lewat CLI (jendela OpenCV)

```bash
python main.py yolo-kamera
python main.py yolo-kamera --camera 1   # kalau kamera 0 tidak bisa dibuka
```

- Tekan `q` untuk keluar, `s` untuk simpan snapshot ke `results/yolo/yolo_kamera_<waktu>.jpg`
- Kalau muncul error "Tidak bisa membuka kamera", coba `--camera 1` atau `2`,
  atau tutup aplikasi lain yang memakai kamera (Zoom/Meet/browser).

### Lewat web (di browser)

```bash
python main.py app
# buka http://127.0.0.1:5000/kamera
```

Video live tampil di halaman, tanpa jendela OpenCV terpisah.

## Mode 2 — Upload Gambar

Pilih 1 foto dari laptop, YOLO mendeteksi kotak di foto itu.
Supaya tetap berguna walau bobot YOLO bawaan belum bisa mendeteksi
penyakit, mode ini JUGA menjalankan klasifikasi Tahap 1 (ResNet50)
pada gambar yang sama.

### Lewat CLI

```bash
python main.py yolo-upload --image data/contoh/karat_contoh.jpg
python main.py yolo-upload --image data/contoh/karat_contoh.jpg --output results/yolo/karat_yolo.jpg
python main.py yolo-upload --image foto_saya.jpg --tanpa-klasifikasi   # YOLO saja
```

Hasil:
- Gambar beranotasi: `results/yolo/<nama>_yolo.jpg`
- JSON lengkap: `results/yolo/<nama>.json` (kotak, confidence, klasifikasi Tahap 1)

### Lewat web (di browser)

```bash
python main.py app
# buka http://127.0.0.1:5000/upload
```

Pilih file JPG/PNG (maks 10 MB), klik "Deteksi Gambar Ini". Halaman hasil
menampilkan: nama penyakit + confidence (Tahap 1), daftar kotak YOLO,
dan gambar beranotasi. File yang diunggah tersimpan di `data/upload/`.

## Perintah lama (tetap jalan)

```bash
python main.py yolo --image data/contoh/karat_contoh.jpg   # = Mode 2
python main.py yolo --source 0                              # = Mode 1
```

## Kotak klasifikasi per benda (baru, 9 Des 2026)

Cara kerjanya sekarang:

1. YOLO mendeteksi kotak (benda) di gambar / frame kamera.
2. **Tiap kotak di-crop** dari gambar asli (dengan padding 5%).
3. Crop itu **diklasifikasi Tahap 1 (ResNet50)**.
4. Kotak digambar dengan label klasifikasi itu, mis. `Karat daun 98,3%`.
   Warna kotak mengikuti penyakit: karat oranye, hawar cokelat,
   bercak abu-abu, sehat hijau.

Kalau YOLO menemukan 0 kotak (normal untuk bobot COCO bawaan di foto
daun), dipakai **1 kotak fallback = seluruh gambar**, lalu seluruh
gambar itu diklasifikasi. Jadi selalu ada 1 kotak klasifikasi.

Aturan supaya kotak tidak mengklaim penyakit dari benda lain:
- Prediksi teratas bukan kelas jagung (mis. Tomato, Orange) →
  label kotak: `Bukan daun jagung`
- Prediksi jagung tapi confidence < 60% (threshold di `config.yaml`) →
  label kotak: `Tidak yakin`
- Selain itu → nama penyakit jagung + confidence.

### Gaya gambar beranotasi (seperti contoh YOLO)

Gambar hasil (`results/yolo/<nama>_yolo.jpg`) digambar gaya plot YOLO
standar, seperti contoh `bus 0.94` / `person 0.87` yang diunggah user:

- Kotak tebal, warna mengikuti penyakit klasifikasi.
- Label 1 baris di ujung atas kotak, teks putih tebal di atas blok
  warna yang sama dengan kotaknya, format: `Nama 0.98`
  (nama + confidence desimal 2 angka). Mis. `Karat daun 0.98`.
- Kalau kotak terlalu dekat tepi atas, label digambar di dalam kotak;
  kalau label melewati tepi kanan, label digeser ke kiri supaya terbaca.
- Info YOLO asal tidak digambar di gambar — ada di JSON dan tabel web —
  supaya gambar tetap 1 label per kotak, seperti contoh.

Di Mode 1 kamera, klasifikasi per kotak dibatasi tiap 1 detik (CLI)
atau 1,5 detik (web) pada kotak terbesar, supaya video tetap lancar
di CPU. Di Mode 2 upload, semua kotak diklasifikasi sekaligus.

Detail tiap kotak (label YOLO asal, label klasifikasi, confidence,
koordinat box, sumber kotak) tersimpan di `results/yolo/<nama>.json`.

## ⚠️ Yang harus dipahami sebelum demo

1. **Bobot bawaan bukan model penyakit jagung.**
   `yolov8n.pt` (default di `config.yaml`) adalah model COCO umum.
   Di foto daun jagung, YOLO bawaan biasanya menemukan **0 kotak** — itu
   normal, bukan error. Nama penyakit + confidence yang tampil berasal
   dari klasifikasi Tahap 1, bukan dari YOLO. Jangan klaim kotak COCO
   sebagai diagnosis penyakit.

2. **Untuk deteksi penyakit yang benar:**
   latih YOLO dengan dataset berlabel kotak, simpan `models/best.pt`,
   lalu ubah di `config.yaml`:
   ```yaml
   yolo:
     weights: "models/best.pt"
   ```
   Kedua mode otomatis memakai `best.pt` itu, dan label kotaknya
   diterjemahkan ke Bahasa Indonesia.

3. **Bulai tetap bukan kelas Tahap 1 maupun YOLO.** YOLO `best.pt` pun
   hanya mengenal kelas yang ada di data training-nya. Bulai dicek terpisah
   dengan pemisah biner (`src/bulai_predict.py`, hasil terukur di
   `docs/bulai.md`: test 89,17%, recall Bulai 82,5%) — bukan lewat
   Tahap 1 atau YOLO.

4. **Performa:** YOLO nano di CPU laptop biasa cukup untuk demo,
   tapi bisa lambat. Kalau patah-patah, turunkan `yolo.imgsz` di
   `config.yaml` dari 640 ke 416, atau naikkan `yolo.conf` dari 0.25 ke 0.4
   supaya kotak yang lemah tidak digambar.

## File terkait

- `src/yolo_modes.py` — `run_yolo_kamera()`, `run_yolo_upload()`, `gen_frame_kamera()`
- `src/yolo_detect.py` — kompatibilitas `main.py yolo` lama
- `app.py` — web Flask: `/` (pilih mode), `/kamera`, `/upload`, `/video_feed`
- `main.py` — perintah `yolo-kamera`, `yolo-upload`, `app`, `yolo`
- `config.yaml` — `yolo.weights`, `yolo.conf`, `yolo.imgsz`, `webcam.camera_index`

## Update 9 Des 2026 — bobot sudah dilatih (bukan lagi COCO)

Training pertama selesai, lihat `docs/latihan-yolo.md` untuk detail
lengkap. Ringkasnya: dataset PlantDoc-corrected subset jagung
(314 train / 31 val / 26 test, 3 kelas: karat, bercak_abu_abu,
hawar), yolov8n 15 epoch, imgsz 416, batch 8, CPU. Hasil validasi
`models/best.pt`: mAP50 **0,580** (val) / **0,782** (test),
precision 0,586, recall 0,516 (val). `config.yaml` sekarang memakai
`yolo.weights: "models/best.pt"`. Catatan: label kelas YOLO sendiri
masih bisa salah (uji karat: 2 kotak berlabel `hawar` 0,27–0,30) —
hasil akhir ditopang klasifikasi Tahap 1 per kotak.
