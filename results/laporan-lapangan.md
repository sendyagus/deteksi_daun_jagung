# Laporan Uji — Deteksi Penyakit Daun Jagung (Tahap 1)

Tanggal: 2026-12-09

Model: `mesabo/agri-plant-disease-resnet50` (ResNet50, 38 kelas, PlantVillage) — lihat `config.yaml` bila model diganti.

Data uji: 24 foto lapangan dari `data/lapangan` — **uji lapangan PROKSI dari dataset
publik (PlantDoc + Mahindinet/AgML), BUKAN foto dari Lampung**. Rincian asal tiap foto:
`data/lapangan/SUMBER.md`. Uji lapangan Lampung yang sesungguhnya tetap butuh foto yang
diambil sendiri di kebun Lampung (lihat `docs/panduan-foto-lapangan.md`).

## Hasil ringkas

- Total foto: **24**
- Benar: **11**
- Akurasi: **45.83%**
- Confidence rata-rata (diukur dari CSV): **55.93%** — foto yang benar 63.23%, yang salah 49.75%.
  Per kelas: Bercak daun abu-abu 89.7%, Hawar daun 37.6%, Karat daun 72.0%, Sehat 24.5%.

## Akurasi per kelas

| Kelas | Benar / Total | Akurasi |
|---|---|---|
| Bercak daun abu-abu | 6/6 | 100.0% |
| Hawar daun | 1/6 | 16.7% |
| Karat daun | 0/6 | 0.0% |
| Sehat | 4/6 | 66.7% |

## Foto salah prediksi

| File | Benar | Prediksi | Keyakinan |
|---|---|---|---|
| plantdoc_blight_420.jpg | Corn_(maize)___Northern_Leaf_Blight | Bercak daun abu-abu | 21.76% |
| plantdoc_blight_450.jpg | Corn_(maize)___Northern_Leaf_Blight | Bercak daun abu-abu | 94.23% |
| plantdoc_blight_480.jpg | Corn_(maize)___Northern_Leaf_Blight | Bercak daun abu-abu | 36.53% |
| plantdoc_blight_510.jpg | Corn_(maize)___Northern_Leaf_Blight | Bercak daun abu-abu | 19.49% |
| plantdoc_blight_540.jpg | Corn_(maize)___Northern_Leaf_Blight | Pepper,_bell___Bacterial_spot | 15.0% |
| plantdoc_rust_1954.jpg | Corn_(maize)___Common_rust_ | Hawar daun | 76.04% |
| plantdoc_rust_1975.jpg | Corn_(maize)___Common_rust_ | Bercak daun abu-abu | 75.3% |
| plantdoc_rust_1995.jpg | Corn_(maize)___Common_rust_ | Hawar daun | 27.41% |
| plantdoc_rust_2015.jpg | Corn_(maize)___Common_rust_ | Bercak daun abu-abu | 94.51% |
| plantdoc_rust_2035.jpg | Corn_(maize)___Common_rust_ | Bercak daun abu-abu | 91.25% |
| plantdoc_rust_2055.jpg | Corn_(maize)___Common_rust_ | Bercak daun abu-abu | 67.28% |
| mahindinet_healthy_319.jpg | Corn_(maize)___healthy | Grape___Esca_(Black_Measles) | 14.46% |
| mahindinet_healthy_419.jpg | Corn_(maize)___healthy | Pepper,_bell___Bacterial_spot | 13.51% |

Untuk tiap foto di atas, isi kolom `catatan` di `results/evaluasi-lapangan.csv` dengan penyebab yang terlihat: cahaya, latar, jarak, atau posisi daun.

## Batasan — baca sebelum memakai angka ini

- Foto uji ini foto lapangan dari dataset publik (PlantDoc: foto daun di kondisi nyata;
  Mahindinet: tanaman jagung sehat di kebun) — cahaya dan latar tidak terkontrol, BUKAN dari
  Lampung. Bandingkan angkanya dengan `results/laporan-uji.md` (foto lab, 100%) — penurunan
  akurasi di lapangan itu normal dan justru yang mau diukur. Hasil ini konsisten dengan
  temuan paper PlantDoc (model lab turun drastis di foto lapangan).
- Bulai (downy mildew) **tidak** termasuk kelas model ini, jadi tidak teruji di sini. Butuh data lokal + fine-tuning.
- Prediksi di bawah threshold 60% di `config.yaml` sebaiknya dianggap kurang yakin dan difoto ulang, bukan dipakai sebagai diagnosis.
- Sistem ini alat bantu, bukan pengganti penyuluh pertanian.

## Berkas terkait

- `results/evaluasi-lapangan.csv` — hasil per foto (sumber laporan ini)
- `docs/dataset.md` — asal dataset dan cara API
- `docs/rencana-kerja.md` — langkah berikutnya (foto lapangan, YOLO, laporan akhir)
