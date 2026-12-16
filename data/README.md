# Data

## data/contoh/
Taruh 1-3 foto contoh untuk tes cepat `predict` dan `webcam`.
Foto ideal: satu daun, latar polos, cahaya cukup.

## data/lapangan/
Foto lapangan umur tanaman 21-56 HST. Dipakai untuk evaluasi lapangan
terpisah — hasilnya ke `results/evaluasi-lapangan.csv`, supaya hasil lab
di `data/uji/` / `results/evaluasi.csv` tidak tertimpa. Panduan lengkap:
`docs/panduan-foto-lapangan.md`. Foto Bulai ke `data/lapangan/bulai/`
sebagai arsip, tidak dinilai.

## data/uji/
Untuk evaluasi otomatis. Susun per subfolder = label benar:

```
data/uji/
├── sehat/
├── karat/
├── bercak_abu_abu/
└── hawar/
```

Minimal 20-30 foto total. Nama file bebas, format .jpg/.png/.webp.

Catatan: foto lapangan di folder ini sebaiknya JANGAN di-commit ke git (lihat .gitignore untuk data/lapangan).
