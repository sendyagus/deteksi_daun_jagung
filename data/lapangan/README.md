# data/lapangan/ — Foto Lapangan Lampung

Foto lapangan asli untuk uji Tahap 1. **Jangan** taruh foto lapangan di
`data/uji/` — itu akan mencampur/menimpa hasil lab 32 foto
(`results/evaluasi.csv`, 100% pada 9 Des 2026).

Susun per subfolder = label benar:

```
data/lapangan/
├── sehat/
├── karat/
├── bercak_abu_abu/
├── hawar/
└── bulai/          <- arsip saja, TIDAK dinilai (model tidak mengenal Bulai)
```

Evaluasi (setelah 20–30 foto terkumpul):

```bash
python main.py evaluate --data data/lapangan --output results/evaluasi-lapangan.csv
python scripts/buat_laporan.py --csv results/evaluasi-lapangan.csv \
    --out results/laporan-lapangan.md --sumber data/lapangan
```

Panduan lengkap: `docs/panduan-foto-lapangan.md`
