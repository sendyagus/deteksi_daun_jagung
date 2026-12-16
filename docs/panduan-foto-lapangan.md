# Panduan Foto Lapangan — Uji Tahap 1 di Lampung

Tujuan: mengukur akurasi model di foto lapangan asli, bukan mengulang
angka lab. Hasil lab 9 Des 2026 (`results/laporan-uji.md`): 32/32 benar,
100%, rata-rata confidence 95,68% — tapi itu foto lab berlatar polos dari
distribusi yang sama dengan data latih model. Angka lapangan hampir pasti
lebih rendah, dan itu normal: yang diukur di sini justru seberapa besar
penurunannya.

## ⚠️ Jangan timpa hasil lab

Foto lapangan **jangan** ditaruh di `data/uji/` dan **jangan** dievaluasi ke
`results/evaluasi.csv` — perintah lama di `docs/rencana-kerja.md` itu akan
menimpa CSV lab 32 foto. Pakai jalur terpisah ini:

```
data/lapangan/sehat/            <- foto lapangan, per label benar
data/lapangan/karat/
data/lapangan/bercak_abu_abu/
data/lapangan/hawar/
data/lapangan/bulai/            <- arsip saja, TIDAK dinilai (lihat bawah)
```

## Target jumlah foto

- Total **20–30 foto**, usahakan **5–8 foto per kelas** (sehat, karat,
  bercak abu-abu, hawar).
- Kalau satu kelas tidak ditemukan di kebun saat itu, tidak apa-apa:
  evaluasi tetap jalan dengan kelas yang ada, tapi tulis di laporan
  kelas mana yang kosong.

## Umur tanaman (HST) — per penyakit beda

Ringkasan proyek memakai 21–56 HST secara umum, tapi gejala tiap
penyakit muncul di umur yang berbeda (lihat `src/labels.py`):

| Penyakit | Gejala muncul sekitar |
| --- | --- |
| Hawar daun | 28–56 HST |
| Bercak daun abu-abu | 35–63 HST |
| Karat daun | 35–63 HST |
| Bulai | 10–30 HST (tidak didukung model) |
| Sehat | umur berapa pun, daun tanpa gejala |

Artinya: di umur 21–27 HST, bercak dan karat mungkin memang belum muncul
— jangan memaksakan keempat kelas di satu umur yang sama. Foto sesuai
gejala yang ada, dan **catat HST sebenarnya per foto** di tabel log bawah.

## Cara memotret

- Satu daun per foto, daun memenuhi frame, menghadap kamera.
- Jarak sekitar 30 cm; hindari daun buram, goyang, atau tertutup bayangan.
- Cahaya cukup; kalau mendung/terik, catat di log — variasi cahaya dan
  latar di lapangan memang yang sedang diuji, bukan dihindari.
- Foto daun yang gejalanya jelas dulu; daun yang gejalanya samar tetap
  boleh difoto, tapi beri nama file yang mudah dilacak, mis.
  `hawar_samar_01.jpg`.
- Jangan mengedit/meng-crop berlebihan; model Tahap 1 memakai foto apa adanya.

## Bulai: arsip, bukan dinilai

Model Tahap 1 tidak mengenal Bulai. Kalau menemukan daun yang diduga
Bulai, simpan di `data/lapangan/bulai/` sebagai arsip untuk fine-tuning
nanti. Saat evaluasi berjalan, folder itu akan dilewati dengan pesan
`Lewati folder tidak dikenal: bulai` — itu normal, bukan error, dan foto
Bulai tidak masuk hitungan akurasi.

## Perintah evaluasi lapangan (setelah foto terkumpul)

```bash
# 1. Evaluasi — CSV terpisah, hasil lab aman
python main.py evaluate --data data/lapangan --output results/evaluasi-lapangan.csv

# 2. Laporan — teksnya menyebut data/lapangan, bukan data/uji
python scripts/buat_laporan.py --csv results/evaluasi-lapangan.csv \
    --out results/laporan-lapangan.md --sumber data/lapangan

# 3. Bandingkan dengan hasil lab
#    results/laporan-uji.md (lab, 100%) vs results/laporan-lapangan.md
```

Untuk foto yang salah prediksi, isi kolom `catatan` di
`results/evaluasi-lapangan.csv` dengan penyebab yang terlihat: cahaya,
latar, jarak, atau posisi daun.

## Log pengambilan foto (isi saat di lapangan)

| Tanggal | Lokasi/kebun | HST | Varietas | Cuaca/cahaya | Jumlah foto | Catatan |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |

## Checklist sebelum evaluasi

- [x] 20–30 foto terkumpul, tersusun di 4 folder label benar
- [x] Foto Bulai (kalau ada) terpisah di `data/lapangan/bulai/`
- [x] HST dan lokasi dicatat di tabel log
- [x] Perintah di atas dijalankan dengan `--output results/evaluasi-lapangan.csv`
      (bukan `results/evaluasi.csv`)