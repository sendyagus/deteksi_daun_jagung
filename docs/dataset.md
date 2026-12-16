# Dataset Foto Penyakit Daun Jagung — yang Ringan

Jangan unduh PlantVillage full. Itu 54.305 foto, 2 GB.

## Cara API (disarankan — tanpa unduh GB-an)

Sesuai permintaan: tarik via API saja, jangan unduh dataset.

**1. Dataset via Datasets Server API**
```
GET https://datasets-server.huggingface.co/rows
  ?dataset=Project-AgML/corn_maize_leaf_disease
  &config=default&split=train&offset=0&length=100
```
Endpoint `/rows` menerima `dataset, config, split, offset, length` (maksimal 100). Gambar dikembalikan sebagai URL, bukan file.

Sudah terverifikasi 9 Des 2026: dataset ini 4.188 baris, label 0=Blight, 1=Common_Rust, 2=Gray_Leaf_Spot, 3=Healthy, tersusun per blok: Healthy 0-1161, Gray 1162-1735, Blight 1736-2881, Common_Rust 2882-4187.

Di proyek ini sudah ada `src/api_client.py`:
```bash
pip install requests huggingface_hub

# Lihat 5 baris, tanpa unduh gambar sama sekali:
python -m src.api_client rows --offset 0 --length 5

# Tarik 8 foto per kelas (32 foto) via API — teruji: 8 foto = 142 KB, 0,14 MB:
python -m src.api_client fetch --per-kelas 8 --out data/uji
```

**2. Prediksi via Inference API (model juga tidak diunduh)**
```bash
HF_TOKEN=hf_xxx python -m src.api_client predict --image data/contoh/daun1.jpg
```
Model jalan di server Hugging Face. Butuh token gratis dari huggingface.co/settings/tokens. `InferenceClient` mengirim gambar ke model dan mengembalikan label + score, model berjalan di infrastruktur GPU Hugging Face.

## Perbandingan (hanya jagung)

| Dataset / library | Foto jagung | Ukuran | Kelas jagung | Cocok untuk |
|---|---|---|---|---|
| **Kaggle Maize Crop Disease (Train_Test_Splitted)** — `srijonashraf/maize-crop-disease-dataset-splitted` | 3.852 | ~52 MB | Common Rust 1.192, Gray Leaf Spot 513, Healthy 1.162, Northern Leaf Blight 985 | **Paling ringan + paling pas.** Uji + training kecil |
| **HF Project-AgML/corn_maize_leaf_disease** via library `datasets` | 4.188 | ~171 MB (asli Kaggle) | Blight 1.146, Common Rust 1.306, Gray Leaf Spot 574, Healthy 1.162 | **Disarankan kalau tidak mau akun Kaggle.** Sama dengan dataset Smaranjit Ghose |
| **HF mohanty/PlantVillage, streaming** via library `datasets` | 3.852 dari 54.305 | 0 MB diunduh penuh, streaming | Sama 4 kelas di atas | Kalau mau filter langsung dari sumber asli, tanpa simpan 2 GB |
| iiitdmj-maize (Kaggle) | 416 | ~61 MB | 4 kelas yang sama | Terlalu kecil untuk training, cukup untuk tes cepat saja |
| Inria AgML maize 600 foto lapangan | 600 | kecil (<1K) | Bipolaris, Common Rust, Curvularia, Northern Leaf Blight, dll | Foto lapangan asli, tapi kelasnya beda dari proyek ini |
| PlantVillage full (Kaggle / HF) | 54.305 | 2,18 GB | 38 kelas, 14 tanaman | **Hindari** — berat, isinya bukan cuma jagung |

## Library yang menyediakan datasetnya

### 1. `datasets` (Hugging Face) — disarankan
```bash
pip install datasets
```
Ini library yang sama untuk memuat model. Tidak perlu akun Kaggle.

```python
from datasets import load_dataset
ds = load_dataset("Project-AgML/corn_maize_leaf_disease", split="train")
print(len(ds))  # 4188
```

### 2. `kagglehub` — untuk dataset Kaggle 52 MB
```bash
pip install kagglehub
```
```python
import kagglehub
path = kagglehub.dataset_download("srijonashraf/maize-crop-disease-dataset-splitted")
# 3852 foto, 52 MB, sudah train/test split
```

### 3. `agml` — library khusus pertanian
```bash
pip install agml
```
```python
import agml
loader = agml.data.AgMLDataLoader('corn_maize_leaf_disease')
# 4188 foto di katalog AgML
```
AgML adalah library komprehensif untuk agricultural machine learning, menyediakan akses ke banyak dataset publik pertanian. Di katalognya, `corn_maize_leaf_disease` tercatat 4.188 foto.

## Cara pakai di proyek ini

Sudah ada helper: `src/download_dataset.py`. Default ambil 8 foto per kelas = 32 foto, pas untuk uji 20-30 foto di ringkasan.

```bash
# Opsi 1, tanpa akun Kaggle:
pip install datasets
python -m src.download_dataset --sumber hf-agml --per-kelas 8 --out data/uji

# Opsi 2, paling ringan (52 MB, butuh akun Kaggle):
pip install kagglehub
python -m src.download_dataset --sumber kaggle-maize --per-kelas 8 --out data/uji

# Opsi 3, streaming PlantVillage tanpa unduh 2 GB:
python -m src.download_dataset --sumber streaming --per-kelas 8 --out data/uji
```

Hasilnya masuk ke `data/uji/sehat/`, `data/uji/karat/`, `data/uji/bercak_abu_abu/`, `data/uji/hawar/`, lalu bisa langsung dievaluasi:

```bash
python main.py evaluate --data data/uji --output results/evaluasi.csv
```

## Catatan
- Semua dataset di atas adalah foto lab / latar polos (PlantVillage). Akurasi lapangan di Lampung akan lebih rendah — itu normal, dan harus dicatat di laporan.
- Tidak ada Bulai di dataset ini. Bulai tetap butuh data lokal.
- Kalau mau foto lapangan asli, dataset AgML 600 foto (Inria) bisa jadi tambahan uji, tapi kelasnya tidak 1:1 dengan 4 kelas proyek.
