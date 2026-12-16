"""
Unduh dataset jagung saja (bukan PlantVillage full 2 GB).

Pilihan, dari paling ringan:
1. HF AgML corn_maize_leaf_disease — 4.188 foto, 4 kelas, ~171 MB di Kaggle aslinya.
   Pakai library `datasets`, tanpa akun Kaggle.
2. Kaggle Maize Crop Disease (Train_Test_Splitted) — 3.852 foto jagung saja, ~52 MB.
   Pakai `kagglehub`, butuh akun Kaggle + token.
3. Streaming PlantVillage — tanpa unduh 2 GB, ambil hanya foto jagung sambil jalan.

Untuk proyek ini, opsi 1 adalah default yang disarankan.
Untuk uji cepat 20-30 foto (sesuai ringkasan), cukup ambil
--per-kelas 8 (total 32 foto) ke data/uji/.

Contoh:
  python -m src.download_dataset --sumber hf-agml --per-kelas 8 --out data/uji
  python -m src.download_dataset --sumber kaggle-maize --per-kelas 8 --out data/uji
  python -m src.download_dataset --sumber streaming --per-kelas 8 --out data/uji

Butuh: pip install datasets kagglehub
"""
import argparse
from pathlib import Path

# Folder uji di proyek -> label model (lihat src/labels.py)
FOLDER_MAP = {
    "Blight": "hawar",
    "Common_Rust": "karat",
    "Gray_Leaf_Spot": "bercak_abu_abu",
    "Healthy": "sehat",
    # Varian nama dari PlantVillage
    "Corn_(maize)___Northern_Leaf_Blight": "hawar",
    "Corn_(maize)___Common_rust_": "karat",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "bercak_abu_abu",
    "Corn_(maize)___healthy": "sehat",
}


def _simpan(gambar, tujuan: Path):
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    # gambar bisa PIL Image (HF) atau path
    if hasattr(gambar, "save"):
        gambar.save(tujuan)
    else:
        import shutil
        shutil.copy(gambar, tujuan)


def download_hf_agml(per_kelas: int, out: Path):
    """Opsi 1 (disarankan): Project-AgML/corn_maize_leaf_disease, 4.188 foto."""
    from datasets import load_dataset

    print("Memuat Project-AgML/corn_maize_leaf_disease via library datasets...")
    ds = load_dataset("Project-AgML/corn_maize_leaf_disease", split="train")
    print(f"Total di dataset: {len(ds)} foto")
    print(f"Kolom: {ds.column_names}")
    return _tulis_dari_hf(ds, per_kelas, out)


def download_streaming(per_kelas: int, out: Path):
    """Opsi 3: streaming PlantVillage, hanya jagung, tanpa unduh 2 GB."""
    from datasets import load_dataset

    print("Streaming mohanty/PlantVillage (color)... hanya jagung yang disimpan.")
    ds = load_dataset("mohanty/PlantVillage", "color", split="train", streaming=True)
    return _tulis_dari_hf(ds, per_kelas, out, streaming=True)


def _tulis_dari_hf(ds, per_kelas: int, out: Path, streaming: bool = False):
    from collections import Counter
    hitung = Counter()
    tersimpan = 0
    # Nama kolom label bisa 'label' atau 'labels' tergantung dataset
    for i, row in enumerate(ds):
        label = row.get("label", row.get("labels"))
        # datasets ClassLabel: int -> str
        if isinstance(label, int):
            # Coba ambil nama lewat features
            try:
                label = ds.features["label"].int2str(label)
            except Exception:
                label = str(label)
        folder = FOLDER_MAP.get(str(label))
        if not folder:
            continue
        if hitung[folder] >= per_kelas:
            continue
        # Normalisasi nama kelas HF AgML: 'Blight' dst sudah dipetakan di atas.
        # Untuk PlantVillage, label sudah berupa nama lengkap.
        gambar = row.get("image")
        if gambar is None:
            continue
        tujuan = out / folder / f"{folder}_{hitung[folder]+1:03d}.jpg"
        _simpan(gambar, tujuan)
        hitung[folder] += 1
        tersimpan += 1
        print(f"  {tersimpan}. {tujuan}")
        if all(v >= per_kelas for v in hitung.values()) and len(hitung) >= 4:
            break
        if not streaming and i > 20000:
            break
    print(f"\nSelesai: {tersimpan} foto ke {out} — {dict(hitung)}")
    return tersimpan


def download_kaggle_maize(per_kelas: int, out: Path):
    """Opsi 2: Kaggle srijonashraf/maize-crop-disease-dataset-splitted, 3.852 foto, ~52 MB."""
    import kagglehub
    from collections import Counter
    import shutil

    print("Mengunduh via kagglehub: srijonashraf/maize-crop-disease-dataset-splitted ...")
    path = kagglehub.dataset_download("srijonashraf/maize-crop-disease-dataset-splitted")
    print(f"Terunduh ke cache: {path}")
    hitung = Counter()
    tersimpan = 0
    # Struktur umum: train/<Kelas>/*.jpg dan test/<Kelas>/*.jpg
    for img in sorted(Path(path).rglob("*.jpg")) + sorted(Path(path).rglob("*.png")):
        # Nama folder kelas = parent
        kelas = img.parent.name
        # Normalisasi: Corn___Common_Rust -> Common_Rust
        kelas_bersih = kelas.replace("Corn___", "").replace("Corn_", "")
        folder = FOLDER_MAP.get(kelas_bersih) or FOLDER_MAP.get(kelas)
        if not folder or hitung[folder] >= per_kelas:
            continue
        tujuan = out / folder / img.name
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(img, tujuan)
        hitung[folder] += 1
        tersimpan += 1
        print(f"  {tersimpan}. {tujuan}")
        if all(v >= per_kelas for v in hitung.values()) and len(hitung) >= 4:
            break
    print(f"\nSelesai: {tersimpan} foto ke {out} — {dict(hitung)}")
    return tersimpan


def main():
    ap = argparse.ArgumentParser(description="Unduh dataset jagung saja (ringan)")
    ap.add_argument("--sumber", choices=["hf-agml", "kaggle-maize", "streaming"],
                    default="hf-agml")
    ap.add_argument("--per-kelas", type=int, default=8,
                    help="Foto per kelas. 8 x 4 kelas = 32 foto (cukup untuk uji 20-30 foto)")
    ap.add_argument("--out", default="data/uji")
    args = ap.parse_args()

    out = Path(args.out)
    if args.sumber == "hf-agml":
        download_hf_agml(args.per_kelas, out)
    elif args.sumber == "kaggle-maize":
        download_kaggle_maize(args.per_kelas, out)
    else:
        download_streaming(args.per_kelas, out)


if __name__ == "__main__":
    main()
