"""
Mapping label model (PlantVillage, Inggris) -> Bahasa Indonesia,
lengkap dengan gejala dan perkiraan waktu muncul dari ringkasan proyek.
Sumber waktu/gejala: Ringkasan_Proyek_Deteksi_Penyakit_Daun_Jagung.pdf
"""

# Kunci = label persis seperti di model mesabo/agri-plant-disease-resnet50
# (model.config.id2label). Jangan ubah kunci tanpa mengecek config model.
LABEL_INFO = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "nama_id": "Bercak daun abu-abu",
        "penyakit": "Cercospora leaf spot / Gray leaf spot",
        "gejala": "Bercak persegi panjang abu-abu di antara tulang daun",
        "waktu": "5-9 minggu",
        "hst_min": 35,
        "hst_max": 63,
    },
    "Corn_(maize)___Common_rust_": {
        "nama_id": "Karat daun",
        "penyakit": "Common rust",
        "gejala": "Bintik kecil cokelat kemerahan seperti serbuk karat",
        "waktu": "5-9 minggu",
        "hst_min": 35,
        "hst_max": 63,
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "nama_id": "Hawar daun",
        "penyakit": "Northern Leaf Blight",
        "gejala": "Bercak panjang berbentuk cerutu, abu-abu kecokelatan",
        "waktu": "4-8 minggu",
        "hst_min": 28,
        "hst_max": 56,
    },
    "Corn_(maize)___healthy": {
        "nama_id": "Sehat",
        "penyakit": "Sehat",
        "gejala": "Tidak ada gejala penyakit yang terlihat",
        "waktu": "-",
        "hst_min": None,
        "hst_max": None,
    },
}

# Penyakit di ringkasan yang TIDAK ada di model PlantVillage.
# Jangan dipaksakan sebagai label prediksi Tahap 1.
TIDAK_DIDUKUNG_TAHAP_1 = {
    "Bulai (downy mildew)": {
        "nama_id": "Bulai",
        "gejala": "Garis kuning pucat sejajar tulang daun, tanaman kerdil",
        "waktu": "10-30 HST",
        "catatan": "Butuh data lokal + fine-tuning. Lihat docs/rencana-kerja.md",
    },
}

# Nama folder di data/uji/ -> label model
FOLDER_KE_LABEL = {
    "sehat": "Corn_(maize)___healthy",
    "bercak_abu_abu": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "bercak-daun-abu-abu": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "karat": "Corn_(maize)___Common_rust_",
    "common_rust": "Corn_(maize)___Common_rust_",
    "hawar": "Corn_(maize)___Northern_Leaf_Blight",
    "northern_leaf_blight": "Corn_(maize)___Northern_Leaf_Blight",
}


def info_label(label_en: str) -> dict:
    """Kembalikan info Indonesia untuk sebuah label model."""
    return LABEL_INFO.get(label_en, {
        "nama_id": label_en,
        "penyakit": label_en,
        "gejala": "-",
        "waktu": "-",
        "hst_min": None,
        "hst_max": None,
    })


def nama_indonesia(label_en: str) -> str:
    return info_label(label_en)["nama_id"]
