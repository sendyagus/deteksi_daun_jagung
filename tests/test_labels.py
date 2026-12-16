"""Tes ringan tanpa model / tanpa internet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.labels import FOLDER_KE_LABEL, info_label, nama_indonesia


def test_nama_indonesia():
    assert nama_indonesia("Corn_(maize)___Common_rust_") == "Karat daun"
    assert nama_indonesia("Corn_(maize)___healthy") == "Sehat"
    assert nama_indonesia("Corn_(maize)___Northern_Leaf_Blight") == "Hawar daun"


def test_folder_mapping():
    assert FOLDER_KE_LABEL["karat"] == "Corn_(maize)___Common_rust_"
    assert FOLDER_KE_LABEL["sehat"] == "Corn_(maize)___healthy"


def test_info_lengkap():
    info = info_label("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")
    assert info["nama_id"] == "Bercak daun abu-abu"
    assert "abu-abu" in info["gejala"]
