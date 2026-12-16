"""Baca config.yaml dan sediakan nilai default yang aman."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"

DEFAULTS = {
    "model": {
        "name": "mesabo/agri-plant-disease-resnet50",
        "backend": "transformers",
        "timm_model": "convnext_tiny",
        "timm_pretrained": True,
        "timm_num_classes": 4,
        "timm_hf_repo": "Luna-Skywalker/corn_dtect",
        "confidence_threshold": 0.60,
        "topk": 3,
    },
    "webcam": {"camera_index": 0, "interval_sec": 1.0, "width": 640, "height": 480},
    "yolo": {"weights": "models/yolov8n.pt", "conf": 0.25, "imgsz": 640, "camera_index": 0},
    "app": {"host": "127.0.0.1", "port": 5000},
    "paths": {
        "data_contoh": "data/contoh",
        "data_lapangan": "data/lapangan",
        "data_uji": "data/uji",
        "results": "results",
    },
    "foto_hst_min": 21,
    "foto_hst_max": 56,
}


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else CONFIG_PATH
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in DEFAULTS.items()}
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        for key, val in user.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg
