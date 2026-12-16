"""
Load model Tahap 1.

Backend utama: transformers (mesabo/agri-plant-disease-resnet50).
  - Dokumentasi pemuatannya lengkap di Hugging Face.
  - 38 kelas, termasuk 4 kelas jagung.

Backend alternatif: timm ConvNeXt (sesuai ringkasan proyek).
  - timm.create_model("convnext_tiny", pretrained=True, num_classes=4)
  - Ini backbone ImageNet, BUKAN bobot penyakit jagung.
    Tanpa fine-tuning, jangan dipakai untuk klaim akurasi penyakit.
    Fungsinya di sini: kerangka agar Tahap 1-ConvNeXt bisa diganti
    bobot fine-tune sendiri nanti.
"""
from pathlib import Path
from PIL import Image


def load_model(cfg: dict):
    backend = cfg["model"].get("backend", "transformers")

    if backend == "timm":
        return _load_timm(cfg)
    return _load_transformers(cfg)


def _load_transformers(cfg: dict):
    from transformers import AutoModelForImageClassification, AutoImageProcessor

    name = cfg["model"]["name"]
    print(f"Memuat model: {name} (transformers)...")
    try:
        processor = AutoImageProcessor.from_pretrained(name)
    except ValueError as e:
        # TERUKUR 9 Des 2026: transformers 5.27.0 menolak model ini.
        # preprocessor_config.json-nya memakai tipe lawas
        # "ConvNextFeatureExtractor" yang tidak dikenali lagi di transformers 5,
        # sehingga AutoImageProcessor gagal dengan ValueError "Unrecognized
        # image processor". Bobot modelnya sendiri (ResNetForImageClassification,
        # 23,6 jt parameter, 38 kelas) tetap bisa dimuat.
        # Fallback: preprocessing manual dengan nilai persis dari
        # preprocessor_config.json model ini — size shortest_edge 224,
        # crop_pct 0.875 (= resize ke 256 lalu center-crop 224),
        # rescale 1/255, normalisasi mean [0.485, 0.456, 0.406],
        # std [0.229, 0.224, 0.225]. Ini preprocessing ImageNet standar
        # yang sama dengan yang dipakai saat model dilatih.
        print(f"  AutoImageProcessor gagal ({e}) — pakai preprocessing manual.")
        processor = _ManualProcessor()
    model = AutoModelForImageClassification.from_pretrained(name)
    model.eval()
    return {"backend": "transformers", "model": model, "processor": processor}


class _ManualProcessor:
    """Pengganti AutoImageProcessor untuk model lawas.

    Meniru ConvNextFeatureExtractor dari preprocessor_config.json:
    resize sisi terpendek ke 224/0.875 = 256, center-crop 224,
    rescale ke [0,1], normalisasi ImageNet.
    Antarmuka dibuat sama: __call__(images=..., return_tensors="pt")
    mengembalikan {"pixel_values": tensor} seperti processor HF.
    """

    def __init__(self):
        from torchvision import transforms

        self._t = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, images=None, return_tensors=None, **kwargs):
        img = images if not isinstance(images, (list, tuple)) else images[0]
        return {"pixel_values": self._t(img).unsqueeze(0)}


def _load_timm(cfg: dict):
    import timm
    from timm.data import resolve_data_config, create_transform

    arch = cfg["model"].get("timm_model", "convnext_tiny")
    print(f"Memuat model timm: {arch} (PERINGATAN: bobot ImageNet, bukan penyakit jagung)")
    model = timm.create_model(
        arch,
        pretrained=cfg["model"].get("timm_pretrained", True),
        num_classes=cfg["model"].get("timm_num_classes", 4),
    )
    model.eval()
    data_cfg = resolve_data_config({}, model=model)
    transform = create_transform(**data_cfg)
    return {"backend": "timm", "model": model, "processor": transform}


def predict_image(bundle: dict, image_path: str | Path, topk: int = 3) -> list[dict]:
    """Kembalikan top-k prediksi: [{'label': str, 'confidence': float}]"""
    import torch

    image = Image.open(image_path).convert("RGB")

    with torch.no_grad():
        return _predict_no_grad(bundle, image, topk)


def predict_pil(bundle: dict, image: Image.Image, topk: int = 3) -> list[dict]:
    """Sama seperti predict_image, tapi dari objek PIL (mis. crop kotak YOLO).

    Dipakai untuk klasifikasi per kotak: tiap kotak YOLO di-crop dari
    gambar asli, lalu diklasifikasi Tahap 1 tanpa menulis file sementara.
    """
    import torch

    with torch.no_grad():
        return _predict_no_grad(bundle, image.convert("RGB"), topk)


def _predict_no_grad(bundle: dict, image, topk: int) -> list[dict]:
    import torch

    if bundle["backend"] == "transformers":
        processor = bundle["processor"]
        model = bundle["model"]
        inputs = processor(images=image, return_tensors="pt")
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
        top_probs, top_idx = torch.topk(probs, k=min(topk, len(probs)))
        id2label = model.config.id2label
        return [
            {"label": id2label[int(i)], "confidence": float(p)}
            for p, i in zip(top_probs, top_idx)
        ]

    # timm
    transform = bundle["processor"]
    model = bundle["model"]
    tensor = transform(image).unsqueeze(0)
    outputs = model(tensor)
    probs = torch.nn.functional.softmax(outputs, dim=-1)[0]
    top_probs, top_idx = torch.topk(probs, k=min(topk, len(probs)))
    # Label timm di sini hanya indeks, karena belum ada bobot penyakit jagung.
    labels = [
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Common_rust_",
        "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___healthy",
    ]
    return [
        {"label": labels[int(i)] if int(i) < len(labels) else f"class_{int(i)}",
         "confidence": float(p)}
        for p, i in zip(top_probs, top_idx)
    ]
