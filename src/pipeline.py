"""Unified inference pipeline for Corn Leaf Disease Detection.

Combines two complementary models into a single diagnostic pipeline:
1. Stage 1 (Object Detection): YOLOv8n (`models/best.pt`) for localized
   detection of `karat` (Common Rust), `bercak_abu_abu` (Gray Leaf Spot),
   and `hawar` (Blight).
2. Stage 2 (Binary Classification): `mesabo/agri-plant-disease-resnet50`
   feature extractor + logistic head (`models/bulai_classifier/bulai_head.npz`)
   for detecting `bulai` (Downy Mildew) vs `bukan_bulai`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


DISEASE_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "karat": (230, 126, 34),           # Orange
    "bercak_abu_abu": (155, 89, 182),  # Purple
    "hawar": (231, 76, 60),            # Red
    "bulai": (241, 196, 15),           # Yellow/Gold
}


@dataclass
class Detection:
    """Single bounding-box detection from YOLOv8n."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass
class DiagnosisResult:
    """Unified output combining YOLOv8n detections and Bulai classification."""

    detections: list[Detection] = field(default_factory=list)
    bulai_probability: float = 0.0
    bulai_threshold: float = 0.8
    is_bulai: bool = False
    primary_diagnosis: str = "sehat_atau_tidak_terdeteksi"
    detected_diseases: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_diagnosis": self.primary_diagnosis,
            "detected_diseases": self.detected_diseases,
            "is_bulai": self.is_bulai,
            "bulai_probability": round(self.bulai_probability, 4),
            "bulai_threshold": self.bulai_threshold,
            "detections": [
                {
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "confidence": round(d.confidence, 4),
                    "bbox_xyxy": [round(v, 2) for v in d.bbox_xyxy],
                }
                for d in self.detections
            ],
            "summary": self.summary,
        }


class BulaiClassifier:
    """Binary classifier for Downy Mildew (`bulai` vs `bukan_bulai`)."""

    def __init__(self, head_path: str | Path, device: str | None = None) -> None:
        self.head_path = Path(head_path)
        if not self.head_path.exists():
            raise FileNotFoundError(f"Bulai head weights not found: {self.head_path}")

        data = np.load(self.head_path, allow_pickle=True)
        self.coef = data["coef"].astype(np.float64)
        self.intercept = data["intercept"].astype(np.float64)
        self.scaler_mean = data["scaler_mean"].astype(np.float64)
        self.scaler_scale = data["scaler_scale"].astype(np.float64)
        self.default_threshold = float(data["threshold"][0])
        self.classes = [str(c) for c in data["classes"]]
        self.backbone_name = str(data["backbone"][0])
        self.feature_dim = int(data["feature_dim"][0])

        self._device = device
        self._processor: Any = None
        self._backbone: Any = None

    def _ensure_backbone(self) -> None:
        if self._backbone is not None:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise ImportError(
                "PyTorch and transformers are required for Bulai feature extraction. "
                "Install them via `pip install -r requirements.txt`."
            ) from exc

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._processor = AutoImageProcessor.from_pretrained(self.backbone_name)
        self._backbone = AutoModel.from_pretrained(self.backbone_name)
        self._backbone.to(self._device)
        self._backbone.eval()

    def extract_features(self, image: Image.Image) -> np.ndarray:
        """Extract 2048-dim pooled embedding from the ResNet50 backbone."""
        import torch

        self._ensure_backbone()
        rgb_image = image.convert("RGB")
        inputs = self._processor(images=rgb_image, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._backbone(**inputs)
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                emb = outputs.pooler_output.flatten(1)
            else:
                emb = outputs.last_hidden_state.mean(dim=(-2, -1))
        return emb.cpu().numpy().astype(np.float64)

    def predict(
        self, image: Image.Image, threshold: float | None = None
    ) -> tuple[float, bool]:
        """Return (bulai_probability, is_bulai)."""
        thresh = self.default_threshold if threshold is None else float(threshold)
        features = self.extract_features(image)
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected feature dim {self.feature_dim}, got {features.shape[-1]}"
            )

        safe_scale = np.where(self.scaler_scale == 0, 1.0, self.scaler_scale)
        scaled = (features - self.scaler_mean) / safe_scale
        logit = float((scaled @ self.coef.T + self.intercept).squeeze())
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0))))
        return prob, prob >= thresh


class CornDiseasePipeline:
    """Unified corn leaf disease detector & classifier (4 diseases total)."""

    def __init__(
        self,
        yolo_weights: str | Path = "models/best.pt",
        bulai_head: str | Path = "models/bulai_classifier/bulai_head.npz",
        device: str | None = None,
    ) -> None:
        self.yolo_weights = Path(yolo_weights)
        self.bulai_head = Path(bulai_head)
        self.device = device

        if not self.yolo_weights.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.yolo_weights}")

        self._yolo: Any = None
        self._bulai = BulaiClassifier(self.bulai_head, device=device)

    def _ensure_yolo(self) -> None:
        if self._yolo is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for Stage 1 YOLO detection. "
                "Install it via `pip install -r requirements.txt`."
            ) from exc
        self._yolo = YOLO(str(self.yolo_weights))

    @property
    def bulai_threshold(self) -> float:
        return self._bulai.default_threshold

    def predict(
        self,
        image_input: str | Path | Image.Image | np.ndarray,
        yolo_conf: float = 0.25,
        yolo_iou: float = 0.45,
        bulai_threshold: float | None = None,
    ) -> tuple[DiagnosisResult, np.ndarray]:
        """Run both models and return (DiagnosisResult, annotated_rgb_image)."""
        pil_img = _to_pil_rgb(image_input)
        thresh = self._bulai.default_threshold if bulai_threshold is None else bulai_threshold

        # Stage 1: YOLOv8n detection (karat, bercak_abu_abu, hawar)
        self._ensure_yolo()
        yolo_results = self._yolo.predict(
            source=pil_img,
            conf=yolo_conf,
            iou=yolo_iou,
            verbose=False,
        )

        detections: list[Detection] = []
        if yolo_results:
            res = yolo_results[0]
            names = res.names
            if res.boxes is not None:
                for box in res.boxes:
                    cls_id = int(box.cls.item())
                    conf = float(box.conf.item())
                    xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
                    detections.append(
                        Detection(
                            class_id=cls_id,
                            class_name=str(names.get(cls_id, cls_id)),
                            confidence=conf,
                            bbox_xyxy=xyxy,  # type: ignore[arg-type]
                        )
                    )

        # Stage 2: Bulai binary classification
        bulai_prob, is_bulai = self._bulai.predict(pil_img, threshold=thresh)

        result = _build_diagnosis(
            detections=detections,
            bulai_prob=bulai_prob,
            bulai_threshold=thresh,
            is_bulai=is_bulai,
        )
        annotated = render_annotations(pil_img, result)
        return result, annotated


def _to_pil_rgb(image_input: str | Path | Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image_input, (str, Path)):
        return Image.open(image_input).convert("RGB")
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, np.ndarray):
        return Image.fromarray(image_input).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def _build_diagnosis(
    detections: list[Detection],
    bulai_prob: float,
    bulai_threshold: float,
    is_bulai: bool,
) -> DiagnosisResult:
    yolo_classes_ordered = list(
        dict.fromkeys(
            d.class_name for d in sorted(detections, key=lambda x: x.confidence, reverse=True)
        )
    )
    detected_diseases = (["bulai"] if is_bulai else []) + yolo_classes_ordered

    if is_bulai and yolo_classes_ordered:
        primary = f"bulai + {', '.join(yolo_classes_ordered)}"
        summary = (
            f"Terdeteksi indikasi Bulai (probabilitas {bulai_prob:.1%} >= {bulai_threshold:.0%}) "
            f"serta lesi {', '.join(yolo_classes_ordered)} ({len(detections)} kotak deteksi)."
        )
    elif is_bulai:
        primary = "bulai"
        summary = (
            f"Terdeteksi penyakit Bulai (probabilitas {bulai_prob:.1%} >= {bulai_threshold:.0%}). "
            "Tidak ada lesi karat/bercak/hawar yang terdeteksi oleh YOLOv8."
        )
    elif yolo_classes_ordered:
        primary = yolo_classes_ordered[0]
        summary = (
            f"Terdeteksi {', '.join(yolo_classes_ordered)} ({len(detections)} kotak deteksi). "
            f"Status Bulai: negatif ({bulai_prob:.1%} < {bulai_threshold:.0%})."
        )
    else:
        primary = "sehat_atau_tidak_terdeteksi"
        summary = (
            f"Tidak ada penyakit yang terdeteksi (Bulai {bulai_prob:.1%} < {bulai_threshold:.0%}, "
            "0 deteksi YOLOv8)."
        )

    return DiagnosisResult(
        detections=detections,
        bulai_probability=bulai_prob,
        bulai_threshold=bulai_threshold,
        is_bulai=is_bulai,
        primary_diagnosis=primary,
        detected_diseases=detected_diseases,
        summary=summary,
    )


def render_annotations(image: Image.Image, result: DiagnosisResult) -> np.ndarray:
    """Draw YOLOv8 bounding boxes and a Bulai status banner onto an RGB numpy array."""
    canvas = np.array(image.convert("RGB")).copy()
    h, w = canvas.shape[:2]

    for det in result.detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        color = DISEASE_COLORS_RGB.get(det.class_name, (46, 204, 113))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(y1 - 6, th + 6)
        cv2.rectangle(
            canvas,
            (x1, y_text - th - 4),
            (min(x1 + tw + 8, w), y_text + baseline),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 4, y_text - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    banner_color = (211, 84, 0) if result.is_bulai else (39, 174, 96)
    banner_text = (
        f"Bulai: POSITIF ({result.bulai_probability:.1%})"
        if result.is_bulai
        else f"Bulai: Negatif ({result.bulai_probability:.1%})"
    )
    cv2.rectangle(canvas, (0, 0), (w, 34), banner_color, -1)
    cv2.putText(
        canvas,
        banner_text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas
