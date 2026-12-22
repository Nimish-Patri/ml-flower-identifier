from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from backend.config import (
    CALIBRATION_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_TEMPERATURE,
    MODEL_PATH,
)
from ml.flowers102_names import FLOWERS102_NAMES


@dataclass(frozen=True)
class ModelState:
    loaded: bool
    model: nn.Module | None
    backbone: str | None
    device: str
    temperature: float
    confidence_threshold: float
    class_names: list[str]


def _build_backbone(backbone: str, num_classes: int) -> nn.Module:
    if backbone == "resnet18":
        net = models.resnet18(weights=None)
    elif backbone == "resnet50":
        net = models.resnet50(weights=None)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    # Phase 2: Grad-CAM heatmap overlay targeting layer4 of ResNet18.
    return net


def _load_calibration(calibration_path: Path) -> tuple[float, float]:
    if not calibration_path.exists():
        return DEFAULT_TEMPERATURE, DEFAULT_CONFIDENCE_THRESHOLD
    data = json.loads(calibration_path.read_text(encoding="utf-8"))
    temperature = float(data.get("temperature", DEFAULT_TEMPERATURE))
    threshold = float(data.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    if temperature <= 0:
        raise ValueError("Calibrated temperature must be positive")
    return temperature, threshold


def load_model_state(
    model_path: Path = MODEL_PATH,
    calibration_path: Path = CALIBRATION_PATH,
) -> ModelState:
    temperature, threshold = _load_calibration(calibration_path)
    if not model_path.exists():
        return ModelState(
            loaded=False,
            model=None,
            backbone=None,
            device="cpu",
            temperature=temperature,
            confidence_threshold=threshold,
            class_names=list(FLOWERS102_NAMES),
        )

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    backbone = str(checkpoint.get("backbone", "resnet18"))
    class_names = list(checkpoint.get("class_names", FLOWERS102_NAMES))
    num_classes = int(checkpoint.get("num_classes", len(class_names)))

    net = _build_backbone(backbone, num_classes)
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()

    with torch.inference_mode():
        _ = net(torch.zeros(1, 3, 224, 224))

    return ModelState(
        loaded=True,
        model=net,
        backbone=backbone,
        device="cpu",
        temperature=temperature,
        confidence_threshold=threshold,
        class_names=class_names,
    )


def predict_logits(state: ModelState, batch_tensor: torch.Tensor) -> torch.Tensor:
    if not state.loaded or state.model is None:
        raise RuntimeError("Model artifacts are not loaded")
    with torch.inference_mode():
        return state.model(batch_tensor)


def apply_temperature_scaling(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("Temperature must be greater than 0")
    return torch.softmax(logits / temperature, dim=-1)


def decode_predictions(
    logits: torch.Tensor,
    class_names: list[str],
    temperature: float,
    threshold: float,
    top_k: int = 3,
) -> list[dict]:
    probs = apply_temperature_scaling(logits, temperature)
    k = min(top_k, probs.shape[-1])
    top_probs, top_indices = torch.topk(probs, k=k, dim=-1)

    decoded = []
    for row_probs, row_indices in zip(top_probs.tolist(), top_indices.tolist()):
        predictions = [
            {
                "species": class_names[idx],
                "confidence": round(float(prob), 4),
            }
            for prob, idx in zip(row_probs, row_indices)
        ]
        top_confidence = predictions[0]["confidence"] if predictions else 0.0
        decoded.append({
            "predictions": predictions,
            "is_low_confidence": top_confidence < threshold,
        })
    return decoded
