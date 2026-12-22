import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import precision_recall_curve
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.train import IMAGENET_MEAN, IMAGENET_STD, build_model, select_device


def collect_val_logits(
    model: nn.Module,
    data_dir: Path,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_ds = datasets.Flowers102(root=str(data_dir), split="val", transform=eval_tf, download=True)
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    logits_list = []
    labels_list = []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            logits_list.append(logits.cpu())
            labels_list.append(targets.cpu())

    return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    # Optimize log(T) so T = exp(log_t) stays strictly positive.
    log_t = nn.Parameter(torch.zeros(1))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(logits / torch.exp(log_t), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).item())


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> float:
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels).float()
    boundaries = torch.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(labels)

    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        in_bin = (confidences > lower) & (confidences <= upper)
        count = int(in_bin.sum().item())
        if count == 0:
            continue
        avg_conf = confidences[in_bin].mean().item()
        avg_acc = accuracies[in_bin].mean().item()
        ece += abs(avg_conf - avg_acc) * (count / n)
    return float(ece)


def recommend_threshold(probs: torch.Tensor, labels: torch.Tensor) -> float:
    confidences, predictions = probs.max(dim=1)
    is_correct = predictions.eq(labels).numpy().astype(int)
    scores = confidences.numpy()

    if np.unique(is_correct).size < 2:
        return 0.55

    precision, recall, thresholds = precision_recall_curve(is_correct, scores)
    if len(thresholds) == 0:
        return 0.55

    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
    best_threshold = float(thresholds[int(np.argmax(f1))])
    return float(np.clip(best_threshold, 0.35, 0.85))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit temperature scaling on Flowers102 val logits")
    parser.add_argument("--model", type=Path, default=ROOT_DIR / "ml" / "artifacts" / "model.pt")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "ml" / "artifacts" / "calibration.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "ml" / "data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device()
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    backbone = checkpoint.get("backbone", "resnet18")

    model = build_model(backbone, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])

    logits, labels = collect_val_logits(model, args.data_dir, args.batch_size, args.workers, device)
    criterion = nn.CrossEntropyLoss()

    nll_before = float(criterion(logits, labels).item())
    probs_before = torch.softmax(logits, dim=-1)
    ece_before = compute_ece(probs_before, labels)

    temperature = fit_temperature(logits, labels)
    nll_after = float(criterion(logits / temperature, labels).item())
    probs_after = torch.softmax(logits / temperature, dim=-1)
    ece_after = compute_ece(probs_after, labels)
    threshold = recommend_threshold(probs_after, labels)

    result = {
        "temperature": round(temperature, 4),
        "confidence_threshold": round(threshold, 4),
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "val_samples": int(len(labels)),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
