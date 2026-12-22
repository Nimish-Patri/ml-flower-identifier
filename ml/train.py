import argparse
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.flowers102_names import FLOWERS102_NAMES

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NUM_CLASSES = len(FLOWERS102_NAMES)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_model(backbone: str, pretrained: bool = True) -> nn.Module:
    if backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
    elif backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        net = models.resnet50(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
    return net


def build_loaders(
    data_dir: Path,
    batch_size: int,
    workers: int,
    split_mode: str = "large",
) -> dict[str, DataLoader]:
    train_tf, eval_tf = build_transforms()
    # Flowers102's official "test" split has 6,149 images vs 1,020 in "train".
    # "large" mode trains on the 6,149 split and evaluates on the 1,020 split with zero leakage.
    if split_mode == "large":
        split_map = {"train": ("test", train_tf, True), "val": ("val", eval_tf, False), "test": ("train", eval_tf, False)}
    else:
        split_map = {"train": ("train", train_tf, True), "val": ("val", eval_tf, False), "test": ("test", eval_tf, False)}

    loaders = {}
    for role, (tv_split, tf, shuffle) in split_map.items():
        ds = datasets.Flowers102(root=str(data_dir), split=tv_split, transform=tf, download=True)
        loaders[role] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def topk_correct(logits: torch.Tensor, targets: torch.Tensor, k: int) -> int:
    topk = logits.topk(k, dim=1).indices
    return int(topk.eq(targets.unsqueeze(1)).any(dim=1).sum().item())


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_top1 = 0
    total_top3 = 0
    total_samples = 0

    ctx = torch.enable_grad() if training else torch.inference_mode()
    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_top1 += topk_correct(logits, targets, 1)
            total_top3 += topk_correct(logits, targets, 3)
            total_samples += batch_size

    return total_loss / total_samples, total_top1 / total_samples, total_top3 / total_samples


def save_checkpoint(
    path: Path,
    model: nn.Module,
    backbone: str,
    val_top1: float,
    val_top3: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "backbone": backbone,
        "num_classes": NUM_CLASSES,
        "class_names": FLOWERS102_NAMES,
        "image_size": 224,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "val_top1": round(val_top1, 4),
        "val_top3": round(val_top3, 4),
        "state_dict": cpu_state,
    }
    torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet on Flowers102")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument("--split-mode", choices=["large", "official"], default="large")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "ml" / "data")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "ml" / "artifacts" / "model.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device()
    print(f"Device: {device} | Backbone: {args.backbone} | Split mode: {args.split_mode}")

    loaders = build_loaders(args.data_dir, args.batch_size, args.workers, args.split_mode)
    model = build_model(args.backbone, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    # Lower LR on pretrained convolutional blocks, higher LR on fresh classification head.
    backbone_params = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    head_params = list(model.fc.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_top1 = -1.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_top1, tr_top3 = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_top1, va_top3 = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()

        marker = ""
        if va_top1 > best_val_top1:
            best_val_top1 = va_top1
            save_checkpoint(args.output, model, args.backbone, va_top1, va_top3)
            marker = " *saved*"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss={tr_loss:.4f} top1={tr_top1:.3f} top3={tr_top3:.3f} | "
            f"val loss={va_loss:.4f} top1={va_top1:.3f} top3={va_top3:.3f}{marker}"
        )

    best_ckpt = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    te_loss, te_top1, te_top3 = run_epoch(model, loaders["test"], criterion, device)
    print(f"Test | loss={te_loss:.4f} top1={te_top1:.3f} top3={te_top3:.3f}")


if __name__ == "__main__":
    main()
