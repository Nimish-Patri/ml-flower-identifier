import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.train import IMAGENET_MEAN, IMAGENET_STD, build_model

MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
STD_ARR = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]


def preprocess_bytes(raw_bytes: bytes) -> torch.Tensor:
    with Image.open(BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        scale = 256 / min(w, h)
        resized = rgb.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
        rw, rh = resized.size
        left = (rw - 224) // 2
        top = (rh - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normalized = (chw - MEAN_ARR) / STD_ARR
    return torch.from_numpy(normalized)


def load_sample_images(image_dir: Path | None, num_images: int) -> list[bytes]:
    if image_dir is not None:
        paths = [
            p for p in sorted(image_dir.iterdir())
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        if not paths:
            raise ValueError(f"No images found in {image_dir}")
        return [paths[i % len(paths)].read_bytes() for i in range(num_images)]

    rng = np.random.default_rng(42)
    buffers = []
    for _ in range(num_images):
        pixels = rng.integers(0, 256, size=(600, 800, 3), dtype=np.uint8)
        buf = BytesIO()
        Image.fromarray(pixels).save(buf, format="JPEG", quality=90)
        buffers.append(buf.getvalue())
    return buffers


def load_cpu_model(model_path: Path, backbone: str) -> tuple[torch.nn.Module, str]:
    if model_path.exists():
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        resolved_backbone = ckpt.get("backbone", backbone)
        net = build_model(resolved_backbone, pretrained=False)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return net, f"checkpoint ({model_path.name}, {resolved_backbone})"

    net = build_model(backbone, pretrained=False)
    net.eval()
    return net, f"untrained ({backbone})"


def bench_sequential(model: torch.nn.Module, raw_images: list[bytes]) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    preprocess_s = 0.0
    inference_s = 0.0
    with torch.inference_mode():
        for raw in raw_images:
            tp0 = time.perf_counter()
            tensor = preprocess_bytes(raw).unsqueeze(0)
            preprocess_s += time.perf_counter() - tp0

            ti0 = time.perf_counter()
            _ = model(tensor)
            inference_s += time.perf_counter() - ti0
    total_s = time.perf_counter() - t0
    return preprocess_s * 1000, inference_s * 1000, total_s * 1000


def bench_parallel(
    model: torch.nn.Module,
    raw_images: list[bytes],
    workers: int,
) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    tp0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tensors = list(executor.map(preprocess_bytes, raw_images))
    batch = torch.stack(tensors, dim=0)
    preprocess_ms = (time.perf_counter() - tp0) * 1000

    ti0 = time.perf_counter()
    with torch.inference_mode():
        _ = model(batch)
    inference_ms = (time.perf_counter() - ti0) * 1000
    total_ms = (time.perf_counter() - t0) * 1000
    return preprocess_ms, inference_ms, total_ms


def format_row(label: str, n: int, pre_ms: float, inf_ms: float, tot_ms: float) -> str:
    ms_per_img = tot_ms / n
    img_per_sec = n / (tot_ms / 1000.0)
    return (
        f"{label:<14} | pre={pre_ms:7.1f} ms | inf={inf_ms:7.1f} ms | "
        f"total={tot_ms:7.1f} ms | {ms_per_img:6.1f} ms/img | {img_per_sec:6.2f} img/s"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark sequential vs parallel CPU inference")
    parser.add_argument("--model", type=Path, default=ROOT_DIR / "ml" / "artifacts" / "model.pt")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--num-images", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_images = load_sample_images(args.image_dir, args.num_images)
    model, source = load_cpu_model(args.model, args.backbone)
    print(f"Benchmarking {args.num_images} images on CPU | weights={source} | workers={args.workers}")

    # Warm up CPU kernels before timed runs.
    with torch.inference_mode():
        _ = model(torch.zeros(1, 3, 224, 224))

    seq_pre, seq_inf, seq_tot = bench_sequential(model, raw_images)
    par_pre, par_inf, par_tot = bench_parallel(model, raw_images, args.workers)
    speedup = seq_tot / par_tot if par_tot > 0 else 0.0

    print(format_row("Sequential", args.num_images, seq_pre, seq_inf, seq_tot))
    print(format_row("Parallel Batch", args.num_images, par_pre, par_inf, par_tot))
    print(f"Speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
