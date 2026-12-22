from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import time

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from backend.config import (
    ALLOWED_CONTENT_TYPES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_BATCH_SIZE,
    MAX_FILE_BYTES,
    MAX_PREPROCESS_WORKERS,
    RESIZE_SHORTEST,
)
from backend.model import ModelState, decode_predictions, predict_logits

_MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
_STD_ARR = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]


class ValidationError(ValueError):
    pass


def validate_batch_size(count: int) -> None:
    if count < 1:
        raise ValidationError("At least one image file is required")
    if count > MAX_BATCH_SIZE:
        raise ValidationError(f"Batch exceeds maximum of {MAX_BATCH_SIZE} images")


def validate_upload(filename: str, content_type: str | None, data: bytes) -> None:
    label = filename or "upload"
    normalized_type = (content_type or "").split(";")[0].strip().lower()
    if normalized_type not in ALLOWED_CONTENT_TYPES:
        raise ValidationError(f"Unsupported content type '{content_type}' for {label}")
    if len(data) == 0:
        raise ValidationError(f"Empty file: {label}")
    if len(data) > MAX_FILE_BYTES:
        limit_mb = MAX_FILE_BYTES // (1024 * 1024)
        raise ValidationError(f"File '{label}' exceeds {limit_mb} MB limit")
    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(f"Invalid or corrupted image file: {label}") from exc


def preprocess_image(raw_bytes: bytes) -> torch.Tensor:
    with Image.open(BytesIO(raw_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented.mode in ("RGBA", "LA") or (oriented.mode == "P" and "transparency" in oriented.info):
            rgba = oriented.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = oriented.convert("RGB")
        width, height = rgb.size
        scale = RESIZE_SHORTEST / min(width, height)
        resized = rgb.resize(
            (max(IMAGE_SIZE, round(width * scale)), max(IMAGE_SIZE, round(height * scale))),
            Image.Resampling.BILINEAR,
        )
        rw, rh = resized.size
        left = (rw - IMAGE_SIZE) // 2
        top = (rh - IMAGE_SIZE) // 2
        cropped = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0

    chw = np.transpose(arr, (2, 0, 1))
    normalized = (chw - _MEAN_ARR) / _STD_ARR
    return torch.from_numpy(normalized)


def preprocess_sequential(raw_bytes_list: list[bytes]) -> torch.Tensor:
    tensors = [preprocess_image(raw) for raw in raw_bytes_list]
    return torch.stack(tensors, dim=0)


def preprocess_parallel(
    raw_bytes_list: list[bytes],
    max_workers: int = MAX_PREPROCESS_WORKERS,
) -> torch.Tensor:
    worker_count = max(1, min(max_workers, len(raw_bytes_list)))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        tensors = list(executor.map(preprocess_image, raw_bytes_list))
    return torch.stack(tensors, dim=0)


def run_single_prediction(filename: str, raw_bytes: bytes, state: ModelState) -> dict:
    t0 = time.perf_counter()

    tp0 = time.perf_counter()
    tensor = preprocess_image(raw_bytes).unsqueeze(0)
    preprocess_ms = (time.perf_counter() - tp0) * 1000.0

    ti0 = time.perf_counter()
    logits = predict_logits(state, tensor)
    inference_ms = (time.perf_counter() - ti0) * 1000.0

    decoded = decode_predictions(
        logits,
        state.class_names,
        state.temperature,
        state.confidence_threshold,
    )[0]
    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "filename": filename,
        "predictions": decoded["predictions"],
        "is_low_confidence": decoded["is_low_confidence"],
        "timing": {
            "preprocess_ms": round(preprocess_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "total_ms": round(total_ms, 2),
        },
    }


def run_batch_prediction(
    items: list[tuple[str, bytes]],
    mode: str,
    state: ModelState,
    max_workers: int = MAX_PREPROCESS_WORKERS,
) -> dict:
    if mode not in {"parallel", "sequential"}:
        raise ValidationError(f"Unsupported mode: {mode}")

    filenames = [name for name, _ in items]
    raw_list = [raw for _, raw in items]
    t0 = time.perf_counter()

    if mode == "parallel":
        tp0 = time.perf_counter()
        batch_tensor = preprocess_parallel(raw_list, max_workers=max_workers)
        preprocess_ms = (time.perf_counter() - tp0) * 1000.0

        ti0 = time.perf_counter()
        logits = predict_logits(state, batch_tensor)
        inference_ms = (time.perf_counter() - ti0) * 1000.0
    else:
        preprocess_s = 0.0
        inference_s = 0.0
        logits_chunks = []
        for raw in raw_list:
            tp0 = time.perf_counter()
            tensor = preprocess_image(raw).unsqueeze(0)
            preprocess_s += time.perf_counter() - tp0

            ti0 = time.perf_counter()
            logits_chunks.append(predict_logits(state, tensor))
            inference_s += time.perf_counter() - ti0

        preprocess_ms = preprocess_s * 1000.0
        inference_ms = inference_s * 1000.0
        logits = torch.cat(logits_chunks, dim=0)

    decoded = decode_predictions(
        logits,
        state.class_names,
        state.temperature,
        state.confidence_threshold,
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    count = len(items)
    throughput = count / (total_ms / 1000.0) if total_ms > 0 else 0.0

    results = [
        {
            "filename": name,
            "predictions": pred["predictions"],
            "is_low_confidence": pred["is_low_confidence"],
        }
        for name, pred in zip(filenames, decoded)
    ]

    return {
        "count": count,
        "mode": mode,
        "preprocess_ms": round(preprocess_ms, 2),
        "inference_ms": round(inference_ms, 2),
        "total_ms": round(total_ms, 2),
        "throughput_img_per_sec": round(throughput, 2),
        "results": results,
    }
