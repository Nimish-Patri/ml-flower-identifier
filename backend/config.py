import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "ml" / "artifacts")))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ARTIFACTS_DIR / "model.pt")))
CALIBRATION_PATH = Path(os.getenv("CALIBRATION_PATH", str(ARTIFACTS_DIR / "calibration.json")))
FRONTEND_DIST_DIR = Path(os.getenv("FRONTEND_DIST_DIR", str(PROJECT_ROOT / "frontend" / "dist")))

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_BATCH_SIZE = 30
ALLOWED_CONTENT_TYPES = frozenset({
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/gif",
    "image/tiff",
})

IMAGE_SIZE = 224
RESIZE_SHORTEST = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_TEMPERATURE = 1.0
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))
MAX_PREPROCESS_WORKERS = min(8, max(2, os.cpu_count() or 4))
