import asyncio
from io import BytesIO
import unittest

from fastapi import HTTPException, UploadFile
import numpy as np
from PIL import Image
import torch
from torch import nn

from backend.config import MAX_BATCH_SIZE, MAX_FILE_BYTES
from backend.main import app, classes, health, predict_batch, predict_single
from backend.model import (
    ModelState,
    apply_temperature_scaling,
    decode_predictions,
)
from backend.pipeline import (
    ValidationError,
    preprocess_parallel,
    preprocess_sequential,
    run_batch_prediction,
    validate_batch_size,
    validate_upload,
)
from ml.flowers102_names import FLOWERS102_NAMES


def _make_image_bytes(
    size: tuple[int, int] = (320, 240),
    mode: str = "RGB",
    fmt: str = "PNG",
    seed: int = 0,
) -> bytes:
    rng = np.random.default_rng(seed)
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    shape = (size[1], size[0]) if channels == 1 else (size[1], size[0], channels)
    arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format=fmt)
    return buf.getvalue()


class _DeterministicModel(nn.Module):
    def __init__(self, num_classes: int = 102):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        means = x.mean(dim=(1, 2, 3)).unsqueeze(1)
        base = torch.linspace(-1.0, 2.0, steps=self.num_classes).unsqueeze(0)
        return base.repeat(x.size(0), 1) + means


class BackendValidationTests(unittest.TestCase):
    def test_valid_images_pass_validation(self):
        for mode, fmt, ctype in [
            ("RGB", "JPEG", "image/jpeg"),
            ("RGBA", "PNG", "image/png"),
            ("L", "PNG", "image/png"),
        ]:
            raw = _make_image_bytes(mode=mode, fmt=fmt, seed=1)
            validate_upload(f"sample.{fmt.lower()}", ctype, raw)

    def test_invalid_content_type_rejected(self):
        raw = _make_image_bytes()
        with self.assertRaises(ValidationError):
            validate_upload("notes.txt", "text/plain", raw)

    def test_empty_file_rejected(self):
        with self.assertRaises(ValidationError):
            validate_upload("empty.png", "image/png", b"")

    def test_corrupted_bytes_rejected(self):
        with self.assertRaises(ValidationError):
            validate_upload("broken.jpg", "image/jpeg", b"not-a-real-image")

    def test_oversized_file_rejected(self):
        oversized = b"\x00" * (MAX_FILE_BYTES + 1)
        with self.assertRaises(ValidationError):
            validate_upload("huge.png", "image/png", oversized)

    def test_batch_limit_enforced(self):
        with self.assertRaises(ValidationError):
            validate_batch_size(0)
        validate_batch_size(1)
        validate_batch_size(MAX_BATCH_SIZE)
        with self.assertRaises(ValidationError):
            validate_batch_size(MAX_BATCH_SIZE + 1)


class CalibrationAndConfidenceTests(unittest.TestCase):
    def test_temperature_scaling_flattens_and_sharpens(self):
        logits = torch.tensor([[3.0, 1.0, 0.2, -0.5]])
        p_unit = apply_temperature_scaling(logits, 1.0)
        p_warm = apply_temperature_scaling(logits, 2.5)
        p_cool = apply_temperature_scaling(logits, 0.5)

        self.assertAlmostEqual(float(p_unit.sum().item()), 1.0, places=5)
        self.assertAlmostEqual(float(p_warm.sum().item()), 1.0, places=5)
        self.assertAlmostEqual(float(p_cool.sum().item()), 1.0, places=5)

        self.assertLess(float(p_warm.max().item()), float(p_unit.max().item()))
        self.assertGreater(float(p_cool.max().item()), float(p_unit.max().item()))

    def test_non_positive_temperature_raises(self):
        logits = torch.tensor([[1.0, 0.0]])
        with self.assertRaises(ValueError):
            apply_temperature_scaling(logits, 0.0)
        with self.assertRaises(ValueError):
            apply_temperature_scaling(logits, -1.5)

    def test_low_confidence_flagging_and_top3_order(self):
        names = ["Rose", "Lotus", "Sunflower", "Daisy"]
        confident_logits = torch.tensor([[6.0, 0.5, 0.2, -1.0]])
        uncertain_logits = torch.tensor([[0.4, 0.3, 0.2, 0.1]])

        high = decode_predictions(confident_logits, names, temperature=1.0, threshold=0.55)[0]
        low = decode_predictions(uncertain_logits, names, temperature=1.0, threshold=0.55)[0]

        self.assertFalse(high["is_low_confidence"])
        self.assertTrue(low["is_low_confidence"])
        self.assertEqual(len(high["predictions"]), 3)
        self.assertEqual([p["species"] for p in high["predictions"]], ["Rose", "Lotus", "Sunflower"])
        self.assertGreaterEqual(high["predictions"][0]["confidence"], high["predictions"][1]["confidence"])


class PreprocessingParityTests(unittest.TestCase):
    def test_sequential_and_parallel_preprocessing_match(self):
        raw_images = [
            _make_image_bytes(size=(300, 200), mode="RGB", fmt="JPEG", seed=1),
            _make_image_bytes(size=(200, 400), mode="RGBA", fmt="PNG", seed=2),
            _make_image_bytes(size=(256, 256), mode="L", fmt="PNG", seed=3),
            _make_image_bytes(size=(500, 350), mode="RGB", fmt="PNG", seed=4),
        ]
        seq_tensor = preprocess_sequential(raw_images)
        par_tensor = preprocess_parallel(raw_images, max_workers=4)

        self.assertEqual(seq_tensor.shape, (4, 3, 224, 224))
        self.assertEqual(par_tensor.shape, (4, 3, 224, 224))
        self.assertTrue(torch.allclose(seq_tensor, par_tensor, atol=1e-6))

    def test_batch_modes_produce_identical_predictions(self):
        state = ModelState(
            loaded=True,
            model=_DeterministicModel(len(FLOWERS102_NAMES)),
            backbone="resnet18",
            device="cpu",
            temperature=1.4,
            confidence_threshold=0.55,
            class_names=list(FLOWERS102_NAMES),
        )
        items = [
            ("a.png", _make_image_bytes(seed=10)),
            ("b.png", _make_image_bytes(mode="RGBA", seed=11)),
            ("c.png", _make_image_bytes(mode="L", seed=12)),
        ]
        par = run_batch_prediction(items, "parallel", state, max_workers=3)
        seq = run_batch_prediction(items, "sequential", state, max_workers=3)

        self.assertEqual(par["count"], 3)
        self.assertEqual(seq["count"], 3)
        self.assertEqual(par["results"], seq["results"])
        self.assertGreater(par["throughput_img_per_sec"], 0)
        self.assertGreater(seq["throughput_img_per_sec"], 0)


class ApiBehaviorTests(unittest.TestCase):
    def setUp(self):
        self._prev_state = getattr(app.state, "model", None)
        app.state.model = ModelState(
            loaded=False,
            model=None,
            backbone=None,
            device="cpu",
            temperature=1.0,
            confidence_threshold=0.55,
            class_names=list(FLOWERS102_NAMES),
        )

    def tearDown(self):
        app.state.model = self._prev_state

    def test_health_and_classes_when_unloaded(self):
        h = health()
        self.assertFalse(h["loaded"])
        self.assertEqual(h["num_classes"], 102)

        c = classes()
        self.assertEqual(c["count"], 102)
        self.assertEqual(len(c["classes"]), 102)

    def test_predict_returns_503_when_unloaded(self):
        upload = UploadFile(
            filename="flower.png",
            file=BytesIO(_make_image_bytes()),
            headers={"content-type": "image/png"},
        )
        with self.assertRaises(HTTPException) as ctx_single:
            asyncio.run(predict_single(file=upload))
        self.assertEqual(ctx_single.exception.status_code, 503)

        with self.assertRaises(HTTPException) as ctx_batch:
            asyncio.run(predict_batch(files=[upload], mode="parallel"))
        self.assertEqual(ctx_batch.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
