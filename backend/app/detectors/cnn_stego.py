"""Module 4: CNN steganalysis classifier.

Design notes (each of these was a mistake in the first version):

* Native pixels, never resized. Embedding lives in +-1 changes to individual
  pixel values; any interpolation (the original version resized to 128x128)
  averages that away before the network ever sees it. Inference instead takes
  native-resolution 128x128 crops on a grid and averages their logits.
* Fixed high-pass front end. A network fed raw pixels spends its capacity on
  image content (edges, objects) that is irrelevant to detection. Fixed
  residual filters (a Ye-Net/SRM-style bank) cancel the content and leave the
  noise floor where embedding shows up -- the standard trick in the
  steganalysis CNN literature.
* No early pooling, then global average pooling, so the network is
  resolution-agnostic and doesn't localise on a payload's position.

Until a checkpoint has been trained (scripts/train_cnn.py) this detector
reports itself as unavailable rather than failing the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from app.detectors import AnalysisContext, UnavailableDetector
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.3.0"
INPUT_SIZE = 128  # native-resolution crop edge, in pixels
MAX_CROPS = 9
# A checkpoint only drives decisions if it generalised to photographs it never
# trained on: false-positive rate on the held-out validation photo at most
# MAX_CALIBRATION_FPR and detection rate at least MIN_CALIBRATION_TPR.
MAX_CALIBRATION_FPR = 0.10
MIN_CALIBRATION_TPR = 0.80


def _highpass_kernels() -> torch.Tensor:
    kv = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ) / 12.0
    laplace = np.zeros((5, 5), dtype=np.float32)
    laplace[1:4, 1:4] = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0
    horizontal = np.zeros((5, 5), dtype=np.float32)
    horizontal[2, 2], horizontal[2, 3] = -1.0, 1.0
    return torch.from_numpy(np.stack([kv, laplace, horizontal]))  # (3, 5, 5)


class StegoCNN(nn.Module):
    def __init__(self, width: int = 24) -> None:
        super().__init__()
        # 3 fixed kernels applied to each of R, G, B independently -> 9 residual maps.
        self.highpass = nn.Conv2d(3, 9, 5, padding=2, groups=3, bias=False)
        weights = _highpass_kernels().unsqueeze(1).repeat(3, 1, 1, 1)  # (9, 1, 5, 5)
        self.highpass.weight.data.copy_(weights)
        self.highpass.weight.requires_grad_(False)
        self.clip = nn.Hardtanh(-4.0, 4.0)  # truncation: bounds the effect of strong edges

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(9, width),
            block(width, width),
            nn.AvgPool2d(2),
            block(width, width * 2),
            nn.AvgPool2d(2),
            block(width * 2, width * 4),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(width * 4, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 3, H, W) with pixel values on the 0-255 scale."""
        return self.classifier(self.features(self.clip(self.highpass(x))))


def image_to_crops(rgb: np.ndarray, size: int = INPUT_SIZE, max_crops: int = MAX_CROPS) -> torch.Tensor:
    """Native-resolution crops on an even grid. Images smaller than one crop
    are reflect-padded (never resized). Returns (N, 3, size, size), 0-255."""
    height, width = rgb.shape[:2]
    if height < size or width < size:
        rgb = np.pad(
            rgb,
            ((0, max(0, size - height)), (0, max(0, size - width)), (0, 0)),
            mode="reflect" if min(height, width) > 1 else "edge",
        )
        height, width = rgb.shape[:2]
    per_axis = max(1, int(np.floor(np.sqrt(max_crops))))
    ys = np.linspace(0, height - size, per_axis).round().astype(int)
    xs = np.linspace(0, width - size, per_axis).round().astype(int)
    crops = [rgb[y : y + size, x : x + size] for y in ys for x in xs]
    batch = np.stack(crops).astype(np.float32)  # (N, H, W, 3)
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


def build_cnn_detector(model_path: Path | None):
    candidate = model_path or Path(__file__).resolve().parents[2] / "models" / "stego_cnn.pt"
    if not candidate.exists():
        return UnavailableDetector(
            name="cnn_stego",
            reason=(
                f"No trained model found at {candidate}. Run "
                "scripts/generate_dataset.py then scripts/train_cnn.py to enable this detector."
            ),
        )
    return CnnStegoDetector(candidate)


class CnnStegoDetector:
    name = "cnn_stego"
    version = VERSION

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._model: StegoCNN | None = None
        self.calibration = self._read_calibration(model_path)
        # No calibration record is treated the same as a failed one: an
        # unvalidated model must not be able to block or flag anything.
        self.advisory = not (
            self.calibration is not None
            and self.calibration.get("val_fpr", 1.0) <= MAX_CALIBRATION_FPR
            and self.calibration.get("val_tpr", 0.0) >= MIN_CALIBRATION_TPR
        )

    @staticmethod
    def _read_calibration(model_path: Path) -> dict | None:
        import json

        path = model_path.with_suffix(".calibration.json")
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    def _load(self) -> StegoCNN:
        if self._model is None:
            model = StegoCNN()
            state = torch.load(self.model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self._model = model
        return self._model

    def predict(self, rgb: np.ndarray) -> tuple[float, int]:
        model = self._load()
        crops = image_to_crops(rgb)
        with torch.no_grad():
            logits = model(crops).squeeze(1)
        return float(torch.sigmoid(logits.mean()).item()), int(crops.shape[0])

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        with Image.open(context.source_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        probability, crop_count = self.predict(rgb)

        findings = {
            "stego_probability": round(probability, 4),
            "crops_evaluated": crop_count,
            "calibration": self.calibration,
            "advisory_reason": (
                None
                if not self.advisory
                else "This checkpoint did not meet the held-out calibration bar "
                f"(false positives <= {MAX_CALIBRATION_FPR:.0%}, detection >= {MIN_CALIBRATION_TPR:.0%} "
                "on a photograph it never trained on), so its score is not used in the decision."
            ),
            "model_path": str(self.model_path),
            "interpretation": (
                "Probability the image carries embedding noise, from a CNN that sees native "
                "pixels through a fixed high-pass filter bank (never a resized copy). "
                "Averaged over up to nine native-resolution 128x128 crops."
            ),
        }
        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=round(probability, 4),
            advisory=self.advisory,
            findings=findings,
        )
