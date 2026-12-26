"""Deep steganalysis (steganalysis/): present only once a model is trained.

Like the CNN, it only takes part in decisions if its held-out test report meets
a calibration bar, and only on photographs, which is what that report measured.
The bar includes clean photographs that were edited: the model trained so far
called 9 of 9 sharpened and 5 of 9 grainy clean photos hidden, so it advises.
Text it actually recovers is exact, so a recovered injection phrase blocks
regardless (see risk_engine).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from app.detectors import AnalysisContext
from app.patterns import scan_text
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.1.0"
PACKAGE = Path(__file__).resolve().parents[3] / "steganalysis"
MAX_FALSE_ALARM_RATE = 0.10
MIN_MEAN_AUC = 0.80
MAX_FLAT_SHARE = 0.5


def is_photograph(image: Image.Image) -> bool:
    """The test report was measured on photographs. Screenshots, documents and
    drawings are mostly exactly flat, which a camera picture is not."""
    pixels = np.asarray(image.convert("RGB"))
    if min(pixels.shape[:2]) < 2:
        return False
    here = pixels[1:, 1:]
    flat = (here == pixels[1:, :-1]).all(2) & (here == pixels[:-1, 1:]).all(2)
    return float(flat.mean()) < MAX_FLAT_SHARE


def build_deep_detector(model_path: Path | None):
    """The detector, or None when no checkpoint exists."""
    candidate = model_path or PACKAGE / "runs" / "best.pt"
    return DeepStegoDetector(candidate) if candidate.exists() else None


class DeepStegoDetector:
    name = "deep_stego"

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        # A retrained checkpoint must invalidate cached verdicts.
        self.version = f"{VERSION}-{int(model_path.stat().st_mtime)}"
        self._analyser = None
        try:
            report = json.loads(model_path.with_name("test_report.json").read_text())
            self.calibration = {k: report[k] for k in ("mean_auc", "false_alarm_rate")}
        except (OSError, ValueError, KeyError):
            self.calibration = None
        self.advisory = not (
            self.calibration is not None
            and self.calibration["false_alarm_rate"] <= MAX_FALSE_ALARM_RATE
            and self.calibration["mean_auc"] >= MIN_MEAN_AUC
            # False alarms on sharpened, resized or grainy clean photos. A report
            # without this figure does not show the model is safe to let vote.
            and report.get("edited_false_alarm_rate", 1.0) <= MAX_FALSE_ALARM_RATE
        )

    def _load(self):
        if self._analyser is None:
            if str(PACKAGE) not in sys.path:
                sys.path.append(str(PACKAGE))
            from analyse import Analyser

            self._analyser = Analyser(self.model_path, self.model_path.with_name("hider.pt"))
        return self._analyser

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        with Image.open(context.source_path) as image:
            findings = self._load().analyse(image)
            findings["photograph"] = is_photograph(image)
        recovered = findings.get("recovered")
        if recovered:
            recovered["injection_hits"] = [
                {"title": title, "severity": severity, "matched_text": matched[:200]}
                for title, severity, matched in scan_text(recovered["text"])
            ]
        score = findings["highest_tile_score"]
        if not findings["hidden_data_likely"]:
            score = min(score, 0.25)
        findings["calibration"] = self.calibration
        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=round(score, 4),
            advisory=self.advisory or not findings["photograph"],
            findings=findings,
        )
