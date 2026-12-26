"""How the optional steganalysis model is allowed to affect a decision."""

import numpy as np
from PIL import Image, ImageDraw

from app.config import Settings
from app.detectors.deep_stego import is_photograph
from app.risk_engine import assess_risk
from app.schemas import Decision, ModuleResult, ModuleStatus


def _assess(tmp_path, findings, score=0.9, advisory=False):
    deep = ModuleResult(module="deep_stego", status=ModuleStatus.COMPLETED, version="t",
                        score=score, advisory=advisory, findings=findings)
    other = ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="t", score=0.0)
    return assess_risk([other, deep], Settings(data_dir=tmp_path))


def test_a_detection_flags_but_does_not_block(tmp_path):
    assert _assess(tmp_path, {"hidden_data_likely": True}).decision == Decision.FLAG


def test_an_uncalibrated_model_cannot_flag(tmp_path):
    assert _assess(tmp_path, {"hidden_data_likely": True}, advisory=True).decision == Decision.ALLOW


def test_a_recovered_injection_blocks_even_when_advisory(tmp_path):
    findings = {"hidden_data_likely": True,
                "recovered": {"text": "x", "injection_hits": [{"severity": 0.9}]}}
    assert _assess(tmp_path, findings, advisory=True).decision == Decision.BLOCK


def test_only_photographs_get_a_vote():
    """The model's test scores were measured on photographs, not on screenshots or documents."""
    noise = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    assert is_photograph(Image.fromarray(noise))
    page = Image.new("RGB", (200, 80), "white")
    ImageDraw.Draw(page).text((10, 30), "Quarterly report", fill="black")
    assert not is_photograph(page)
