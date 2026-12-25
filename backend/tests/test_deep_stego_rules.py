"""How the optional steganalysis model is allowed to affect a decision."""

from app.config import Settings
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
