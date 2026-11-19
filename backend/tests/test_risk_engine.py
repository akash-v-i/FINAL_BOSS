from app.config import Settings
from app.risk_engine import assess_risk
from app.schemas import Decision, ModuleResult, ModuleStatus, RiskLevel


def _settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path)


def test_all_low_scores_are_safe(tmp_path):
    modules = [
        ModuleResult(module="ocr_injection", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="v", score=0.1),
        ModuleResult(module="dct_analysis", status=ModuleStatus.COMPLETED, version="v", score=0.05),
    ]
    risk = assess_risk(modules, _settings(tmp_path))
    assert risk.risk_level == RiskLevel.SAFE
    assert risk.decision == Decision.ALLOW


def test_high_ocr_hit_pushes_to_malicious(tmp_path):
    modules = [
        ModuleResult(module="ocr_injection", status=ModuleStatus.COMPLETED, version="v", score=1.0),
        ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="v", score=0.9),
        ModuleResult(module="dct_analysis", status=ModuleStatus.COMPLETED, version="v", score=0.8),
    ]
    risk = assess_risk(modules, _settings(tmp_path))
    assert risk.risk_level == RiskLevel.MALICIOUS
    assert risk.decision == Decision.BLOCK


def test_confirmed_metadata_injection_overrides_dilution(tmp_path):
    """A literal, matched injection phrase must block even when other
    detectors are unavailable and their weight has been folded away --
    regression test for the fail-open bug found via manual smoke testing."""
    modules = [
        ModuleResult(module="ocr_injection", status=ModuleStatus.SKIPPED, version="v"),
        ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="v", score=1.0),
        ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="dct_analysis", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="cnn_stego", status=ModuleStatus.SKIPPED, version="v"),
    ]
    risk = assess_risk(modules, _settings(tmp_path))
    assert risk.risk_level == RiskLevel.MALICIOUS
    assert risk.decision == Decision.BLOCK
    assert any("Override" in reason for reason in risk.reasons)


def test_near_certain_statistical_hit_overrides_dilution(tmp_path):
    """Regression test: a near-certain statistical_stego score (chi-square at
    max confidence) must not be diluted to "safe" just because OCR/CNN are
    unavailable and their weight got folded away -- a steganography detector
    letting a confirmed-stego image through is a core-purpose failure."""
    modules = [
        ModuleResult(module="ocr_injection", status=ModuleStatus.SKIPPED, version="v"),
        ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="v", score=1.0),
        ModuleResult(module="dct_analysis", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="cnn_stego", status=ModuleStatus.SKIPPED, version="v"),
    ]
    risk = assess_risk(modules, _settings(tmp_path))
    assert risk.risk_level == RiskLevel.MALICIOUS
    assert risk.decision == Decision.BLOCK
    assert any("near-certain" in reason for reason in risk.reasons)


def test_moderate_statistical_score_does_not_trigger_override(tmp_path):
    """The statistical override bar is intentionally much higher than the
    content-match one -- a moderate, ambiguous LSB anomaly should still go
    through the normal weighted blend, not an automatic block."""
    modules = [
        ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="v", score=0.5),
        ModuleResult(module="dct_analysis", status=ModuleStatus.COMPLETED, version="v", score=0.0),
    ]
    risk = assess_risk(modules, _settings(tmp_path))
    assert risk.decision != Decision.BLOCK
    assert not any("Override" in reason for reason in risk.reasons)


def test_skipped_detector_is_excluded_and_renormalised(tmp_path):
    modules = [
        ModuleResult(module="ocr_injection", status=ModuleStatus.SKIPPED, version="v"),
        ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="dct_analysis", status=ModuleStatus.COMPLETED, version="v", score=0.0),
    ]
    risk = assess_risk(modules, _settings(tmp_path))
    assert "ocr_injection" not in risk.weights_used
    assert abs(sum(risk.weights_used.values()) - 1.0) < 1e-3


def test_advisory_module_is_shown_but_never_decides(tmp_path):
    """A model that failed held-out calibration flags everything; it must not
    be able to block, flag or even nudge the blended score."""
    modules = [
        ModuleResult(module="metadata", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="v", score=0.0),
        ModuleResult(module="cnn_stego", status=ModuleStatus.COMPLETED, version="v", score=1.0, advisory=True),
    ]
    risk = assess_risk(modules, _settings(tmp_path))
    assert risk.risk_score == 0.0
    assert risk.decision == Decision.ALLOW
    assert "cnn_stego" not in risk.weights_used
    assert any("information only" in reason for reason in risk.reasons)


def test_strong_weighted_stego_evidence_flags_even_when_the_blend_is_low():
    from app.config import Settings
    from app.risk_engine import assess_risk
    from app.schemas import Decision, ModuleResult, ModuleStatus
    from pathlib import Path

    settings = Settings(data_dir=Path("."))
    quiet = lambda name: ModuleResult(module=name, status=ModuleStatus.COMPLETED, version="t", score=0.0, findings={})
    stego = ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="t", score=0.7, findings={"ws_component": 0.7})
    risk = assess_risk([quiet("ocr_injection"), quiet("metadata"), stego, quiet("dct_analysis")], settings)
    assert risk.decision == Decision.FLAG
    assert "Weighted-stego" in risk.reasons[0]

    weak = ModuleResult(module="statistical_stego", status=ModuleStatus.COMPLETED, version="t", score=0.2, findings={"ws_component": 0.2})
    assert assess_risk([quiet("ocr_injection"), quiet("metadata"), weak, quiet("dct_analysis")], settings).decision == Decision.ALLOW


def _scores(**values):
    return [ModuleResult(module=name, status=ModuleStatus.COMPLETED, version="v", score=score) for name, score in values.items()]


def test_balanced_mode_is_the_default_policy(tmp_path):
    modules = _scores(ocr_injection=0.2, metadata=0.0, statistical_stego=0.3, dct_analysis=0.1)
    assert assess_risk(modules, _settings(tmp_path)) == assess_risk(modules, _settings(tmp_path), "balanced")


def test_modes_are_ordered_by_strictness(tmp_path):
    """A borderline file: lenient lets it through, strict stops it, and no
    mode ever makes the decision looser as the mode gets stricter."""
    modules = _scores(ocr_injection=0.55, metadata=0.0, statistical_stego=0.2, dct_analysis=0.0)
    rank = {Decision.ALLOW: 0, Decision.FLAG: 1, Decision.BLOCK: 2}
    lenient, balanced, strict = (rank[assess_risk(modules, _settings(tmp_path), m).decision] for m in ("lenient", "balanced", "strict"))
    assert lenient <= balanced <= strict
    assert lenient < strict


def test_strict_mode_blocks_a_moderate_phrase_match_that_balanced_flags(tmp_path):
    modules = _scores(ocr_injection=0.6, metadata=0.0, statistical_stego=0.0, dct_analysis=0.0)
    assert assess_risk(modules, _settings(tmp_path), "strict").decision == Decision.BLOCK
    assert assess_risk(modules, _settings(tmp_path), "balanced").decision != Decision.BLOCK


def test_every_mode_still_blocks_an_explicit_injection(tmp_path):
    modules = _scores(ocr_injection=1.0, metadata=0.0, statistical_stego=0.0, dct_analysis=0.0)
    for mode in ("strict", "balanced", "lenient"):
        assert assess_risk(modules, _settings(tmp_path), mode).decision == Decision.BLOCK
