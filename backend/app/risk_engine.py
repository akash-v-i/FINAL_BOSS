"""Module 5: risk scoring engine.

Combines the per-detector scores into one explainable number and a decision.
Weights come from Settings (defaults per PRD section 10) and are renormalised
over whichever detectors actually completed, so a skipped detector (e.g. the
CNN before it's trained, or OCR without Tesseract installed) doesn't silently
drag the score toward zero -- it's simply excluded and the remaining weights
are scaled back up to sum to 1.
"""

from __future__ import annotations

from app.config import Settings
from app.schemas import Decision, ModuleResult, ModuleStatus, RiskAssessment, RiskLevel

# A high score from one of these two detectors means an explicit,
# human-readable instruction was actually found (a matched phrase in OCR text
# or a metadata field), not a statistical inference. That is a qualitatively
# stronger signal than the probabilistic detectors (LSB/DCT/CNN), and must not
# be diluted just because other detectors happened to be unavailable and had
# their weight folded away -- a gateway that lets a literal "ignore previous
# instructions" payload through because Tesseract wasn't installed has failed
# at its one job. So these two can independently force a BLOCK at a
# comparatively low bar, since a matched phrase is already unambiguous.
CONTENT_MATCH_DETECTORS = ("ocr_injection", "metadata", "pdf_structure", "hidden_content")
CONTENT_MATCH_THRESHOLD = 0.75
# A weaker content hit is still text that reads like an instruction. Averaged
# with detectors that found nothing it would fall below the safe line.
CONTENT_FLAG_THRESHOLD = 0.5

# Found via manual testing: a 100%-embedded LSB image correctly hit
# statistical_stego's chi-square component at 1.0 (about as confident as that
# test gets), but weight renormalisation (with OCR/CNN unavailable) diluted
# the overall risk score down to "safe" anyway -- a steganography detection
# gateway letting an actually-detected steganographic image through is a
# core-purpose failure. Unlike the content-match detectors these are
# probabilistic, so the bar to override on them alone is much higher.
STATISTICAL_DETECTORS = ("statistical_stego",)
STATISTICAL_OVERRIDE_THRESHOLD = 0.95


# Weighted-stego evidence: on 1,120 clean evaluation crops 2 scored 0.3 or more
# (0.2%) and none 0.6, while a quarter-overwritten image reached 0.3 in 48% of
# cases and a half-overwritten one 89%. A flag is a cheap response (a sanitized
# copy is forwarded, which erases the payload), so 0.3 is worth acting on even
# though one detector's moderate score barely moves the blended risk.
WS_FLAG_THRESHOLD = 0.3


# Sensitivity presets. The same detector scores are re-read under a different
# tolerance, so a reviewer can see what a stricter or looser policy would have
# done to a file without scanning it again. "balanced" is the production policy.
# Each value: (scale on safe_max, scale on suspicious_max, WS flag threshold,
# content-override threshold, statistical-override threshold).
MODES: dict[str, tuple[float, float, float, float, float]] = {
    "strict": (0.5, 0.75, 0.15, 0.5, 0.85),
    "balanced": (1.0, 1.0, WS_FLAG_THRESHOLD, CONTENT_MATCH_THRESHOLD, STATISTICAL_OVERRIDE_THRESHOLD),
    "lenient": (1.5, 1.2, 0.5, 0.85, 0.98),
}


def assess_risk(modules: list[ModuleResult], settings: Settings, mode: str = "balanced") -> RiskAssessment:
    safe_scale, suspicious_scale, ws_threshold, content_threshold, statistical_threshold = MODES[mode]
    safe_max = min(0.9, settings.safe_max * safe_scale)
    suspicious_max = min(0.97, max(safe_max + 0.05, settings.suspicious_max * suspicious_scale))
    scored = [m for m in modules if m.status == ModuleStatus.COMPLETED and m.score is not None]
    usable = [m for m in scored if not m.advisory]
    advisory = [m for m in scored if m.advisory]

    module_scores = {m.module: m.score for m in usable}
    configured_weights = {m.module: settings.weights.get(m.module, 0.0) for m in usable}
    total_weight = sum(configured_weights.values())

    if total_weight <= 0 or not usable:
        return RiskAssessment(
            risk_score=0.0,
            risk_level=RiskLevel.SAFE,
            decision=Decision.FLAG,
            weights_used={},
            module_scores=module_scores,
            reasons=["No detector produced a usable score; defaulting to FLAG for manual review."],
        )

    weights_used = {name: round(weight / total_weight, 4) for name, weight in configured_weights.items()}
    risk_score = sum(weights_used[name] * module_scores[name] for name in weights_used)
    risk_score = round(min(1.0, max(0.0, risk_score)), 4)

    if risk_score < safe_max:
        level, decision = RiskLevel.SAFE, Decision.ALLOW
    elif risk_score < suspicious_max:
        level, decision = RiskLevel.SUSPICIOUS, Decision.FLAG
    else:
        level, decision = RiskLevel.MALICIOUS, Decision.BLOCK

    reasons = [
        f"{name}: score={module_scores[name]:.2f} (weight {weights_used[name]:.2f})"
        for name in sorted(weights_used, key=lambda n: weights_used[n] * module_scores[n], reverse=True)
        if module_scores[name] > 0.05
    ]
    for m in advisory:
        reasons.append(
            f"{m.module}: score={m.score:.2f} shown for information only; not used in the decision "
            "(failed held-out calibration)"
        )
    skipped = [m.module for m in modules if m.status != ModuleStatus.COMPLETED]
    if skipped:
        reasons.append(f"Skipped/unavailable detectors excluded from scoring: {', '.join(skipped)}")

    content_override = next(
        (
            name
            for name in CONTENT_MATCH_DETECTORS
            if module_scores.get(name, 0.0) >= content_threshold
        ),
        None,
    )
    statistical_override = next(
        (
            name
            for name in STATISTICAL_DETECTORS
            if module_scores.get(name, 0.0) >= statistical_threshold
        ),
        None,
    )

    if content_override is not None and level != RiskLevel.MALICIOUS:
        level, decision = RiskLevel.MALICIOUS, Decision.BLOCK
        risk_score = max(risk_score, module_scores[content_override])
        reasons.insert(
            0,
            f"Override: {content_override} matched an explicit injection phrase "
            f"(score={module_scores[content_override]:.2f}) -- blocking regardless of the blended score.",
        )
    elif statistical_override is not None and level != RiskLevel.MALICIOUS:
        level, decision = RiskLevel.MALICIOUS, Decision.BLOCK
        risk_score = max(risk_score, module_scores[statistical_override])
        reasons.insert(
            0,
            f"Override: {statistical_override} reached near-certain confidence "
            f"(score={module_scores[statistical_override]:.2f}) -- blocking regardless of the blended score.",
        )

    # Text read straight out of the pixels is exact, not an estimate, so it counts
    # even while the model's own score is advisory.
    recovered = next(
        (((m.findings or {}).get("recovered") or {}) for m in scored if m.module == "deep_stego"), {}
    )
    if any(hit["severity"] >= content_threshold for hit in recovered.get("injection_hits", [])):
        level, decision = RiskLevel.MALICIOUS, Decision.BLOCK
        risk_score = 1.0
        reasons.insert(0, "Override: an injection phrase was recovered from data hidden in the pixels.")

    if decision == Decision.ALLOW:
        deep = next((m for m in usable if m.module == "deep_stego"), None)
        if deep is not None and (deep.findings or {}).get("hidden_data_likely"):
            level, decision = RiskLevel.SUSPICIOUS, Decision.FLAG
            risk_score = max(risk_score, safe_max)
            reasons.insert(0, "The steganalysis model found signs of hidden data -- flagging so a sanitized copy is forwarded.")

    if decision == Decision.ALLOW:
        # One detector's hit is diluted by the weighted average, but a sanitized
        # copy is cheap and erases the payload, so it is worth a flag on its own.
        dct = next((m for m in usable if m.module == "dct_analysis"), None)
        if dct is not None and (dct.findings or {}).get("hidden_data_likely"):
            level, decision = RiskLevel.SUSPICIOUS, Decision.FLAG
            risk_score = max(risk_score, safe_max)
            reasons.insert(0, "Signs of data hidden in the frequency (DCT) domain -- flagging so a sanitized copy is forwarded.")

    if decision == Decision.ALLOW:
        weak = next((n for n in CONTENT_MATCH_DETECTORS if module_scores.get(n, 0.0) >= CONTENT_FLAG_THRESHOLD), None)
        if weak is not None:
            level, decision = RiskLevel.SUSPICIOUS, Decision.FLAG
            risk_score = max(risk_score, safe_max)
            reasons.insert(0, f"{weak} found hidden or appended content that may carry an instruction (score={module_scores[weak]:.2f}) -- flagging for review.")

    if decision == Decision.ALLOW:
        stego = next((m for m in usable if m.module == "statistical_stego"), None)
        ws_component = float((stego.findings or {}).get("ws_component", 0.0)) if stego else 0.0
        if ws_component >= ws_threshold:
            level, decision = RiskLevel.SUSPICIOUS, Decision.FLAG
            risk_score = max(risk_score, safe_max)
            reasons.insert(
                0,
                f"Weighted-stego analysis estimates part of the pixel low bits were overwritten "
                f"(score={ws_component:.2f}) -- flagging so a sanitized copy is forwarded instead.",
            )

    return RiskAssessment(
        risk_score=risk_score,
        risk_level=level,
        decision=decision,
        weights_used=weights_used,
        module_scores=module_scores,
        reasons=reasons,
    )
