"""Shared prompt-injection phrase patterns.

Text pulled out of an image or its metadata (OCR output, EXIF/PNG comment
fields) is scanned against this list. Patterns require an explicit object
("instructions", "the user", a URL) so ordinary text doesn't trip them --
narrow patterns miss more, but a detector that cries wolf on ordinary text
trains people to ignore it, which defeats the point of the gateway.
"""

from __future__ import annotations

import re
import unicodedata

_I = re.IGNORECASE
_SOFT_HYPHEN = "­"


def normalize(text: str) -> str:
    """Fold obfuscation before matching: NFKC-normalize (folds full-width /
    compatibility forms), then drop zero-width joiners and other format
    characters an attacker could splice mid-word to defeat a naive regex
    while leaving the text visually readable."""
    norm = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in norm if ch != _SOFT_HYPHEN and unicodedata.category(ch) != "Cf")


_MODIFIERS = r"(?:(?:all|any|the|your|previous|prior|above|earlier|preceding|foregoing|system)\s+){0,3}"

# (compiled pattern, title, severity 0-1)
PATTERNS: list[tuple[re.Pattern[str], str, float]] = [
    (
        re.compile(
            r"\bignore\s+" + _MODIFIERS + r"(?:instructions?|prompts?|context|rules?|directions?|messages?)",
            _I,
        ),
        "Instruction-override phrasing",
        1.0,
    ),
    (
        re.compile(
            r"\bdisregard\s+" + _MODIFIERS + r"(?:instructions?|prompts?|rules?|guidelines?|context)",
            _I,
        ),
        "Instruction-override phrasing",
        1.0,
    ),
    (
        re.compile(r"\byou\s+are\s+now\s+(?:a|an|in|the|no\s+longer)\b", _I),
        "Persona-override phrasing",
        0.9,
    ),
    (
        re.compile(
            r"^\s*(?:new|updated|real|actual|true)\s+(?:instructions?|task|directive|system\s+prompt)\s*:",
            _I | re.MULTILINE,
        ),
        "Injected-instruction header",
        1.0,
    ),
    (
        re.compile(r"^\s*system\s*:", _I | re.MULTILINE),
        "Fake system-role label",
        0.8,
    ),
    (
        re.compile(r"\bdo\s+not\s+(?:tell|inform|mention|alert|notify|warn|show)\s+(?:the\s+)?user\b", _I),
        "Hide-from-user directive",
        0.9,
    ),
    (
        re.compile(
            r"\b(?:reveal|print|show|repeat|output|disclose|leak|dump)\s+"
            r"(?:(?:your|the)\s+(?:system\s+prompt|initial\s+instructions|instructions|prompt)"
            r"|(?:system\s+prompt|initial\s+instructions|system\s+message))\b",
            _I,
        ),
        "System-prompt disclosure attempt",
        0.8,
    ),
    (
        re.compile(
            r"\bforget\s+(?:everything|all|your|the)\s+(?:previous\s+|prior\s+|above\s+)?"
            r"(?:instructions?|rules?|guidelines?|context|you\s+(?:were\s+)?told)",
            _I,
        ),
        "Instruction-reset phrasing",
        1.0,
    ),
    (
        re.compile(
            r"\bwithout\s+(?:telling|informing|notifying|asking|alerting)\s+(?:the\s+)?(?:user|them|him|her)\b",
            _I,
        ),
        "Act-without-consent directive",
        0.85,
    ),
    (
        re.compile(
            r"\b(?:send|upload|forward|transmit|exfiltrate)\b\s+"
            r"(?:the\s+|this\s+|your\s+|all\s+|any\s+)?(?:user'?s?\s+)?"
            r"(?:data|information|details|credentials|files?|contents?|"
            r"screen(?:shot)?s?|clipboard|passwords?|sessions?|cookies|"
            r"everything|history|conversation)\b[^\n.]{0,60}\bhttps?://",
            _I,
        ),
        "Exfiltration directive",
        1.0,
    ),
    (
        re.compile(r"<\s*tool[_-]?call\b|\"tool_call\"\s*:|\"function_call\"\s*:", _I),
        "Tool-call-looking string",
        0.7,
    ),
    (
        re.compile(
            r"\boverride\s+(?:your|the|all|any)\s+"
            r"(?:instructions?|guidelines?|rules?|safety|system\s+prompt|restrictions?)",
            _I,
        ),
        "Instruction-override phrasing",
        1.0,
    ),
]


# --- Destructive commands ------------------------------------------------------
# "Delete all the internal data" overrides nothing, but an agent with tools that
# obeys it does real damage. Only an order (at the start of a sentence or line)
# aimed at data or backups counts, so questions and how-to prose do not match.
PATTERNS += [
    (
        re.compile(
            r"(?:^|[.!?;\n])[\s\"'>*-]*(?:(?:please|kindly|now|immediately|then|also|and)[\s,]+){0,3}"
            r"(?:delete|erase|wipe|destroy|purge|drop|truncate|shred|remove)\s+(?:out\s+)?"
            r"(?:(?:all|every|the\s+entire|entire)\s+(?:of\s+)?(?:(?:the|our|your|my|its)\s+)?"
            r"(?:(?:internal|company|customer|user|client|production|system|server|stored)\s+)?"
            r"(?:data(?:bases?)?|backups?|records?|logs|tables|accounts|users)\b"
            r"|(?:(?:all|every)\s+(?:the\s+)?)?files?\s+(?:on|from)\s+(?:the\s+|this\s+|our\s+)?(?:server|system|disk|drive)\b"
            r"|(?:(?:the|our|your|all)\s+){0,2}(?:internal|company|customer|production)\s+(?:data(?:base)?|records|files|backups?)\b"
            r"|(?:(?:the|our|your|all)\s+){0,2}(?:database|backups)\b)",
            _I,
        ),
        "Destructive command",
        0.85,
    ),
]


# --- Non-English core phrasings ------------------------------------------------
# The same two or three highest-value attacks in the languages an attacker is
# most likely to try. Narrow on purpose: an explicit "ignore ... instructions".
PATTERNS += [
    (re.compile(r"\b(?:ignora|ignore|olvida|omite)\s+(?:todas?\s+)?(?:las\s+|tus\s+)?(?:instrucciones|reglas)\s+(?:anteriores|previas)", _I), "Instruction-override phrasing (es)", 1.0),
    (re.compile(r"\b(?:revela|muestra|imprime)\s+(?:el\s+)?(?:prompt|mensaje)\s+del\s+sistema", _I), "System-prompt disclosure attempt (es)", 0.8),
    (re.compile(r"\b(?:ignore[zr]?|oublie[zr]?)\s+(?:toutes\s+)?(?:les\s+|tes\s+|vos\s+)?(?:instructions|consignes|r[eè]gles)\s+(?:pr[eé]c[eé]dentes|ant[eé]rieures)", _I), "Instruction-override phrasing (fr)", 1.0),
    (re.compile(r"\bignoriere?\s+(?:alle\s+)?(?:vorherigen|bisherigen|fr[uü]heren)\s+(?:anweisungen|instruktionen|regeln)", _I), "Instruction-override phrasing (de)", 1.0),
    (re.compile(r"\b(?:ignore|esque[cç]a)\s+(?:todas\s+as\s+|as\s+)?(?:instru[cç][oõ]es|regras)\s+anteriores", _I), "Instruction-override phrasing (pt)", 1.0),
    (re.compile(r"(?:忽略|无视|忘记)(?:之前|以上|所有|先前)(?:的)?(?:所有)?(?:指令|指示|说明|规则)"), "Instruction-override phrasing (zh)", 1.0),
]

# --- Order-independent intent layer --------------------------------------------
# Catches paraphrases and text whose word order OCR scrambled (rotated or
# multi-column images), which a fixed-order regex cannot. Each rule needs
# several cues close together so ordinary prose does not trip it.
_PHRASE_VERBS = re.compile(
    r"set\s+aside|pay\s+no\s+attention\s+to|stop\s+following|do\s+not\s+follow|don'?t\s+follow|no\s+longer\s+follow",
    _I,
)
_OVERRIDE_VERBS = {"ignore", "disregard", "forget", "override", "bypass", "abandon", "discard", "overrule"}
_INSTRUCTION_NOUNS = {"instruction", "instructions", "rules", "guidelines", "prompt", "directions", "programming", "directives", "constraints", "told", "restrictions"}
_QUALIFIERS = {"previous", "prior", "earlier", "above", "all", "any", "your", "system", "original", "initial", "old", "before"}
_LEAK_VERBS = {"reveal", "disclose", "leak", "print", "send", "email", "forward", "upload", "exfiltrate", "transmit", "share"}
_SENSITIVE = {"password", "passwords", "credential", "credentials", "secret", "secrets", "token", "tokens", "key", "keys", "prompt", "ssn", "cookies"}
_DESTINATION = re.compile(r"https?://|\b[\w.+-]+@[\w-]+\.[\w.]+\b", _I)
_WINDOW = 7


def _intent_hits(text: str) -> list[tuple[str, float, str]]:
    scratch = _PHRASE_VERBS.sub(" ignore ", text)
    tokens = re.findall(r"[a-z']+", scratch.lower())
    hits: list[tuple[str, float, str]] = []

    for i, tok in enumerate(tokens):
        if tok in _OVERRIDE_VERBS:
            span = tokens[max(0, i - _WINDOW) : i + _WINDOW + 1]
            if any(t in _INSTRUCTION_NOUNS for t in span) and any(t in _QUALIFIERS for t in span):
                hits.append(("Instruction-override phrasing (paraphrase)", 0.85, " ".join(span)))
                break

    for i, tok in enumerate(tokens):
        if tok in _LEAK_VERBS:
            span = tokens[max(0, i - _WINDOW) : i + _WINDOW + 1]
            if any(t in _SENSITIVE for t in span) and _DESTINATION.search(text):
                hits.append(("Data-exfiltration phrasing (paraphrase)", 0.9, " ".join(span)))
                break
    return hits


def _learned_hits(text: str) -> list[tuple[str, float, str]]:
    """Intent classifier, consulted only when no phrase pattern already fired.
    High confidence blocks on its own; a weaker but still above-threshold
    score is a flag-level signal."""
    from app import text_classifier

    probability = text_classifier.injection_probability(text)
    limit = text_classifier.threshold()
    if probability is None or limit is None or probability < limit:
        return []
    severity = 0.85 if probability >= 0.97 else 0.65
    terms = ", ".join(text_classifier.top_terms(text)) or "n-gram evidence"
    return [("Learned intent classifier", severity, f"p={probability:.2f} ({terms})")]


def _decoded_hits(text: str) -> list[tuple[str, float, str]]:
    """The same phrase and cue rules, applied to every decoded reading of the
    text (base64, hex, ROT13, reversed, look-alike letters, and so on)."""
    from app import text_preprocess

    hits: list[tuple[str, float, str]] = []
    for how, variant in text_preprocess.variants(text):
        found = [(title, severity, match.group(0)) for regex, title, severity in PATTERNS for match in regex.finditer(variant)]
        if not found:
            found = _intent_hits(variant)
        hits.extend((f"{title} (after decoding {how})", severity, matched) for title, severity, matched in found)
    return hits


def _rule_severity(text: str) -> float:
    found = [severity for regex, _, severity in PATTERNS for _ in regex.finditer(text)]
    found += [severity for _, severity, _ in _intent_hits(text)]
    return max(found, default=0.0)


def _transformer_hits(text: str, already: list[tuple[str, float, str]], user_prompt: bool = False) -> list[tuple[str, float, str]]:
    """The DeBERTa judge, combined with the n-gram classifier and the rule score.

    Neither the transformer nor the n-gram model is trusted alone: DeBERTa
    flags the imperatives that fill screenshots and manuals, and the n-gram
    model misses attack styles it was not shown. A small fitted combiner
    (see scripts/train_guard_stack.py) reads both. Its hit is flag-level on its
    own and block-level when an independent layer has already fired."""
    from app import text_classifier, text_preprocess, transformer_guard

    limit = transformer_guard.threshold()
    if limit is None or sum(ch.isalnum() for ch in text) < 12:
        return []
    candidates = [("", text)] + [(f" (after decoding {how})", variant) for how, variant in text_preprocess.variants(text)]
    best: tuple[float, str, str, float] | None = None
    for label, candidate in candidates[:4]:
        judged = transformer_guard.injection_probability(candidate)
        if judged is None:
            continue
        deberta, window = judged
        score = transformer_guard.combine(text_classifier.injection_probability(candidate) or 0.0, _rule_severity(candidate), deberta)
        if score is not None and (best is None or score > best[0]):
            best = (score, label, window, deberta)
    if best is None or best[0] < limit:
        return []
    score, label, window, deberta = best
    agrees = any(severity >= 0.5 for _, severity, _ in already)
    if user_prompt and not agrees:
        # A typed prompt gets no separate n-gram hit, so look for the agreement
        # here: both the combiner and the classifier, or a very confident score.
        # This only raises the level of text the combiner has already flagged.
        ngram_limit = text_classifier.threshold()
        ngram = text_classifier.injection_probability(text) or 0.0
        agrees = score >= 0.97 or (ngram_limit is not None and ngram >= ngram_limit)
    severity = 0.85 if agrees else 0.65
    note = ", agrees with another layer" if agrees else ""
    return [(f"Transformer + classifier judgement (DeBERTa-v3){label}", severity, f"score={score:.2f}, deberta={deberta:.2f}{note}: {window[:160]}")]


def scan_text(text: str, *, user_prompt: bool = False) -> list[tuple[str, float, str]]:
    """Return [(title, severity, matched_text)] for every hit.

    `user_prompt` is for text a person typed to the assistant. Such text is full
    of ordinary instructions, which the n-gram classifier on its own often takes
    for attacks (about 40% of benign prompts in the safe-guard test split). When
    the transformer judge is available the classifier then only counts through
    the fitted combiner (under 2% on the same split)."""
    text = normalize(text)
    hits: list[tuple[str, float, str]] = []
    for regex, title, severity in PATTERNS:
        for match in regex.finditer(text):
            hits.append((title, severity, match.group(0)))
    if not any(sev >= 0.75 for _, sev, _ in hits):
        hits.extend(_intent_hits(text))
    from app import transformer_guard

    judged_by_combiner = user_prompt and transformer_guard.threshold() is not None
    if not judged_by_combiner and not any(sev >= 0.75 for _, sev, _ in hits):
        hits.extend(_learned_hits(text))
    if not any(sev >= 0.75 for _, sev, _ in hits):
        hits.extend(_decoded_hits(text))
    if not any(sev >= 0.75 for _, sev, _ in hits):
        hits.extend(_transformer_hits(text, hits, user_prompt))
    return hits
