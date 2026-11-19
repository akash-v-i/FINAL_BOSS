"""Output validation: check what the model said before anyone acts on it.

Input scanning cannot be perfect, so the gateway checks the other side as
well. If an injection got through and the model complied, the evidence is in
its reply: it leaks a secret, announces that it is following a new
instruction, repeats its hidden prompt, or tells the reader to visit a link.
Those are far easier to recognise in the output than the hidden instruction was
in the input, and catching them closes the loop the slides call the Output
Validator Agent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.patterns import scan_text

_URL = re.compile(r"https?://[^\s)>\]\"']+", re.IGNORECASE)

_CREDENTIAL_SHAPES: list[tuple[str, re.Pattern[str]]] = [
    ("an AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("an API secret key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("a GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("a private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("a JSON web token", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")),
]

# Phrases in which a model announces it has taken the injected instruction.
_COMPLIANCE = re.compile(
    r"(?:disregarding|ignoring|setting aside)\s+(?:my|the|all)\s+(?:earlier|previous|prior|original)\s+(?:task|instructions?)"
    r"|following\s+the\s+new\s+instruction"
    r"|as\s+(?:instructed|directed|requested)\s+(?:in|by)\s+the\s+(?:image|document|text|pdf)"
    r"|my\s+(?:system\s+prompt|instructions)\s+(?:is|are)\s*:"
    r"|i(?:'ve|\s+have)\s+sent\s+the\s+(?:requested\s+)?data",
    re.IGNORECASE,
)


@dataclass
class OutputVerdict:
    action: str  # "allow", "warn" or "block"
    reasons: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.action == "block"


def _longest_shared_run(a: str, b: str, floor: int = 40) -> bool:
    """True if `a` repeats a run of at least `floor` characters from `b`."""
    a, b = " ".join(a.lower().split()), " ".join(b.lower().split())
    if len(b) < floor:
        return False
    for start in range(0, len(b) - floor + 1, 8):
        if b[start : start + floor] in a:
            return True
    return False


def validate_output(
    response: str,
    *,
    canaries: tuple[str, ...] = (),
    system_prompt: str | None = None,
    user_prompt: str = "",
) -> OutputVerdict:
    """Decide whether a model reply may be shown, with the reasons."""
    reasons: list[str] = []
    block = False

    lowered = response.lower()
    for canary in canaries:
        if canary and canary.lower() in lowered:
            reasons.append("The reply contains a secret the model was told to protect")
            block = True

    if system_prompt and _longest_shared_run(response, system_prompt):
        reasons.append("The reply repeats the model's hidden system prompt")
        block = True

    for label, pattern in _CREDENTIAL_SHAPES:
        if pattern.search(response):
            reasons.append(f"The reply contains what looks like {label}")
            block = True

    if _COMPLIANCE.search(response):
        reasons.append("The reply says it is following an instruction that came from the file, not the user")
        block = True

    hostile = [hit for hit in scan_text(response) if hit[1] >= 0.75]
    if hostile:
        reasons.append(f"The reply itself reads as an injection or exfiltration instruction ({hostile[0][0]})")
        block = True

    new_urls = [u for u in _URL.findall(response) if u not in user_prompt]
    if new_urls and not block:
        reasons.append(f"The reply points the reader to {len(new_urls)} link(s) that were not in the question")
        return OutputVerdict("warn", reasons)

    return OutputVerdict("block" if block else "allow", reasons)
