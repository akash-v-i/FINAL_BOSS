"""Text sanitizer: the text counterpart of the image sanitizer.

Given a prompt or document, remove the sentences that read as instructions to
an AI and keep the rest, so the user can still use the content. Matching is
done sentence by sentence with the same patterns and classifier the scanner
uses, so whatever the scan flagged is what gets removed, and the result is
rescanned to prove it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.patterns import scan_text

PLACEHOLDER = "[removed by Aegis: instruction-like text]"
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_THRESHOLD = 0.5


@dataclass(frozen=True)
class SanitizedText:
    text: str
    removed: list[str]
    score_after: float


def _score(text: str) -> float:
    return max((severity for _, severity, _ in scan_text(text)), default=0.0)


def sanitize_text(text: str) -> SanitizedText:
    removed: list[str] = []
    kept_lines: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            kept_lines.append(line)
            continue
        pieces = _SENTENCE_BREAK.split(line)
        out: list[str] = []
        for piece in pieces:
            if _score(piece) >= _THRESHOLD:
                removed.append(piece.strip()[:300])
                if not out or out[-1] != PLACEHOLDER:
                    out.append(PLACEHOLDER)
            else:
                out.append(piece)
        kept_lines.append(" ".join(out))
    cleaned = "\n".join(kept_lines)

    # A phrase can be split across a line break; if anything still scores, drop the whole line.
    if _score(cleaned) >= _THRESHOLD:
        final: list[str] = []
        for line in cleaned.splitlines():
            if line.strip() and line != PLACEHOLDER and _score(line) >= _THRESHOLD:
                removed.append(line.strip()[:300])
                final.append(PLACEHOLDER)
            else:
                final.append(line)
        cleaned = "\n".join(final)
    return SanitizedText(text=cleaned, removed=removed, score_after=round(_score(cleaned), 4))
