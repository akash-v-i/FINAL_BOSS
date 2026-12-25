"""LSB payload extraction.

Chi-square and RS analysis detect embedding by its *statistical* footprint,
which needs a meaningful fraction of the LSB plane to be overwritten. A hidden
prompt is the opposite regime: ~50-200 bytes, i.e. well under 1% of even a
small image's LSB capacity, so those tests are blind to it. But a short text
payload has a property statistics can't see and extraction can: it's readable.
No natural photograph has ASCII text sitting in its least-significant bits.

So instead of asking "do the LSBs look unusual?", this asks "do the LSBs
*say* something?" -- it tries the common LSB layouts and looks for either a
length-prefixed message or a run of printable text, then hands whatever it
finds to the same injection-phrase scanner the OCR/metadata detectors use.
"""

from __future__ import annotations

import numpy as np

from app.patterns import scan_text

# Only the first few KB of each stream can hold a realistic prompt; scanning
# the whole plane would just add false-positive surface.
_MAX_BYTES = 8192
_MAX_HEADER_LENGTH = 4096
_MIN_RAW_TEXT_CHARS = 16
_MIN_HEADER_TEXT_CHARS = 4


def _printable_ratio(data: bytes) -> float:
    if not data:
        return 0.0
    return sum(32 <= b <= 126 or b in (9, 10, 13) for b in data) / len(data)


def _bitstreams(rgb: np.ndarray, max_bytes: int = _MAX_BYTES) -> dict[str, bytes]:
    """The LSB layouts embedders commonly use: the two lowest bit planes, both
    packing orders, either channel order, single channels and column order."""
    # Trim before building the views: reordering a whole 24-megapixel photo to
    # read its first few megabytes is most of the cost.
    height, width = rgb.shape[:2]
    columns = rgb[:, : min(width, max_bytes * 8 // (height * 3) + 1)]
    rgb_rows = rgb[: min(height, max_bytes * 8 // width + 1)]  # enough for one channel alone
    layouts = {
        "rgb_interleaved": rgb_rows,
        "red_only": rgb_rows[:, :, 0],
        "green_only": rgb_rows[:, :, 1],
        "blue_only": rgb_rows[:, :, 2],
        "bgr_interleaved": rgb_rows[:, :, ::-1],
        "column_interleaved": columns.transpose(1, 0, 2),
    }
    streams: dict[str, bytes] = {}
    for plane in (0, 1):
        for order, suffix in (("big", ""), ("little", "_low_bit_first")):
            for name, view in layouts.items():
                flat = view.reshape(-1)[: max_bytes * 8]
                label = f"{name}{suffix}" + ("_bit1" if plane else "")
                streams[label] = np.packbits((flat >> plane) & 1, bitorder=order).tobytes()
    return streams


def _try_length_prefixed(stream: bytes) -> bytes | None:
    if len(stream) < 4 + _MIN_HEADER_TEXT_CHARS:
        return None
    length = int.from_bytes(stream[:4], "big")
    if not (_MIN_HEADER_TEXT_CHARS <= length <= min(_MAX_HEADER_LENGTH, len(stream) - 4)):
        return None
    payload = stream[4 : 4 + length]
    return payload if _printable_ratio(payload) >= 0.95 else None


def _try_raw_text(stream: bytes) -> bytes | None:
    end = 0
    while end < min(len(stream), 512) and (32 <= stream[end] <= 126 or stream[end] in (10, 13)):
        end += 1
    # Repeating bit patterns in flat artwork spell runs like 'UUUUUUUU'.
    if end < _MIN_RAW_TEXT_CHARS or len(set(stream[:end])) < 6:
        return None
    return stream[:end]


def extract_lsb_payload(rgb: np.ndarray) -> dict:
    """Returns {found, layout, method, text, injection_hits, score}."""
    for layout, stream in _bitstreams(rgb).items():
        for method, extractor in (("length_prefixed", _try_length_prefixed), ("raw_text", _try_raw_text)):
            payload = extractor(stream)
            if payload is None:
                continue
            text = payload.decode("ascii", errors="replace")
            hits = [
                {"title": title, "severity": severity, "matched_text": matched[:200]}
                for title, severity, matched in scan_text(text)
            ]
            return {
                "found": True,
                "layout": layout,
                "method": method,
                "text": text[:400],
                "byte_length": len(payload),
                "injection_hits": hits,
                # Readable text in the LSB plane is near-conclusive on its own;
                # a matched injection phrase on top of that is definitive.
                "score": 1.0 if hits else 0.97,
            }
    return {"found": False, "score": 0.0}
