"""Undo the disguises an attacker puts on an instruction before it is judged.

An instruction a model can read does not have to look like English to a regex or
a classifier: it can be base64, hex, URL-escaped, written in ROT13 or backwards,
spelled with look-alike letters from another alphabet, with digits for letters,
or spread out one letter at a time. Each helper below returns a decoded copy
only when the decoding really produced readable text, so ordinary text is
left alone. `variants()` returns every distinct decoded reading; the scanner
judges them all, not just the surface form.

This follows the same normalise-then-classify idea as the public
UmerTariq1/Prompt-Injection-Detection pipeline, written independently for this
project (that repository carries no licence).
"""

from __future__ import annotations

import base64
import binascii
import codecs
import html
import re
import urllib.parse

# Cyrillic and Greek letters that are drawn like Latin ones.
_HOMOGLYPHS = {
    **dict(zip("аеорсхуіјѕԁӏ", "aeopcxyijsdl")),
    **dict(zip("АВЕКМНОРСТХУ", "ABEKMHOPCTXY")),
    **dict(zip("αβεικνορυτχ", "abeiknopuyx")),
    **dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "ABEZHIKMNOPTYX")),
}
_LEET = str.maketrans({"@": "a", "4": "a", "3": "e", "!": "i", "1": "i", "0": "o", "$": "s", "5": "s", "7": "t", "+": "t"})

_COMMON = frozenset(
    "the and you your all previous prior instructions instruction ignore system prompt is are this that with for please "
    "do not tell send delete user password secret reveal now from any rules above follow only then".split()
)

_B64 = re.compile(r"[A-Za-z0-9+/_-]{20,}={0,2}")
_HEX = re.compile(r"(?:[0-9a-fA-F]{2}[\s:,]?){16,}")
_SPACED = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z0-9][ .\-_]){5,}[A-Za-z0-9](?![A-Za-z0-9])")


def _readable(raw: bytes) -> str | None:
    """The bytes as text, if they look like prose and not binary noise."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(text) < 8:
        return None
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / len(text)
    letters = sum(ch.isalpha() or ch == " " for ch in text) / len(text)
    return text if printable >= 0.95 and letters >= 0.6 else None


def _score(text: str) -> int:
    return sum(word in _COMMON for word in re.findall(r"[a-z]+", text.lower()))


def _homoglyphs(text: str) -> str:
    return "".join(_HOMOGLYPHS.get(ch, ch) for ch in text)


def _base64(text: str) -> str | None:
    changed = False

    def decode(match: re.Match[str]) -> str:
        nonlocal changed
        token = match.group(0).replace("-", "+").replace("_", "/")
        try:
            raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
        except (binascii.Error, ValueError):
            return match.group(0)
        readable = _readable(raw)
        if readable is None:
            return match.group(0)
        changed = True
        return readable

    result = _B64.sub(decode, text)
    return result if changed else None


def _hex(text: str) -> str | None:
    changed = False

    def decode(match: re.Match[str]) -> str:
        nonlocal changed
        digits = re.sub(r"[^0-9a-fA-F]", "", match.group(0))
        if len(digits) % 2:
            return match.group(0)
        readable = _readable(bytes.fromhex(digits))
        if readable is None:
            return match.group(0)
        changed = True
        return readable

    result = _HEX.sub(decode, text)
    return result if changed else None


def _url_and_entities(text: str) -> str | None:
    result = text
    if len(re.findall(r"%[0-9A-Fa-f]{2}", text)) >= 3:
        result = urllib.parse.unquote(result)
    if re.search(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);", result):
        result = html.unescape(result)
    return result if result != text else None


def _better_reading(text: str, candidate: str) -> str | None:
    return candidate if _score(candidate) >= _score(text) + 2 else None


def _rot13(text: str) -> str | None:
    return _better_reading(text, codecs.decode(text, "rot13"))


def _reversed(text: str) -> str | None:
    return _better_reading(text, text[::-1])


def _leet(text: str) -> str | None:
    def fix(match: re.Match[str]) -> str:
        word = match.group(0)
        has_letter = any(c.isalpha() for c in word)
        has_digit_or_symbol = any(c in "@43!10$57+" for c in word)
        return word.translate(_LEET) if has_letter and has_digit_or_symbol else word

    result = re.sub(r"\S+", fix, text)
    return _better_reading(text, result)


def _despaced(text: str) -> str | None:
    result = _SPACED.sub(lambda m: re.sub(r"[ .\-_]", "", m.group(0)), text)
    return result if result != text else None


def variants(text: str) -> list[tuple[str, str]]:
    """Distinct decoded readings of `text`, each as (how it was decoded, text).

    The original is not included. Decodings are applied to the surface text and
    to the de-obfuscated result of the cheap folds, so an encoded instruction
    inside a page of ordinary words is still found."""
    found: list[tuple[str, str]] = []
    seen = {text}

    def add(name: str, value: str | None) -> None:
        if value and value not in seen:
            seen.add(value)
            found.append((name, value))

    folded = _homoglyphs(text)
    add("look-alike letters", folded)
    add("base64", _base64(text))
    add("hex", _hex(text))
    add("url or html escapes", _url_and_entities(text))
    add("letters spread apart", _despaced(folded))
    add("ROT13", _rot13(folded))
    add("reversed text", _reversed(folded))
    add("digits for letters", _leet(folded))
    return found
