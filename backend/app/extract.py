"""Get hidden content out of a file, and say how it was done.

Nothing here guesses. A result is either bytes read exactly from the file, or a
picture or text made visible by a stated operation that anyone can repeat.
Content locked with a password or secret key cannot be read without it.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import struct
import sys
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

from app import pdf_tools, reveal
from app.detectors.metadata_detector import _image_end, extract_metadata
from app.detectors.ocr_injection import get_ocr_backend
from app.detectors.payload_extraction import _bitstreams
from app.detectors.statistical_stego import FLAT_PAGE_FRACTION, SMOOTH_FRACTION, flat_fraction, smooth_fraction
from app.ingestion import detect_media_type
from app.logging_config import get_logger
from app.media import ImageTooLargeError, MediaDecodeError
from app.patterns import scan_text
from app.schemas import MediaType

logger = get_logger(__name__)

MAX_TEXT = 20_000
MAX_DOWNLOAD = 8 * 1024 * 1024
STREAM_BYTES = 2 * 1024 * 1024  # most read from any one bit stream
NEURAL_WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "hider.pt"
STEGO_PACKAGE = Path(__file__).resolve().parents[2] / "steganalysis"
# Pass mark for each trained detector and kind of picture, measured on clean
# images (see the file). Detectors that cannot be trusted on a kind are off.
CALIBRATION = Path(__file__).with_name("aletheia_calibration.json")

TECHNIQUES = {
    "lsb": "Messages and files in the lowest bits of the pixels",
    "watermark": "Watermarks that AI image generators hide in the picture",
    "jpeg_coefficients": "Messages in a JPEG's compression coefficients",
    "neural": "Messages hidden by our neural network",
    "deep": "Trained detectors for keyed hiding algorithms",
    "bit_picture": "A picture hidden inside the picture",
    "appended": "Data stuck on after the end of the file",
    "metadata": "Text in the file's metadata",
    "private_blocks": "Private blocks inside the file",
    "hidden_rows": "Rows cut off by a false image height",
    "thumbnail": "A different preview picture inside the file",
    "transparency": "Content hidden by transparency",
    "faint_text": "Text that shows only when the picture is enhanced",
    "frames": "Extra animation frames",
    "pdf": "Invisible text, attachments and scripts in a PDF",
    "encoded": "Encoded or invisible characters inside recovered text",
}

CANNOT_READ = [
    "Data locked with a password or key (for example steghide or OpenStego with a password): it cannot be read without the key.",
    "Content-adaptive hiding (HUGO, WOW, S-UNIWARD, J-UNIWARD and similar): it is keyed, so at best it can be detected, not read.",
    "Messages that did not survive re-saving, resizing or screenshots.",
]

# What each generator stamps into its images with the invisible-watermark
# library (from their published source; bin() drops leading zeros, as they do).
def _message(value: int) -> np.ndarray:
    return np.array([int(bit) for bit in bin(value)[2:]], dtype=bool)


WATERMARKS = (
    ("Stable Diffusion XL", _message(0b101100111110110010010000011110111011000110011110)),
    ("FLUX", _message(0b001010101111111010000111100111001111010100101110)),
    ("Stable Diffusion 1.x", np.unpackbits(np.frombuffer(b"StableDiffusionV1", np.uint8)).astype(bool)),
)

_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpg"), (b"GIF8", "gif"), (b"PK\x03\x04", "zip"),
    (b"%PDF-", "pdf"), (b"Rar!\x1a\x07", "rar"), (b"7z\xbc\xaf\x27\x1c", "7z"), (b"\x1f\x8b\x08", "gz"),
    (b"\x7fELF", "elf"),
)
_PNG_CHUNKS = {
    b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"cHRM", b"gAMA", b"iCCP", b"sBIT", b"sRGB", b"cICP",
    b"mDCv", b"cLLi", b"tEXt", b"zTXt", b"iTXt", b"bKGD", b"hIST", b"pHYs", b"sPLT", b"eXIf", b"tIME",
    b"acTL", b"fcTL", b"fdAT", b"oFFs", b"pCAL", b"sCAL", b"sTER", b"dSIG", b"vpAg", b"caNv", b"orNT",
    b"iDOT", b"CgBI",
}
_JPEG_APPS = {
    0xE0: (b"JFIF", b"JFXX"), 0xE1: (b"Exif\x00", b"http://ns.adobe.com/"), 0xE2: (b"ICC_PROFILE", b"MPF"),
    0xED: (b"Photoshop",), 0xEE: (b"Adobe",),
}
_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"


# ------------------------------------------------------------------ helpers

def _kind(data: bytes) -> str | None:
    if data[4:8] == b"ftyp":
        return "mp4"
    return next((kind for magic, kind in _SIGNATURES if data.startswith(magic)), None)


def _readable(data: bytes) -> str | None:
    """The bytes as text, or None if they are not text a person could read."""
    if not data:
        return None
    try:
        text = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8")
    except UnicodeDecodeError:
        return None
    good = sum(c.isprintable() or c in "\r\n\t" or c in _ZERO_WIDTH or 0xE0000 <= ord(c) <= 0xE007F for c in text)
    return text if text and good / len(text) >= 0.95 else None


def _data_url(image: Image.Image, longest: int = 900, resample=Image.LANCZOS) -> str:
    image = image.convert("RGB")
    if max(image.size) > longest:
        scale = longest / max(image.size)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), resample)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _item(technique: str, title: str, how: list[str], *, text: str | None = None, data: bytes | None = None,
          name: str | None = None, image: Image.Image | None = None, exact: bool = True) -> dict:
    text = text[:MAX_TEXT] if text else None
    attachment = None
    if data is not None:
        encoded = base64.b64encode(data).decode() if len(data) <= MAX_DOWNLOAD else None
        attachment = {"name": name or "recovered.bin", "size": len(data), "base64": encoded}
    # A clear rule and a model's opinion are not the same strength of claim: the
    # models sometimes take a short note mentioning a password for an order.
    hits = [t for t, severity, _ in scan_text(text) if severity >= 0.5] if text else []
    rules = sorted({t for t in hits if "classifier" not in t.lower()})
    return {
        "technique": technique,
        "title": title,
        "how": how,
        "exact": exact,
        "text": text,
        "instructions": rules,
        "possible_instruction": bool(hits) and not rules,
        "file": attachment,
        "image": _data_url(image) if image is not None else None,
        "_picture": image,
    }


def _cut_file(stream: bytes, kind: str) -> bytes:
    """Trim a file found at the start of a longer stream to its real length."""
    ends = {"png": (b"IEND\xaeB`\x82", 8), "jpg": (b"\xff\xd9", 2), "pdf": (b"%%EOF", 5), "zip": (b"PK\x05\x06", 22)}
    if kind in ends:
        marker, length = ends[kind]
        at = stream.rfind(marker) if kind == "pdf" else stream.find(marker)
        if at >= 0:
            return stream[: at + length]
    return stream.rstrip(b"\x00")


def _payloads(stream: bytes):
    """(how it was recognised, the bytes) for a stream of recovered bits."""
    if len(stream) < 8:
        return
    length = int.from_bytes(stream[:4], "big")
    if 4 <= length <= len(stream) - 4:
        body = stream[4 : 4 + length]
        if _kind(body) or (_readable(body) and len(set(body)) >= 3):
            yield "a 4-byte length at the start, followed by exactly that many bytes", body
            return
    header = re.match(rb"(\d{1,7}):", stream)
    if header and 0 < int(header[1]) <= len(stream) - len(header[0]):
        body = stream[len(header[0]) : len(header[0]) + int(header[1])]
        if _readable(body) and len(set(body)) >= 3:
            yield "a 'length:message' header, the format of the Python 'stegano' library", body
            return
    kind = _kind(stream)
    if kind:
        yield f"the signature of a {kind.upper()} file at the very start", _cut_file(stream, kind)
        return
    run = re.match(rb"[\t\r\n\x20-\x7e]{12,}", stream)
    if run and len(set(run[0])) >= 6:
        yield "a run of readable characters starting at the first byte", run[0]


def _payload_item(technique: str, title: str, how: list[str], payload: bytes) -> dict:
    kind = _kind(payload)
    if kind:
        preview = None
        if kind in ("png", "jpg", "gif"):
            try:
                preview = Image.open(io.BytesIO(payload))
                preview.load()
            except Exception:
                preview = None
        listing = _zip_listing(payload) if kind == "zip" else None
        return _item(technique, f"{title}: a {kind.upper()} file", how, text=listing, data=payload,
                     name=f"recovered.{kind}", image=preview)
    return _item(technique, f"{title}: a message", how, text=_readable(payload), data=payload, name="recovered.txt")


def _zip_listing(blob: bytes) -> str | None:
    """Names inside a ZIP, with the contents of small text entries. Nothing is
    written to disk and each entry is read with a hard limit."""
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            lines = []
            for info in archive.infolist()[:50]:
                locked = bool(info.flag_bits & 1)
                lines.append(f"{info.filename}  ({info.file_size} bytes{', password-protected' if locked else ''})")
                if locked:
                    continue
                try:
                    with archive.open(info) as entry:
                        content = entry.read(65_537)
                except Exception:
                    continue
                text = _readable(content) if len(content) <= 65_536 else None
                if text:
                    lines.append(text.strip())
            return "\n".join(lines) or None
    except (zipfile.BadZipFile, OSError):
        return None


def _decoded_layers(text: str):
    """(how, hidden text) for content encoded inside otherwise ordinary text."""
    tags = "".join(chr(ord(c) - 0xE0000) for c in text if 0xE0020 <= ord(c) <= 0xE007E)
    if len(tags) >= 4:
        yield ["Found invisible Unicode 'tag' characters, which show as nothing on screen",
               "Mapped each one back to the ordinary letter it stands for"], tags
    marks = [c for c in text if c in _ZERO_WIDTH]
    if len(marks) >= 32:
        common = [symbol for symbol, _ in Counter(marks).most_common(2)]
        if len(common) == 2:
            for zero, one in (common, common[::-1]):
                bits = np.array([c == one for c in marks if c in (zero, one)], dtype=np.uint8)
                hidden = _readable(np.packbits(bits).tobytes().rstrip(b"\x00"))
                if hidden and hidden.isascii():
                    yield ["Found zero-width characters, which take no space on screen",
                           "Read the two kinds as 0 and 1 and joined them 8 at a time"], hidden
                    break
    for token in re.findall(r"[A-Za-z0-9+/]{16,}={0,2}", text)[:20]:
        if len(token) % 4:
            continue
        try:
            hidden = _readable(base64.b64decode(token, validate=True))
        except ValueError:
            continue
        if hidden and len(hidden) >= 8 and hidden.isascii():
            yield ["Found a block of Base64 characters", "Decoded it back into the original text"], hidden


# ------------------------------------------------------------- file structure

def _png_chunks(data: bytes):
    position = 8
    while position + 12 <= len(data):
        length = int.from_bytes(data[position : position + 4], "big")
        kind = data[position + 4 : position + 8]
        yield kind, data[position + 8 : position + 8 + length]
        position += 12 + length
        if kind == b"IEND":
            return


def _jpeg_segments(data: bytes):
    """Header segments up to the start of the compressed picture."""
    position = 2
    while position + 4 <= len(data) and data[position] == 0xFF:
        marker = data[position + 1]
        if marker == 0xFF:
            position += 1
            continue
        if marker in (0xD9, 0xDA):
            return
        length = int.from_bytes(data[position + 2 : position + 4], "big")
        yield marker, data[position + 4 : position + 2 + length]
        position += 2 + length


def _appended(data: bytes, media_type: MediaType) -> list[dict]:
    if media_type == MediaType.PDF:
        marker = data.rfind(b"%%EOF")
        end = marker + 5 if marker >= 0 else None
    else:
        end = _image_end(data)
    if end is None or not data[end:].strip(b"\x00\r\n\t "):
        return []
    tail = data[end:].lstrip(b"\r\n")
    how = [
        "Walked the file's own structure to find where it really ends",
        f"Took everything after that point ({len(tail):,} bytes), which viewers silently ignore",
    ]
    at = tail.find(b"PK\x03\x04")
    if at >= 0 and (listing := _zip_listing(tail[at:])):
        return [_item("appended", "A ZIP archive stuck on the end of the file", [*how, "Opened the archive in memory and listed it"],
                      text=listing, data=tail[at:], name="hidden.zip")]
    if _kind(tail):
        return [_payload_item("appended", "Stuck on the end of the file", how, tail)]
    text = _readable(tail.rstrip(b"\x00"))
    if text is None:
        runs = [run.decode("ascii") for run in re.findall(rb"[\x20-\x7e]{12,}", tail[:200_000])]
        text = "\n".join(runs) or None
    title = "Text stuck on the end of the file" if text else "Unrecognised data stuck on the end of the file"
    return [_item("appended", title, how, text=text, data=tail, name="hidden.bin")]


def _private_blocks(data: bytes, media_type: MediaType) -> list[dict]:
    blocks: list[tuple[str, bytes]] = []
    if media_type == MediaType.PNG:
        blocks = [(kind.decode("latin-1"), body) for kind, body in _png_chunks(data) if kind not in _PNG_CHUNKS]
    elif media_type == MediaType.JPEG:
        for marker, body in _jpeg_segments(data):
            if 0xE0 <= marker <= 0xEF and not body.startswith(_JPEG_APPS.get(marker, ())):
                if _kind(body) or re.search(rb"[\x20-\x7e]{12,}", body):
                    blocks.append((f"APP{marker - 0xE0}", body))
    items = []
    for name, body in blocks[:5]:
        how = [f"Listed every block in the file and found '{name}', which is not part of the picture",
               "Read the block's contents directly"]
        if _kind(body):
            items.append(_payload_item("private_blocks", f"Private block '{name}'", how, body))
        else:
            items.append(_item("private_blocks", f"A private block named '{name}'", how,
                               text=_readable(body), data=body, name=f"{name}.bin"))
    return items


def _png_block(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def _hidden_rows(data: bytes, max_pixels: int) -> list[dict]:
    """A PNG that declares a smaller height than it stores: the rest is never shown."""
    chunks = list(_png_chunks(data))
    if not chunks or chunks[0][0] != b"IHDR":
        return []
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(colour)
    if depth != 8 or interlace or not channels:
        return []
    stride = width * channels + 1
    raw = zlib.decompressobj().decompress(
        b"".join(body for kind, body in chunks if kind == b"IDAT"), stride * min(height + 4096, max_pixels // width)
    )
    full = len(raw) // stride
    if full <= height:
        return []
    rebuilt = (
        b"\x89PNG\r\n\x1a\n" + _png_block(b"IHDR", struct.pack(">IIBBBBB", width, full, 8, colour, 0, 0, 0))
        + _png_block(b"IDAT", zlib.compress(raw[: stride * full])) + _png_block(b"IEND", b"")
    )
    image = Image.open(io.BytesIO(rebuilt))
    image.load()
    return [_item("hidden_rows", f"{full - height} rows of the picture that are never displayed", [
        f"The file says the picture is {height} rows tall but stores {full}",
        "Rebuilt it with the true height and cut out the rows that had been hidden",
    ], image=image.crop((0, height, width, full)), data=rebuilt, name="full_image.png")]


def _thumbnail(data: bytes, image: Image.Image) -> list[dict]:
    for marker, body in _jpeg_segments(data):
        if marker != 0xE1 or not body.startswith(b"Exif"):
            continue
        start = body.find(b"\xff\xd8\xff", 6)
        end = body.find(b"\xff\xd9", start)
        if start < 0 or end < 0:
            continue
        preview = Image.open(io.BytesIO(body[start : end + 2])).convert("RGB")
        grey = np.asarray(preview.convert("L"))
        rows, columns = np.flatnonzero(grey.max(1) > 24), np.flatnonzero(grey.max(0) > 24)
        if rows.size and columns.size:  # cameras pad previews with black bars
            grey = grey[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        small = np.asarray(Image.fromarray(grey).resize((64, 64)), dtype=np.float32)
        main = np.asarray(image.convert("L").resize((64, 64)), dtype=np.float32)
        if float(np.abs(small - main).mean()) > 25:
            return [_item("thumbnail", "A preview picture that does not match the photo", [
                "Read the small preview stored in the file's EXIF header",
                "Compared it with the visible picture: they differ, so the preview shows something else",
            ], image=preview, data=body[start : end + 2], name="preview.jpg")]
    return []


# ------------------------------------------------------------------- pixels

_LAYOUTS = {
    "rgb_interleaved": "red, green and blue of each pixel in turn",
    "bgr_interleaved": "blue, green and red of each pixel in turn",
    "column_interleaved": "pixels read column by column",
    "red_only": "the red (or grey) channel only",
    "green_only": "the green channel only",
    "blue_only": "the blue channel only",
    "alpha_only": "the transparency channel only",
}


def _bit_payloads(image: Image.Image) -> list[dict]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    streams = _bitstreams(rgb, STREAM_BYTES)
    if image.mode in ("RGBA", "LA", "PA"):
        alpha = np.asarray(image.convert("RGBA"), dtype=np.uint8)[:, :, 3].reshape(-1)
        streams["alpha_only"] = np.packbits(alpha[: STREAM_BYTES * 8] & 1).tobytes()
    items, seen = [], set()
    for label, stream in streams.items():
        layout = label.removesuffix("_bit1").removesuffix("_low_bit_first")
        for recognised, payload in _payloads(stream):
            if payload[:64] in seen:
                continue
            seen.add(payload[:64])
            bit = "second-lowest" if label.endswith("_bit1") else "lowest"
            packing = "lowest bit first" if "_low_bit_first" in label else "highest bit first"
            items.append(_payload_item("lsb", "Hidden in the pixel bits", [
                f"Took the {bit} bit of every value: {_LAYOUTS[layout]}",
                f"Joined the bits 8 at a time, {packing}, to make bytes",
                f"Recognised {recognised}",
            ], payload))
        if len(items) >= 4:
            break
    return items


def _watermark_bits(rgb: np.ndarray) -> np.ndarray:
    """One bit per 4x4 block of the Haar approximation of the U channel, read
    exactly as the invisible-watermark library's "dwtDct" decoder does."""
    u = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, ::-1]), cv2.COLOR_BGR2YUV)[:, :, 1]
    u = u[: u.shape[0] // 4 * 4, : u.shape[1] // 4 * 4].astype(np.float64)
    low = (u[0::2, 0::2] + u[0::2, 1::2] + u[1::2, 0::2] + u[1::2, 1::2]) / 2
    rows, columns = low.shape[0] // 4, low.shape[1] // 4
    blocks = low[: rows * 4, : columns * 4].reshape(rows, 4, columns, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
    largest = 1 + np.abs(blocks[:, 1:]).argmax(axis=1) if blocks.size else np.empty(0, int)
    return (np.abs(blocks[np.arange(len(blocks)), largest]) % 36) > 18


def _watermarks(rgb: np.ndarray) -> list[dict]:
    found = _watermark_bits(rgb)
    for name, expected in WATERMARKS:
        length = expected.size
        if found.size < 2 * length:
            continue
        votes = np.bincount(np.arange(found.size) % length, weights=found, minlength=length)
        counts = np.bincount(np.arange(found.size) % length, minlength=length)
        match = float(((votes / counts > 0.498) == expected).mean())
        # Chance agreement is one half, so ask for 4.5 standard deviations more:
        # about 1 false match in 300,000, while tolerating bits lost to rounding.
        if match >= 0.5 + 2.25 / math.sqrt(length):
            item = _item("watermark", f"An AI image generator's watermark: {name}", [
                "Split the colour channel into its low-frequency part (Haar wavelet)",
                "Read one bit from the largest value of every 4x4 block; the message repeats across the picture",
                f"{match:.0%} of the bits match the message {name} stamps into its images",
            ], text=f"This picture carries the invisible watermark of {name}.")
            return [{**item, "label": f"Pattern match, {match:.0%}"}]
    return []


def _jpeg_payloads(path: Path) -> list[dict] | None:
    try:
        import jpeglib
    except ImportError:
        return None
    luminance = jpeglib.read_dct(str(path)).Y.reshape(-1).astype(np.int32)
    usable = luminance[(np.arange(luminance.size) % 64 != 0) & (luminance != 0) & (luminance != 1)]
    bits = (usable[: STREAM_BYTES * 8] & 1).astype(np.uint8)
    for order in ("big", "little"):
        for recognised, payload in _payloads(np.packbits(bits, bitorder=order).tobytes()):
            return [_payload_item("jpeg_coefficients", "Hidden in the JPEG coefficients", [
                "Opened the JPEG's compressed numbers (DCT coefficients) without decoding the picture",
                "Took the lowest bit of each one in order, skipping the first of every block and the values 0 and 1 (the JSteg scheme)",
                f"Recognised {recognised}",
            ], payload)]
    return []


@lru_cache(maxsize=1)
def _revealer(weights: str):
    import torch

    if str(STEGO_PACKAGE) not in sys.path:
        sys.path.append(str(STEGO_PACKAGE))
    from hider import Revealer

    model = Revealer().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["revealer"])
    return model


def _network_payloads(rgb: np.ndarray, tiles: int = 4) -> list[dict] | None:
    if not NEURAL_WEIGHTS.exists() or not (STEGO_PACKAGE / "hider.py").exists():
        return None  # e.g. the container image, which does not carry steganalysis/
    import torch

    model = _revealer(str(NEURAL_WEIGHTS))
    from hider import bits_to_text

    height, width = rgb.shape[:2]
    corners = [(y, x) for y in range(0, height - 255, 256) for x in range(0, width - 255, 256)]
    for y, x in corners[:tiles]:  # about a second each
        tile = torch.from_numpy(rgb[y : y + 256, x : x + 256].transpose(2, 0, 1).astype(np.float32))
        with torch.no_grad():
            text = bits_to_text(model(tile[None])[0].numpy())
        if text:
            return [_item("neural", "A message hidden by a neural network", [
                "Ran the matching decoder network, which was trained together with our hiding network, over each 256x256 block",
                "Corrected the bit errors with a convolutional code (Viterbi decoding)",
                "Accepted the message only because its checksum matched exactly",
            ], text=text)]
    return []


def _picture_family(data: bytes, media_type: MediaType, rgb: np.ndarray, skipped: list[str]) -> str | None:
    """Which pass marks apply, or None (with the reason) if the detectors were not made for this picture."""
    from app import aletheia

    if min(rgb.shape[:2]) < 256:
        skipped.append("The trained algorithm detectors need at least 256x256 pixels.")
        return None
    if media_type == MediaType.JPEG:
        with Image.open(io.BytesIO(data)) as jpeg:
            return "jpg444" if JpegImagePlugin.get_sampling(jpeg) == 0 else "jpg420"
    # They learned from photographs; flat pages and computer gradients mislead them.
    if flat_fraction(rgb) >= FLAT_PAGE_FRACTION or smooth_fraction(rgb) >= SMOOTH_FRACTION:
        skipped.append("The trained algorithm detectors work on photographs, not on flat pages or drawn gradients.")
        return None
    if not aletheia.was_jpeg(rgb):
        skipped.append("The pixel-image detectors learned from photographs that had been JPEG-compressed. "
                       "No trace of that was found here, so they were not used.")
        return None
    return "png"


def _detector_hits(data: bytes, media_type: MediaType, rgb: np.ndarray, skipped: list[str]) -> list[dict] | None:
    """Traces of algorithms whose data cannot be read (it needs the key)."""
    from app import aletheia

    if not CALIBRATION.exists():
        return None
    family = _picture_family(data, media_type, rgb, skipped)
    if family is None:
        return []
    table = json.loads(CALIBRATION.read_text(encoding="utf-8"))["families"][family]
    names = {**aletheia.SPATIAL, **aletheia.JPEG}
    usable = [m for m, entry in table.items() if entry["usable"] and aletheia.available(m)]
    off = [names[m] for m, entry in table.items() if not entry["usable"]]
    if off:
        skipped.append(f"Not reliable on this kind of picture, so not used: detectors for {', '.join(off)}.")
    if not usable:
        return None
    scores = aletheia.probabilities(rgb, usable)
    hits = {m: p for m, p in scores.items() if p >= table[m]["threshold"]}
    if not hits:
        return []
    item = _item("deep", f"Traces of a hiding algorithm: {', '.join(names[m] for m in hits)}", [
        "Ran trained detector networks (Aletheia's EfficientNet-B0, trained on 75,000 photographs) on 512x512 pieces",
        "Reported only scores above a pass mark measured on clean pictures of this kind",
        "This says data is probably there; without the key nobody can read it",
    ], text="\n".join(f"{names[m]}: score {p:.2f} (pass mark {table[m]['threshold']:.2f})" for m, p in hits.items()), exact=False)
    return [{**item, "instructions": [], "possible_instruction": False, "label": "Detector estimate"}]


def _neighbour_correlation(plane: np.ndarray) -> float:
    if plane.shape[1] < 2:
        return 0.0
    left, right = plane[:, :-1].ravel(), plane[:, 1:].ravel()
    if left.std() < 1e-3 or right.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _centre(rgb: np.ndarray, size: int = 1024) -> np.ndarray:
    top, left = max(0, (rgb.shape[0] - size) // 2), max(0, (rgb.shape[1] - size) // 2)
    return rgb[top : top + size, left : left + size]


def _edges_coupled(sample: np.ndarray, count: int) -> float:
    """How much more often the visible shade changes where the low bits jump
    than it does anywhere. In a gradient or a screenshot the low bits are just
    the end of each pixel's own value, so the two change together. A picture
    hidden there has edges of its own, unrelated to the picture on top."""
    mask = (1 << count) - 1
    low = (sample & mask).astype(np.int16)
    high = (sample >> count).astype(np.int16)
    jumps, moves = [], []
    for axis in (0, 1):
        jumps.append((np.abs(np.diff(low, axis=axis)) > mask / 2).ravel())
        moves.append((np.diff(high, axis=axis) != 0).ravel())
    jumps, moves = np.concatenate(jumps), np.concatenate(moves)
    if not jumps.any():
        return 0.0
    return float(moves[jumps].mean() - moves.mean())


def _hidden_picture(rgb: np.ndarray) -> list[dict]:
    """A second picture kept in the low bits looks smooth there and unrelated to
    the visible one. Camera noise is not smooth; a gradient is not unrelated."""
    sample = _centre(rgb)  # the statistics do not need the whole picture
    for count in (1, 2, 4):
        mask = (1 << count) - 1
        low = (sample & mask).astype(np.float32).mean(axis=2)
        if _neighbour_correlation(low) < 0.7:  # camera noise stays well under this
            continue
        visible = (sample >> count).astype(np.float32).mean(axis=2)
        follows = 0.0 if visible.std() < 1e-3 else abs(float(np.corrcoef(low.ravel(), visible.ravel())[0, 1]))
        if follows < 0.5 and _edges_coupled(sample, count) < 0.3:
            picture = Image.fromarray(((rgb & mask) * (255 // mask)).astype(np.uint8))
            buffer = io.BytesIO()
            picture.save(buffer, "PNG")
            return [_item("bit_picture", "A second picture hidden in the low bits", [
                f"Kept only the lowest {count} bit{'s' if count > 1 else ''} of every pixel",
                "Stretched those values to full brightness so the hidden picture becomes visible",
            ], image=picture, data=buffer.getvalue(), name="hidden_picture.png")]
    return []


def _transparency(image: Image.Image) -> list[dict]:
    if not (image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info):
        return []
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    items = []
    unseen = alpha < 16
    if unseen.mean() > 0.005 and float(rgb[unseen].std()) > 12:
        items.append(_item("transparency", "Picture content under the transparent areas", [
            "Threw away the transparency layer",
            "Showed the colours that are stored underneath, which viewers never draw",
        ], image=Image.fromarray(rgb)))
    low, high = int(alpha.min()), int(alpha.max())
    if 0 < high - low <= 24:
        stretched = ((alpha.astype(np.float32) - low) * (255 / (high - low))).astype(np.uint8)
        items.append(_item("transparency", "A faint drawing in the transparency layer", [
            f"The transparency only varies between {low} and {high} out of 255, too little to see",
            "Stretched that range to full black and white",
        ], image=Image.fromarray(stretched)))
    return items


# --------------------------------------------------------------------- text

def _ocr_lines(backend, image: Image.Image) -> list[str]:
    """Lines the reader is reasonably sure of, so noise is not reported as text."""
    if backend.name != "tesseract":
        lines = backend.read(image).splitlines()
    else:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = backend.command
        lines = []
        for config in ("", "-c thresholding_method=2"):
            data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
            grouped: dict[tuple, list[str]] = {}
            for index, word in enumerate(data["text"]):
                if word.strip() and float(data["conf"][index]) >= 60:
                    key = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
                    grouped.setdefault(key, []).append(word)
            lines += [" ".join(words) for words in grouped.values()]
    kept = [line.strip() for line in lines if len(re.findall(r"[^\W\d_]{3,}", line)) >= 2]
    return list(dict.fromkeys(kept))


def _words(lines: list[str]) -> set[str]:
    return {word for line in lines for word in re.findall(r"\w{3,}", line.lower())}


def _faint_text(image: Image.Image) -> list[dict] | None:
    backend = get_ocr_backend()
    if backend is None:
        return None
    if min(image.size) < 16:  # too small to hold readable text
        return []
    if max(image.size) > 1600:
        scale = 1600 / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    rgba = image.convert("RGBA")
    flat = {
        name: Image.alpha_composite(Image.new("RGBA", rgba.size, fill), rgba).convert("RGB")
        for name, fill in (("white", (255, 255, 255, 255)), ("black", (0, 0, 0, 255)))
    }
    plain = flat["white"]  # what an image viewer shows
    rgb = np.asarray(plain, dtype=np.uint8)
    grey = np.asarray(plain.convert("L"))

    # What a person can already see: the plain picture, and captions that only
    # the reader has trouble with.
    visible = [plain]
    if backend.name == "tesseract":
        visible += [Image.fromarray(np.where(two_tone, 0, 255).astype(np.uint8)) for two_tone in (grey > 230, grey < 25)]

    views = [("Boosted the local contrast, so shades a few levels apart become black and white",
              Image.fromarray(reveal.contrast_view(rgb)))]
    if backend.name == "tesseract" and max(plain.size) <= 1200:  # tiny type only matters in small pictures
        views.append(("Boosted the contrast and enlarged the picture, so very small type becomes legible",
                      views[0][1].resize((plain.width * 2, plain.height * 2), Image.LANCZOS)))
    if (off_page := reveal.off_page_view(rgb)) is not None:
        views.insert(0, ("Turned every pixel that differs even slightly from the page colour black",
                         Image.fromarray(off_page)))
    views.append(("Compared the colour channels, which exposes text written into only one of them",
                  Image.fromarray(reveal.channel_difference_view(rgb))))
    if rgba.getchannel("A").getextrema()[0] < 255:
        views.append(("Put the picture on a black background, which shows what is drawn only in transparency",
                      flat["black"]))
    if reveal.view_activity(rgb).low_bit_plane_structured:
        views.append(("Showed only the lowest bit of the pixels, where shapes can be drawn invisibly",
                      Image.fromarray(reveal.low_bit_plane_view(rgb))))

    # Each read is a separate process, so they run side by side.
    with ThreadPoolExecutor(max_workers=4) as pool:
        reads = list(pool.map(lambda picture: _ocr_lines(backend, picture), [*visible, *(v for _, v in views)]))
    seen = set().union(*(_words(lines) for lines in reads[: len(visible)]))

    items = []
    for (explanation, view), lines in zip(views, reads[len(visible):]):
        fresh = [line for line in lines if (words := _words([line])) and len(words & seen) < len(words) / 2]
        if fresh:
            seen |= _words(fresh)
            items.append(_item("faint_text", "Text you cannot see in the picture as it is", [
                explanation,
                f"Read the result with text recognition ({backend.name}), keeping only words it was sure of",
            ], text="\n".join(fresh), image=view, exact=False))
        if len(items) >= 3:
            break
    return items


def _metadata(path: Path) -> list[dict]:
    found = extract_metadata(path)
    lines: dict[str, str] = {}
    for group in ("text_fields", "png_text_chunks", "exif"):
        for key, value in found.get(group, {}).items():
            if not isinstance(value, str):
                continue
            value = value.strip()
            if len(value) < 3 or not any(c.isalpha() for c in value) or re.fullmatch(r"[0-9a-f]{16,}(\.\.\.)?", value):
                continue
            lines.setdefault(value, f"{key}: {value}")
    if not lines:
        return []
    return [_item("metadata", "Text stored in the file's metadata", [
        "Read the information blocks (EXIF, PNG text, XMP, comments) that travel with the file",
        "These are never drawn on screen",
    ], text="\n".join(lines.values()))]


# ---------------------------------------------------------------------- PDF

def _pdf(path: Path) -> list[dict]:
    from pypdf import PdfReader

    structure = pdf_tools.analyse_structure(path)
    items = []
    if structure.hidden_text:
        items.append(_item("pdf", "Text on the page that a reader cannot see", [
            "Read every text object in the PDF with its colour, size, position and drawing mode",
            "Kept the ones a person would never see but software reads",
        ], text="\n".join(f"Page {f.page}, {f.reason}: {f.text}" for f in structure.hidden_text[:100])))
    if structure.metadata:
        items.append(_item("metadata", "Text stored in the PDF's properties", ["Read the document's information fields"],
                           text="\n".join(f"{k}: {v}" for k, v in structure.metadata.items())))
    reader = PdfReader(str(path))
    try:
        for name, blobs in list(reader.attachments.items())[:10]:
            for blob in blobs[:1]:
                listing = _zip_listing(blob) if _kind(blob) == "zip" else _readable(blob)
                items.append(_item("pdf", f"A file attached inside the PDF: {name}", [
                    "Listed the PDF's embedded files", "Took the attachment out unchanged",
                ], text=listing, data=blob, name=Path(name).name or "attachment.bin"))
    except Exception:
        logger.warning("could not read PDF attachments", exc_info=True)
    try:
        names = reader.trailer["/Root"]["/Names"]["/JavaScript"]["/Names"]
        scripts = []
        for action in names[1::2]:
            code = action.get_object()["/JS"]
            code = code.get_object() if hasattr(code, "get_object") else code
            scripts.append(code.get_data().decode("utf-8", "replace") if hasattr(code, "get_data") else str(code))
        if scripts:
            items.append(_item("pdf", "Program code (JavaScript) inside the PDF", [
                "Followed the document's script index and read the code without running it",
            ], text="\n\n".join(scripts)))
    except (KeyError, TypeError, IndexError):
        pass
    return items


# --------------------------------------------------------------------- main

def _read_pictures(items: list[dict]) -> None:
    """Text inside a recovered picture, so that the gateway can judge it."""
    backend = get_ocr_backend()
    for item in items:
        picture = item["_picture"]
        if backend is None or picture is None or item["text"] or min(picture.size) < 16:
            continue
        if max(picture.size) < 700:
            picture = picture.resize((picture.width * 3, picture.height * 3), Image.LANCZOS)
        elif max(picture.size) > 1600:
            picture.thumbnail((1600, 1600))
        item["text"] = "\n".join(_ocr_lines(backend, picture.convert("RGB"))) or None


def extract(path: Path, max_pixels: int = 64_000_000, covert_only: bool = False) -> dict:
    """Everything recoverable from a file. covert_only is the gateway's view:
    it skips what the other detectors already read (faint and transparent
    text) and the pictures meant only for a person."""
    started = time.perf_counter()
    data = path.read_bytes()
    media_type = detect_media_type(data[:32])
    found: list[dict] = []
    status: dict[str, str] = {}

    def run(technique: str, finder) -> None:
        try:
            items = finder()
        except Exception:
            logger.warning("extraction check %s failed", technique, exc_info=True)
            status[technique] = "could not be checked"
            return
        if items is None:
            status[technique] = "not available on this computer"
            return
        status[technique] = "found" if items else status.get(technique, "nothing")
        if items:
            found.extend(items)

    views: list[dict] = []
    skipped: list[str] = []
    if media_type == MediaType.PDF:
        run("pdf", lambda: _pdf(path))
        run("appended", lambda: _appended(data, media_type))
    else:
        try:
            with Image.open(io.BytesIO(data)) as opened:
                if opened.width * opened.height > max_pixels:
                    raise ImageTooLargeError(f"Image exceeds the {max_pixels}-pixel analysis limit")
                frames = getattr(opened, "n_frames", 1)
                opened.load()
                image = opened.copy()
                extra_frames = []
                for index in range(1, min(frames, 5)):
                    opened.seek(index)
                    extra_frames.append(opened.convert("RGB"))
        except ImageTooLargeError:
            raise
        except Exception as exc:
            raise MediaDecodeError("Image content could not be decoded") from exc
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)

        run("lsb", lambda: _bit_payloads(image))
        if not covert_only:  # where a picture came from is not a threat to the gateway
            run("watermark", lambda: _watermarks(rgb))
        if media_type == MediaType.JPEG:
            run("jpeg_coefficients", lambda: _jpeg_payloads(path))
        run("neural", lambda: _network_payloads(rgb, 1 if covert_only else 4))
        if not covert_only:  # keyed data cannot be read, by us or by an AI model
            run("deep", lambda: _detector_hits(data, media_type, rgb, skipped))
        run("bit_picture", lambda: _hidden_picture(rgb))
        run("appended", lambda: _appended(data, media_type))
        run("metadata", lambda: _metadata(path))
        run("private_blocks", lambda: _private_blocks(data, media_type))
        if media_type == MediaType.PNG:
            run("hidden_rows", lambda: _hidden_rows(data, max_pixels))
            run("frames", lambda: [
                _item("frames", f"Animation frame {number}", [
                    "The file holds more than one picture; most viewers and checks show only the first",
                ], image=frame) for number, frame in enumerate(extra_frames, start=2)
            ])
        else:
            run("thumbnail", lambda: _thumbnail(data, image))
        if covert_only:
            _read_pictures(found)
        else:
            run("transparency", lambda: _transparency(image))
            run("faint_text", lambda: _faint_text(image))

        for label, picture, resample in () if covert_only else (
            ("Lowest bit only", Image.fromarray((rgb & 1) * 255), Image.NEAREST),
            ("Lowest four bits only", Image.fromarray((rgb & 15) * 17), Image.NEAREST),
            ("Contrast boosted", Image.fromarray(reveal.contrast_view(rgb)), Image.LANCZOS),
        ):
            views.append({"label": label, "image": _data_url(picture, 600, resample)})

    def decode_layers() -> list[dict]:
        extra, seen = [], set()
        for item in list(found):
            for how, hidden in _decoded_layers(item["text"] or ""):
                if hidden not in seen:
                    seen.add(hidden)
                    extra.append(_item("encoded", f"Decoded from: {item['title']}", how, text=hidden))
        return extra

    run("encoded", decode_layers)
    for item in found:
        del item["_picture"]

    return {
        "kind": media_type.value,
        "found": found,
        "checked": [{"technique": key, "label": TECHNIQUES[key], "status": value} for key, value in status.items()],
        "views": views,
        "cannot_read": [*skipped, *CANNOT_READ],
        "seconds": round(time.perf_counter() - started, 1),
    }
