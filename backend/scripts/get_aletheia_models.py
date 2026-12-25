"""Fetch Aletheia's trained steganalysis networks and convert them to PyTorch.

    python -I scripts/get_aletheia_models.py            # download, check, convert
    python -I scripts/get_aletheia_models.py --download-only

Source: https://github.com/daniellerch/aletheia (MIT licence, Daniel Lerch).
EfficientNet-B0 detectors trained on ALASKA2. The weight files are downloaded
and read as data only; nothing from that repository is executed. Converted
files go to backend/models/aletheia/ (not committed: about 160 MB). Converting
needs h5py once; the app itself does not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "backend" / "models" / "aletheia"
LISTING = "https://api.github.com/repos/daniellerch/aletheia/contents/aletheia-models"
# cover-against-stego models ("A"), one per method
METHODS = ("lsbr", "lsbm", "hill", "uniw", "steganogan", "steghide", "outguess", "nsf5", "juniw", "jmipod")


def filename(method: str) -> str:
    return f"effnetb0-A-alaska2-{method}.h5"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "aegis-gateway/1.0"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def git_blob_sha(data: bytes) -> str:
    """The fingerprint GitHub lists for a file."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    listed = {entry["name"]: entry for entry in json.loads(fetch(LISTING))}
    for method in METHODS:
        entry, target = listed[filename(method)], folder / filename(method)
        if target.exists() and git_blob_sha(target.read_bytes()) == entry["sha"]:
            print(f"{target.name}: already here", flush=True)
            continue
        data = fetch(entry["download_url"])
        if len(data) != entry["size"] or git_blob_sha(data) != entry["sha"]:
            raise SystemExit(f"{target.name}: does not match GitHub's fingerprint; not saved")
        target.write_bytes(data)
        print(f"{target.name}: {len(data) / 1e6:.1f} MB, fingerprint matches", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=ROOT / "steganalysis" / "data" / "aletheia_h5")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    download(args.download_dir)
    if not args.download_only:
        sys.path.insert(0, str(ROOT / "backend"))
        from app.aletheia import convert

        OUTPUT.mkdir(parents=True, exist_ok=True)
        for method in METHODS:
            convert(args.download_dir / filename(method), OUTPUT / f"{method}.pt")
            print(f"converted {method}", flush=True)


if __name__ == "__main__":
    main()
