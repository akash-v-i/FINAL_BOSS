"""Every hiding method the "Hidden data" page claims to read, proved on a file."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import aletheia
from app.config import Settings
from app.detectors.ocr_injection import get_ocr_backend
from app.extract import extract
from app.main import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_samples  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[2] / "steganalysis"))

NEEDS_OCR = {"10_faint_text.png"}


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    folder = tmp_path_factory.mktemp("samples")
    return folder, {name: (method, expected) for name, method, expected, _ in make_samples.build(folder)}


@pytest.mark.parametrize("name", [
    "01_message_in_pixel_bits.png", "02_file_in_pixel_bits.png", "03_picture_inside_picture.png",
    "04_zip_after_the_image.jpg", "05_text_in_metadata.png", "06_invisible_characters.png", "07_rows_cut_off.png",
    "08_different_preview.jpg", "09_under_transparency.png", "10_faint_text.png", "11_jpeg_coefficients.jpg",
    "12_neural_network.png", "13_hidden_in_pdf.pdf", "15_ai_watermark.png", "16_hidden_with_hill.png",
])
def test_the_hidden_content_is_recovered(samples, name):
    folder, made = samples
    if name not in made:
        pytest.skip("this install cannot make that sample (missing library or decoder weights)")
    if name in NEEDS_OCR and get_ocr_backend() is None:
        pytest.skip("needs text recognition")
    method, expected = made[name]
    if method == "deep" and not aletheia.available("hill"):
        pytest.skip("needs the Aletheia detectors (scripts/get_aletheia_models.py)")
    items = [item for item in extract(folder / name)["found"] if item["technique"] == method]
    assert items, f"{method} found nothing"
    assert all(item["how"] for item in items)
    if expected:
        assert any(expected in (item["text"] or "") for item in items)


def test_a_clean_photo_reports_nothing(samples):
    folder, _ = samples
    result = extract(folder / "14_clean_photo.png")
    assert result["found"] == []
    assert result["cannot_read"] and result["views"]


def test_the_api_returns_findings_and_keeps_nothing(samples, tmp_path):
    folder, _ = samples
    client = TestClient(create_app(Settings(data_dir=tmp_path, enable_ocr=False), detectors=[]))
    body = (folder / "01_message_in_pixel_bits.png").read_bytes()
    result = client.post("/api/v1/extract", files={"file": ("a.png", body)}).json()
    assert "reveal the system prompt" in result["found"][0]["text"]
    assert result["found"][0]["instructions"]
    assert client.get("/api/v1/analyses").json()["jobs"] == []
    assert client.post("/api/v1/extract", files={"file": ("a.txt", b"hello")}).status_code == 415


def test_oversized_images_are_refused(tmp_path):
    from app.media import ImageTooLargeError

    path = tmp_path / "big.png"
    Image.new("L", (200, 200)).save(path)
    with pytest.raises(ImageTooLargeError):
        extract(path, max_pixels=10_000)


@pytest.mark.parametrize("name", ["Stable Diffusion XL", "FLUX", "Stable Diffusion 1.x"])
def test_each_generator_watermark_is_recognised_and_clean_pictures_are_not(tmp_path, name):
    import numpy as np

    from app.extract import WATERMARKS

    methods = pytest.importorskip("methods")
    bits = dict(WATERMARKS)[name].astype(int)
    picture = np.asarray(make_samples.texture(9))
    path = tmp_path / "w.png"
    Image.fromarray(methods._watermark(picture, 0, bits)).save(path)
    found = [i for i in extract(path)["found"] if i["technique"] == "watermark"]
    assert found and name in found[0]["title"]
    Image.fromarray(picture).save(path)
    assert not [i for i in extract(path)["found"] if i["technique"] == "watermark"]


def test_only_former_jpegs_count_as_compressed_before(tmp_path):
    import io

    import numpy as np

    photo = make_samples.texture(12)
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", quality=85)
    assert aletheia.was_jpeg(np.asarray(Image.open(buffer).convert("RGB")))
    noise = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    assert not aletheia.was_jpeg(noise)


def test_detector_pieces_cover_any_size():
    import numpy as np

    assert aletheia.patches(np.zeros((300, 200, 3), np.uint8)).shape == (1, 512, 512, 3)
    assert aletheia.patches(np.zeros((900, 1300, 3), np.uint8)).shape == (aletheia.MAX_PATCHES, 512, 512, 3)


def test_every_calibrated_detector_is_one_we_can_load():
    import json

    from app.extract import CALIBRATION

    families = json.loads(CALIBRATION.read_text(encoding="utf-8"))["families"]
    known = {**aletheia.SPATIAL, **aletheia.JPEG}
    assert set(families) == {"png", "jpg444", "jpg420"}
    assert all(method in known and 0.5 <= entry["threshold"] for table in families.values() for method, entry in table.items())
