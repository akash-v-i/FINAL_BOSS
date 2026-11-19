from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(data_dir=tmp_path, enable_ocr=False, cnn_model_path=tmp_path / "absent.pt")
    app = create_app(settings=settings)
    return TestClient(app)


def test_health(tmp_path: Path):
    client = _client(tmp_path)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_rejects_non_image(tmp_path: Path):
    client = _client(tmp_path)
    response = client.post(
        "/api/v1/analyses", files={"file": ("note.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 415


def test_upload_and_analysis_completes(tmp_path: Path, clean_image: Path):
    client = _client(tmp_path)
    with clean_image.open("rb") as f:
        response = client.post("/api/v1/analyses", files={"file": ("clean.png", f, "image/png")})
    assert response.status_code == 202
    job_id = response.json()["id"]

    for _ in range(50):
        job = client.get(f"/api/v1/analyses/{job_id}").json()
        if job["status"] in {"completed", "partially_completed", "failed"}:
            break
        time.sleep(0.1)

    assert job["status"] in {"completed", "partially_completed"}, job
    assert "risk" in job["result"]
    assert job["result"]["risk"]["risk_level"] in {"safe", "suspicious", "malicious"}


def test_duplicate_upload_is_served_from_cache(tmp_path: Path, clean_image: Path):
    """Byte-identical re-upload should complete near-instantly by reusing the
    prior result, instead of re-running every detector."""
    client = _client(tmp_path)

    def upload_and_wait():
        with clean_image.open("rb") as f:
            response = client.post("/api/v1/analyses", files={"file": ("clean.png", f, "image/png")})
        job_id = response.json()["id"]
        for _ in range(50):
            job = client.get(f"/api/v1/analyses/{job_id}").json()
            if job["status"] in {"completed", "partially_completed", "failed"}:
                return job
            time.sleep(0.1)
        return job

    first = upload_and_wait()
    assert first["status"] in {"completed", "partially_completed"}

    second_response = None
    with clean_image.open("rb") as f:
        second_response = client.post("/api/v1/analyses", files={"file": ("clean-again.png", f, "image/png")})
    second_job_id = second_response.json()["id"]
    # A cached response is written synchronously by the endpoint itself, no
    # background task involved -- it should already be completed right away.
    second = client.get(f"/api/v1/analyses/{second_job_id}").json()
    assert second["status"] == "completed"
    assert second["result"]["risk"] == first["result"]["risk"]


def test_image_and_thumbnail_endpoints(tmp_path: Path, clean_image: Path):
    client = _client(tmp_path)
    with clean_image.open("rb") as f:
        response = client.post("/api/v1/analyses", files={"file": ("clean.png", f, "image/png")})
    job_id = response.json()["id"]

    image_response = client.get(f"/api/v1/analyses/{job_id}/image")
    assert image_response.status_code == 200
    assert image_response.headers["content-type"] == "image/png"
    assert len(image_response.content) > 0

    thumb_response = client.get(f"/api/v1/analyses/{job_id}/thumbnail")
    assert thumb_response.status_code == 200
    assert thumb_response.headers["content-type"] == "image/jpeg"
    # Thumbnail must actually be small -- the whole point is not shipping
    # the full-resolution original to every row in a list.
    assert len(thumb_response.content) < len(image_response.content)

    # Second request should be served from the cached file, not regenerated.
    thumb_response_2 = client.get(f"/api/v1/analyses/{job_id}/thumbnail")
    assert thumb_response_2.content == thumb_response.content


def test_image_endpoints_404_for_unknown_job(tmp_path: Path):
    client = _client(tmp_path)
    assert client.get("/api/v1/analyses/does-not-exist/image").status_code == 404
    assert client.get("/api/v1/analyses/does-not-exist/thumbnail").status_code == 404


def test_cached_verdict_is_not_reused_when_a_detector_version_changed():
    from app.main import _cache_is_current
    from app.schemas import ModuleResult

    class Det:
        def __init__(self, name, version):
            self.name, self.version = name, version

    class Result:
        modules = [ModuleResult(module="ocr_injection", status="completed", version="0.2.0", score=0.0, findings={}, warnings=[], duration_ms=1)]

    assert _cache_is_current(Result, [Det("ocr_injection", "0.2.0")])
    assert not _cache_is_current(Result, [Det("ocr_injection", "0.3.0")])


def test_what_if_returns_every_sensitivity_mode(tmp_path: Path, clean_image: Path):
    client = _client(tmp_path)
    with clean_image.open("rb") as f:
        job_id = client.post("/api/v1/analyses", files={"file": ("clean.png", f, "image/png")}).json()["id"]
    for _ in range(50):
        if client.get(f"/api/v1/analyses/{job_id}").json()["status"] in {"completed", "partially_completed"}:
            break
        time.sleep(0.1)
    response = client.get(f"/api/v1/analyses/{job_id}/what-if")
    assert response.status_code == 200
    assert set(response.json()) == {"strict", "balanced", "lenient"}
    balanced = client.get(f"/api/v1/analyses/{job_id}").json()["result"]["risk"]
    assert response.json()["balanced"]["decision"] == balanced["decision"]


def test_what_if_unknown_job_is_404(tmp_path: Path):
    assert _client(tmp_path).get("/api/v1/analyses/nope/what-if").status_code == 404
