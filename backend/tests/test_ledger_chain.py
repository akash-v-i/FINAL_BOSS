from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(settings=Settings(data_dir=tmp_path, enable_ocr=False, cnn_model_path=tmp_path / "absent.pt")))


def _scan(client: TestClient, image: Path) -> str:
    with image.open("rb") as handle:
        job_id = client.post("/api/v1/analyses", files={"file": (image.name, handle, "image/png")}).json()["id"]
    for _ in range(100):
        if client.get(f"/api/v1/analyses/{job_id}").json()["status"] in {"completed", "partially_completed", "failed"}:
            break
        time.sleep(0.1)
    return job_id


def test_every_scan_and_deletion_is_chained_and_verifies(tmp_path: Path, clean_image: Path, lsb_stego_image: Path):
    client = _client(tmp_path)
    first = _scan(client, clean_image)
    _scan(client, lsb_stego_image)
    client.delete(f"/api/v1/analyses/{first}")

    chain = client.get("/api/v1/ledger/chain").json()
    assert [e["event"] for e in reversed(chain)] == ["scanned", "scanned", "deleted"]
    assert chain[0]["prev_hash"] == chain[1]["entry_hash"]  # each entry covers the one before
    verdict = client.get("/api/v1/ledger/verify").json()
    assert verdict["valid"] and verdict["entries"] == 3 and verdict["head_hash"] == chain[0]["entry_hash"]


def test_editing_or_removing_an_entry_is_detected(tmp_path: Path, clean_image: Path, lsb_stego_image: Path):
    client = _client(tmp_path)
    _scan(client, clean_image)
    _scan(client, lsb_stego_image)
    database = tmp_path / "gateway.sqlite3"

    with sqlite3.connect(database) as connection:  # an insider rewrites the first verdict
        connection.execute("UPDATE ledger_events SET payload = REPLACE(payload, 'allow', 'block') WHERE seq = 1")
    broken = client.get("/api/v1/ledger/verify").json()
    assert not broken["valid"] and broken["broken_at_seq"] == 1

    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE ledger_events SET payload = REPLACE(payload, 'block', 'allow') WHERE seq = 1")
        connection.execute("DELETE FROM ledger_events WHERE seq = 1")  # or deletes the record entirely
    removed = client.get("/api/v1/ledger/verify").json()
    assert not removed["valid"] and removed["broken_at_seq"] == 2


def test_ledger_csv_carries_the_hashes(tmp_path: Path, clean_image: Path):
    client = _client(tmp_path)
    _scan(client, clean_image)
    csv_text = client.get("/api/v1/ledger.csv").text
    assert "entry_hash" in csv_text.splitlines()[0]
    assert len(csv_text.splitlines()[1].split(",")[-1]) == 64
