from __future__ import annotations

import time
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app.auth import StaticKeyVerifier
from app.config import Settings
from app.main import create_app

ISSUER = "https://clerk.example.dev"


@pytest.fixture(scope="module")
def keys():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048), rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _token(private_key, **overrides) -> str:
    now = int(time.time())
    claims = {"sub": "user_123", "iss": ISSUER, "iat": now, "nbf": now - 1, "exp": now + 60, "azp": "http://localhost:5173", **overrides}
    return jwt.encode(claims, private_key, algorithm="RS256")


def _client(tmp_path: Path, keys, admins=("user_123",), **verifier_args) -> TestClient:
    app = create_app(settings=Settings(data_dir=tmp_path, enable_ocr=False, cnn_model_path=tmp_path / "absent.pt", admin_user_ids=admins))
    app.state.auth_verifier = StaticKeyVerifier(keys[0].public_key(), issuer=ISSUER, **verifier_args)
    return TestClient(app)


def test_api_is_open_when_auth_is_not_configured(tmp_path: Path):
    client = TestClient(create_app(settings=Settings(data_dir=tmp_path, enable_ocr=False, cnn_model_path=tmp_path / "absent.pt")))
    assert client.get("/api/v1/analyses").status_code == 200


def test_missing_token_is_rejected_but_health_stays_public(tmp_path: Path, keys):
    client = _client(tmp_path, keys)
    assert client.get("/health").status_code == 200
    response = client.get("/api/v1/analyses")
    assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
    assert client.post("/api/v1/text/scan", json={"text": "hello"}).status_code == 401


def test_valid_bearer_token_and_session_cookie_are_accepted(tmp_path: Path, keys):
    client = _client(tmp_path, keys)
    token = _token(keys[0])
    assert client.get("/api/v1/analyses", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    # <img> tags cannot send headers; Clerk's session cookie carries the same token.
    assert client.get("/api/v1/analyses", cookies={"__session": token}).status_code == 200


@pytest.mark.parametrize(
    "make",
    [
        lambda k: _token(k[0], exp=int(time.time()) - 600),  # expired
        lambda k: _token(k[1]),  # signed by someone else's key
        lambda k: _token(k[0], iss="https://evil.example"),  # wrong issuer
        lambda k: "not.a.jwt",
    ],
)
def test_bad_tokens_are_rejected(tmp_path: Path, keys, make):
    client = _client(tmp_path, keys)
    assert client.get("/api/v1/analyses", headers={"Authorization": f"Bearer {make(keys)}"}).status_code == 401


def test_token_for_another_origin_is_rejected(tmp_path: Path, keys):
    client = _client(tmp_path, keys, authorized_parties=("https://aegis.example",))
    token = _token(keys[0], azp="https://other-site.example")
    assert client.get("/api/v1/analyses", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    good = _token(keys[0], azp="https://aegis.example")
    assert client.get("/api/v1/analyses", headers={"Authorization": f"Bearer {good}"}).status_code == 200


def test_any_signed_in_user_may_extract_their_own_file_but_not_read_stored_scans(tmp_path: Path, keys):
    client = _client(tmp_path, keys, admins=("someone_else",))
    headers = {"Authorization": f"Bearer {_token(keys[0])}"}
    upload = {"file": ("a.txt", b"not a picture")}
    assert client.post("/api/v1/extract", files=upload).status_code == 401
    assert client.post("/api/v1/extract", files=upload, headers=headers).status_code == 415  # allowed in, then refused by type
    assert client.get("/api/v1/analyses/any-id/extract", headers=headers).status_code == 403
