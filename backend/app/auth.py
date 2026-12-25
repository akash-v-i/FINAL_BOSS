"""Session verification for Clerk-issued tokens.

The frontend signs users in with Clerk, which gives the browser a short-lived
signed session token (a JWT). The browser sends it with every API call, either
as `Authorization: Bearer <token>` or in the `__session` cookie Clerk sets,
which is what lets plain <img> tags load scan images without custom headers.

This module checks the token the way Clerk documents for a custom backend:

* the signature, against the instance's public keys (JWKS);
* expiry and not-before;
* the issuer, when one is configured;
* the authorised party (`azp`), when origins are configured, so a token minted
  for another site is not accepted here.

Authentication is off until CLERK_JWKS_URL is set. That keeps local runs and
the test suite simple; set it before the gateway is exposed to anyone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jwt
from fastapi import HTTPException, Request
from jwt import PyJWKClient

# The evaluation summary is aggregate accuracy figures, shown on the public home page.
PUBLIC_PATHS = ("/health", "/docs", "/redoc", "/openapi.json", "/api/v1/evaluation")
# What any signed-in user may call. Everything else under the API is for
# administrators, so a new endpoint is private to them unless listed here.
USER_PATHS = ("/api/v1/chat", "/api/v1/me", "/api/v1/extract")
SESSION_COOKIE = "__session"


class AuthError(Exception):
    pass


class Verifier(Protocol):
    def verify(self, token: str) -> dict: ...


@dataclass
class ClerkVerifier:
    jwks_url: str
    issuer: str | None = None
    authorized_parties: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # PyJWKClient caches keys, so the network is touched only on a key change.
        self._client = PyJWKClient(self.jwks_url, cache_keys=True, lifespan=3600)

    def verify(self, token: str) -> dict:
        try:
            key = self._client.get_signing_key_from_jwt(token).key
            return _decode(token, key, self.issuer, self.authorized_parties)
        except jwt.PyJWTError as exc:
            raise AuthError(str(exc)) from exc


@dataclass
class StaticKeyVerifier:
    """Verifier for a known public key. Used by tests; also handy for a
    single-key deployment."""

    public_key: object
    issuer: str | None = None
    authorized_parties: tuple[str, ...] = ()

    def verify(self, token: str) -> dict:
        try:
            return _decode(token, self.public_key, self.issuer, self.authorized_parties)
        except jwt.PyJWTError as exc:
            raise AuthError(str(exc)) from exc


def _decode(token: str, key: object, issuer: str | None, parties: tuple[str, ...]) -> dict:
    claims = jwt.decode(
        token,
        key,
        algorithms=["RS256"],
        issuer=issuer,
        options={"require": ["exp", "sub"], "verify_aud": False, "verify_iss": issuer is not None},
        leeway=5,
    )
    if parties and claims.get("azp") not in parties:
        raise jwt.InvalidTokenError("Token was issued for a different origin")
    return claims


def _token_from(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return request.cookies.get(SESSION_COOKIE) or None


async def require_user(request: Request) -> None:
    """Router-level dependency: reject unauthenticated calls to the API."""
    verifier: Verifier | None = request.app.state.auth_verifier
    if verifier is None or request.method == "OPTIONS" or request.url.path in PUBLIC_PATHS:
        return
    token = _token_from(request)
    if token is None:
        raise HTTPException(status_code=401, detail="Sign in to use the gateway", headers={"WWW-Authenticate": "Bearer"})
    try:
        claims = verifier.verify(token)
    except AuthError as exc:
        raise HTTPException(status_code=401, detail="Your session is not valid. Sign in again.", headers={"WWW-Authenticate": "Bearer"}) from exc
    request.state.user_id = claims["sub"]
    request.state.is_admin = claims["sub"] in request.app.state.settings.admin_user_ids
    if not request.state.is_admin and request.url.path not in USER_PATHS:
        raise HTTPException(status_code=403, detail="This area is for administrators")
