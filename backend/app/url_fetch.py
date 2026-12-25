"""Fetching an image or PDF from a URL, safely.

A gateway that fetches URLs on a user's behalf is a server-side request
forgery risk: the attacker supplies a URL, the server's network position does
the rest (cloud metadata endpoints, internal admin panels, localhost
services). So every hop is checked before it is requested:

* only http and https;
* the host is resolved and every address it resolves to must be public;
* redirects are followed by hand, up to a small limit, and each target is
  checked the same way;
* the body is streamed and cut off at the upload size limit.

Known limit: the address is checked and then the hostname is connected to, so a
hostile DNS server that answers differently the second time (DNS rebinding) is
not covered. Closing that needs the connection itself pinned to the checked
address; run the gateway without access to internal networks as well.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import unquote, urljoin, urlparse

import httpx

MAX_REDIRECTS = 3
TIMEOUT_SECONDS = 10.0


class UnsafeUrlError(ValueError):
    pass


class FetchError(RuntimeError):
    pass


def _default_resolver(host: str, port: int) -> list[str]:
    return sorted({info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)})


def check_url(url: str, resolver: Callable[[str, int], list[str]] = _default_resolver) -> str:
    """Raise UnsafeUrlError unless `url` is an http(s) URL to a public address."""
    try:
        parsed = urlparse(url)
        parsed.port  # raises on "http://host:99999" and the like
    except ValueError as exc:
        raise UnsafeUrlError("That is not a valid URL") from exc
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeUrlError("Only http and https URLs can be fetched")
    if not parsed.hostname:
        raise UnsafeUrlError("The URL has no host")
    if parsed.username or parsed.password:
        raise UnsafeUrlError("URLs with embedded credentials are not allowed")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addresses = resolver(parsed.hostname, port)
    except OSError as exc:
        raise UnsafeUrlError("The host could not be resolved") from exc
    if not addresses:
        raise UnsafeUrlError("The host could not be resolved")
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        if not ip.is_global or ip.is_multicast:
            raise UnsafeUrlError("That address is not on the public internet, so it will not be fetched")
    return url


def fetch(
    url: str,
    *,
    max_bytes: int,
    resolver: Callable[[str, int], list[str]] = _default_resolver,
    transport: httpx.BaseTransport | None = None,
) -> tuple[bytes, str]:
    """Download `url` and return (body, suggested filename)."""
    current = url
    with httpx.Client(follow_redirects=False, timeout=TIMEOUT_SECONDS, transport=transport) as client:
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current, resolver)
            try:
                with client.stream("GET", current, headers={"User-Agent": "aegis-gateway/1.0"}) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise FetchError("Redirect without a location")
                        current = urljoin(current, location)
                        continue
                    if response.status_code != 200:
                        raise FetchError(f"The server answered {response.status_code}")
                    declared = response.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > max_bytes:
                        raise FetchError(f"The file is larger than {max_bytes} bytes")
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > max_bytes:
                            raise FetchError(f"The file is larger than {max_bytes} bytes")
                    name = unquote(urlparse(current).path.rsplit("/", 1)[-1]) or "download"
                    return bytes(body), name[:120]
            except httpx.HTTPError as exc:
                raise FetchError(f"The download failed: {type(exc).__name__}") from exc
    raise FetchError("Too many redirects")
