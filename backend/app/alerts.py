"""Alerting: tell someone when the gateway blocks a file.

Set APP_ALERT_WEBHOOK_URL to a Slack-style incoming webhook (any endpoint that
accepts a JSON POST). The message names the file and the reasons. It never
includes the file's contents or the extracted hidden text.

Delivery is best effort in a background thread with a short timeout: a slow or
broken webhook must never delay or fail a scan.
"""

from __future__ import annotations

import threading

import httpx

from app.logging_config import get_logger

logger = get_logger(__name__)

# Tests replace this with an httpx.MockTransport.
_transport: httpx.BaseTransport | None = None


def build_payload(job_id: str, source_name: str, risk_score: float, reasons: list[str]) -> dict:
    top = "; ".join(reasons[:3]) or "no reason recorded"
    return {
        "text": f"Aegis blocked {source_name} (risk {risk_score:.2f}): {top}",
        "job_id": job_id,
        "file": source_name,
        "risk_score": risk_score,
        "reasons": reasons[:5],
    }


def send(url: str, payload: dict, *, timeout: float = 5.0) -> bool:
    try:
        with httpx.Client(timeout=timeout, transport=_transport) as client:
            response = client.post(url, json=payload)
        ok = response.status_code < 300
        if not ok:
            logger.warning("alert webhook answered %s", response.status_code)
        return ok
    except httpx.HTTPError as exc:
        logger.warning("alert webhook failed: %s", type(exc).__name__)
        return False


def notify_if_blocked(webhook_url: str | None, job_id: str, source_name: str, decision: str, risk_score: float, reasons: list[str], *, wait: bool = False) -> None:
    if not webhook_url or decision != "block":
        return
    payload = build_payload(job_id, source_name, risk_score, reasons)
    thread = threading.Thread(target=send, args=(webhook_url, payload), daemon=True)
    thread.start()
    if wait:
        thread.join(timeout=10)
