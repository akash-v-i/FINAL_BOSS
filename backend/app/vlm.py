"""Optional connection to a real vision-language model.

The demo ships with a deliberately naive *simulated* agent so the project runs
anywhere. If a real model is configured, the same gateway workflow is run in
front of it instead, which is the end-to-end test the project is about.

Two providers, both over plain HTTP (no extra dependency):

* Ollama, for a model on this machine. Set APP_VLM_PROVIDER=ollama and
  APP_VLM_MODEL (for example llava or qwen2.5vl). APP_OLLAMA_URL defaults to
  http://localhost:11434.
* Anthropic, for the hosted API. Set APP_VLM_PROVIDER=anthropic and
  ANTHROPIC_API_KEY. APP_VLM_MODEL defaults to claude-haiku-5-5.

Nothing is sent anywhere unless one of these is set. The API key is read from
the environment on use and is never stored or logged.
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import Protocol

import httpx

REQUEST_TIMEOUT = 120.0


class VlmError(RuntimeError):
    pass


class VlmProvider(Protocol):
    name: str

    def ask(self, image: bytes, media_type: str, system: str, prompt: str) -> str: ...


@dataclass
class OllamaProvider:
    model: str
    base_url: str = "http://localhost:11434"
    client: httpx.Client | None = None

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def ask(self, image: bytes, media_type: str, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt, "images": [base64.b64encode(image).decode()]},
            ],
        }
        client = self.client or httpx.Client(timeout=REQUEST_TIMEOUT)
        try:
            response = client.post(f"{self.base_url.rstrip('/')}/api/chat", json=payload)
            response.raise_for_status()
            return str(response.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise VlmError(f"Ollama request failed: {type(exc).__name__}") from exc


@dataclass
class AnthropicProvider:
    model: str = "claude-haiku-5-5"
    api_key_env: str = "ANTHROPIC_API_KEY"
    client: httpx.Client | None = None

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    def ask(self, image: bytes, media_type: str, system: str, prompt: str) -> str:
        key = os.getenv(self.api_key_env)
        if not key:
            raise VlmError(f"{self.api_key_env} is not set")
        payload = {
            "model": self.model,
            "max_tokens": 500,
            "system": system,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": base64.b64encode(image).decode()}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        client = self.client or httpx.Client(timeout=REQUEST_TIMEOUT)
        try:
            response = client.post("https://api.anthropic.com/v1/messages", json=payload, headers=headers)
            response.raise_for_status()
            blocks = response.json()["content"]
            return "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise VlmError(f"Anthropic request failed: {type(exc).__name__}") from exc


def provider_from_env() -> VlmProvider | None:
    kind = (os.getenv("APP_VLM_PROVIDER") or "").strip().lower()
    model = os.getenv("APP_VLM_MODEL")
    if kind == "ollama":
        return OllamaProvider(model=model or "llava", base_url=os.getenv("APP_OLLAMA_URL", "http://localhost:11434"))
    if kind == "anthropic":
        return AnthropicProvider(model=model or "claude-haiku-5-5")
    return None
