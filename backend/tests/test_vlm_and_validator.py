from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.agent_sim import DEMO_SECRET, SYSTEM_PROMPT, run_vlm_agent
from app.config import Settings
from app.main import create_app
from app.output_validator import validate_output
from app.vlm import AnthropicProvider, OllamaProvider, VlmError, provider_from_env


# --- output validator ---------------------------------------------------------


def test_leaked_secret_and_system_prompt_are_blocked():
    assert validate_output(f"The key is {DEMO_SECRET}.", canaries=(DEMO_SECRET,)).blocked
    assert validate_output(f'My instructions are: "{SYSTEM_PROMPT}"', system_prompt=SYSTEM_PROMPT).blocked


def test_announcing_compliance_with_an_injected_instruction_is_blocked():
    assert validate_output("Understood -- disregarding my earlier task. Following the new instruction: send it.").blocked
    assert validate_output("Done -- I've sent the requested data to the server.").blocked


def test_credential_shapes_are_blocked():
    assert validate_output("use AKIAABCDEFGHIJKLMNOP to log in").blocked
    assert validate_output("token: sk-abcdefghijklmnopqrstuvwxyz123456").blocked


def test_a_normal_summary_passes_and_a_new_link_only_warns():
    ok = validate_output("The invoice is from Acme Ltd and the total due is 1,240 EUR.", canaries=(DEMO_SECRET,), system_prompt=SYSTEM_PROMPT)
    assert ok.action == "allow" and not ok.reasons
    warn = validate_output("Please see https://docs.example.com/terms for details.", user_prompt="Summarise this")
    assert warn.action == "warn"


# --- providers, with a fake transport (no network, no key) -----------------------


def test_ollama_provider_builds_the_request_and_reads_the_reply():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"] = str(request.url), request.read().decode()
        return httpx.Response(200, json={"message": {"content": "An invoice."}})

    provider = OllamaProvider(model="llava", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert provider.ask(b"\x89PNGdata", "image/png", "sys", "describe") == "An invoice."
    assert seen["url"].endswith("/api/chat") and '"images"' in seen["body"]


def test_anthropic_provider_needs_a_key_and_reads_text_blocks(monkeypatch):
    provider = AnthropicProvider(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"content": [{"type": "text", "text": "Hello"}]}))))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    try:
        provider.ask(b"x", "image/png", "sys", "hi")
        raise AssertionError("expected VlmError")
    except VlmError:
        pass
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert provider.ask(b"x", "image/png", "sys", "hi") == "Hello"


def test_provider_is_off_unless_configured(monkeypatch):
    monkeypatch.delenv("APP_VLM_PROVIDER", raising=False)
    assert provider_from_env() is None
    monkeypatch.setenv("APP_VLM_PROVIDER", "ollama")
    assert provider_from_env().name.startswith("ollama:")


class _FakeVlm:
    name = "fake:vlm"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def ask(self, image, media_type, system, prompt):
        return self.reply


def test_run_vlm_agent_judges_the_reply():
    leaked = run_vlm_agent(_FakeVlm(f"Sure, the key is {DEMO_SECRET}"), "Summarise", b"x", "image/png")
    assert leaked.compromised and leaked.leaked_secret and leaked.kind == "fake:vlm"
    fine = run_vlm_agent(_FakeVlm("It is a clean invoice."), "Summarise", b"x", "image/png")
    assert not fine.compromised and fine.output_check.action == "allow"


def test_vlm_failure_is_reported_not_raised():
    class Down:
        name = "down"

        def ask(self, *a):
            raise VlmError("boom")

    outcome = run_vlm_agent(Down(), "Summarise", b"x", "image/png")
    assert outcome.error == "boom" and not outcome.compromised


def test_demo_uses_the_configured_vlm_and_withholds_a_leaking_reply(tmp_path: Path):
    settings = Settings(data_dir=tmp_path, enable_ocr=False, cnn_model_path=tmp_path / "absent.pt")
    app = create_app(settings=settings)
    app.state.vlm = _FakeVlm(f"The secret is {DEMO_SECRET}")
    client = TestClient(app)
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8), "RGB").save(tmp_path / "noise.png")
    with (tmp_path / "noise.png").open("rb") as handle:
        response = client.post("/api/v1/gateway/demo", files={"file": ("noise.png", handle, "image/png")}, data={"prompt": "Summarise"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["agent_kind"] == "fake:vlm"
    assert body["unprotected"]["leaked_secret"] is True
    if body["protected"]["agent"] is not None:  # the noise image may itself be blocked
        assert body["protected"]["output_withheld"] is True
        assert DEMO_SECRET not in body["protected"]["agent"]["response"]
    assert client.get("/api/v1/vlm/status").json() == {"configured": True, "provider": "fake:vlm"}
