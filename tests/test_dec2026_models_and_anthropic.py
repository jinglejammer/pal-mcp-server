"""Tests for Dec 2026 OpenAI/Gemini model refresh and native Anthropic provider."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest

import utils.model_restrictions as restrictions_mod
from providers.anthropic import AnthropicModelProvider
from providers.gemini import GeminiModelProvider
from providers.openai import OpenAIModelProvider
from providers.registries.anthropic import AnthropicModelRegistry
from providers.registries.gemini import GeminiModelRegistry
from providers.registries.openai import OpenAIModelRegistry
from providers.registry import ModelProviderRegistry
from providers.shared import ProviderType


def test_dec2026_openai_models_registered():
    registry = OpenAIModelRegistry()
    for name in ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-luna"):
        cap = registry.resolve(name)
        assert cap is not None, f"missing OpenAI model {name}"
        assert cap.provider == ProviderType.OPENAI
        assert cap.use_openai_response_api is True

    assert registry.resolve("astra").model_name == "gpt-6.3-astra"
    assert registry.resolve("gpt-6.3").model_name == "gpt-6.3-astra"
    assert registry.resolve("6.3-astra").model_name == "gpt-6.3-astra"
    assert registry.resolve("gpt-6.2").model_name == "gpt-6.2-sol"
    assert registry.resolve("6.2-astra").model_name == "gpt-6.2-astra"
    assert registry.resolve("6.1-terra").model_name == "gpt-6.1-terra"

    provider = OpenAIModelProvider(api_key="test-key")
    from tools.models import ToolModelCategory

    allowed = ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"]
    assert provider.get_preferred_model(ToolModelCategory.BALANCED, allowed) == "gpt-6.2-sol"
    assert provider.get_preferred_model(ToolModelCategory.FAST_RESPONSE, allowed) == "gpt-6-luna"
    assert provider.get_preferred_model(ToolModelCategory.EXTENDED_REASONING, allowed) == "gpt-6.3-astra"

    # Responses API usage objects expose input_tokens / output_tokens rather than prompt_tokens / completion_tokens
    class _ResponsesUsage:
        input_tokens = 42
        output_tokens = 18
        total_tokens = 60

    class _ResponsesEnvelope:
        usage = _ResponsesUsage()

    assert provider._extract_usage(_ResponsesEnvelope()) == {
        "input_tokens": 42,
        "output_tokens": 18,
        "total_tokens": 60,
    }


def test_dec2026_gemini_4_models_and_thinking_level():
    registry = GeminiModelRegistry()
    for name, expected_out in (
        ("gemini-4-carbon", 32768),
        ("gemini-4-neon", 65536),
        ("gemini-4-hydrogen", 65536),
        ("gemini-3.8-flash", 65536),
    ):
        cap = registry.resolve(name)
        assert cap is not None, f"missing Gemini model {name}"
        assert cap.max_output_tokens == expected_out

    assert registry.resolve("carbon").model_name == "gemini-4-carbon"
    assert registry.resolve("neon").model_name == "gemini-4-neon"
    assert registry.resolve("hydrogen").model_name == "gemini-4-hydrogen"

    provider = GeminiModelProvider(api_key="test-key")
    captured = {}

    fake_client = MagicMock()
    fake_resp = MagicMock()
    fake_resp.text = "ok"
    fake_resp.candidates = []
    fake_resp.usage_metadata = None

    def _fake_generate(*, model, contents, config):
        captured["model"] = model
        captured["config"] = config
        return fake_resp

    fake_client.models.generate_content.side_effect = _fake_generate
    provider._client = fake_client

    # Gemini 4 must send discrete thinking_level (and map minimal -> LOW), never thinking_budget
    provider.generate_content(prompt="hi", model_name="carbon", thinking_mode="minimal")
    tc_v4 = captured["config"].thinking_config
    assert captured["model"] == "gemini-4-carbon"
    assert tc_v4 is not None
    assert getattr(tc_v4, "thinking_budget", None) is None
    level_val = getattr(tc_v4, "thinking_level", None)
    assert str(getattr(level_val, "value", level_val)).upper() == "LOW"

    # Gemini 3.8 Flash keeps integer thinking_budget
    provider.generate_content(prompt="hi", model_name="gemini-3.8-flash", thinking_mode="low")
    tc_v3 = captured["config"].thinking_config
    assert tc_v3 is not None
    assert tc_v3.thinking_budget == int(32768 * 0.08)


def test_anthropic_provider_messages_payload_and_restrictions(monkeypatch):
    registry = AnthropicModelRegistry()
    assert registry.resolve("sonnet-5.5").model_name == "claude-sonnet-5-5"
    assert registry.resolve("opus-5.5").model_name == "claude-opus-5-5"
    assert registry.resolve("haiku-5.5").model_name == "claude-haiku-5-5"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("ANTHROPIC_ALLOWED_MODELS", "claude-sonnet-5-5,claude-opus-5-5")
    restrictions_mod._restriction_service = None

    ModelProviderRegistry.register_provider(ProviderType.ANTHROPIC, AnthropicModelProvider)
    try:
        provider = AnthropicModelProvider(api_key="sk-ant-test")
        seen: dict = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["headers"] = dict(request.headers)
            seen["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": "msg_123",
                    "model": "claude-sonnet-5-5",
                    "stop_reason": "end_turn",
                    "content": [
                        {"type": "thinking", "thinking": "checking edge cases"},
                        {"type": "text", "text": "Confirmed safe."},
                    ],
                    "usage": {"input_tokens": 120, "output_tokens": 45},
                },
            )

        provider._test_transport = httpx.MockTransport(_handler)

        res = provider.generate_content(
            prompt="Review this diff",
            model_name="sonnet-5.5",
            system_prompt="Be skeptical.",
            temperature=0.3,
            thinking_mode="high",
        )
        assert res.content == "Confirmed safe."
        assert res.model_name == "claude-sonnet-5-5"
        assert res.provider == ProviderType.ANTHROPIC
        assert res.usage == {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}
        assert seen["url"] == "https://api.anthropic.com/v1/messages"
        assert seen["headers"]["anthropic-version"] == "2023-06-01"
        assert "temperature" not in seen["body"]  # Claude 5.5 rejects temperature
        assert seen["body"]["output_config"] == {"effort": "high"}
        assert seen["body"]["system"] == "Be skeptical."

        # Guard check: claude-fable-5-2 is excluded by ANTHROPIC_ALLOWED_MODELS and must fail closed
        with pytest.raises(ValueError, match="not allowed by restriction policy"):
            provider.generate_content(prompt="hi", model_name="claude-fable-5-2")
    finally:
        ModelProviderRegistry.unregister_provider(ProviderType.ANTHROPIC)
        restrictions_mod._restriction_service = None
