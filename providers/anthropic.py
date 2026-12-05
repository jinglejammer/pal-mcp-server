"""Anthropic Claude model provider implementation."""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING, Any, ClassVar, Optional

import httpx

from utils.env import get_env
from utils.image_utils import validate_image

from .base import ModelProvider
from .registries.anthropic import AnthropicModelRegistry
from .registry_provider_mixin import RegistryBackedProviderMixin
from .shared import ModelCapabilities, ModelResponse, ProviderType

if TYPE_CHECKING:
    from tools.models import ToolModelCategory

logger = logging.getLogger(__name__)

# Non-streaming cap: Anthropic requires SSE streaming when max_tokens exceeds ~21K.
# Capping default synchronous calls at 16,384 keeps MCP responses reliable without SSE.
DEFAULT_SYNC_MAX_TOKENS = 16384
ANTHROPIC_API_VERSION = "2023-06-01"


class AnthropicModelProvider(RegistryBackedProviderMixin, ModelProvider):
    """First-party Anthropic Messages API integration over httpx.

    Supports Claude 5.5 / 5.2 adaptive thinking via ``output_config.effort`` and
    respects ``ANTHROPIC_ALLOWED_MODELS`` restrictions.
    """

    FRIENDLY_NAME = "Anthropic"
    REGISTRY_CLASS = AnthropicModelRegistry
    MODEL_CAPABILITIES: ClassVar[dict[str, ModelCapabilities]] = {}

    EFFORT_MAP = {
        "minimal": "low",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "max": "high",
    }

    def __init__(self, api_key: str, **kwargs):
        self._ensure_registry()
        super().__init__(api_key, **kwargs)
        base_url = kwargs.get("base_url") or get_env("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        self.base_url = str(base_url).rstrip("/")
        self._client: Optional[httpx.Client] = None
        self._invalidate_capability_cache()

    @property
    def client(self) -> httpx.Client:
        """Lazy httpx client with generous read timeout for reasoning turns."""
        if self._client is None:
            read_raw = get_env("CUSTOM_READ_TIMEOUT")
            read_timeout = float(read_raw) if read_raw else 300.0
            timeout = httpx.Timeout(connect=15.0, read=read_timeout, write=30.0, pool=15.0)
            if hasattr(self, "_test_transport"):
                self._client = httpx.Client(transport=self._test_transport, timeout=timeout)
            else:
                self._client = httpx.Client(timeout=timeout)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def get_provider_type(self) -> ProviderType:
        return ProviderType.ANTHROPIC

    def _process_image(self, image_path: str) -> Optional[dict[str, Any]]:
        """Convert an image path or data URL into an Anthropic image block."""
        try:
            image_bytes, mime_type = validate_image(image_path)
            if image_path.startswith("data:"):
                _, data = image_path.split(",", 1)
            else:
                data = base64.b64encode(image_bytes).decode("ascii")
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime_type,
                    "data": data,
                },
            }
        except Exception as exc:
            logger.warning("Failed to process image %s for Anthropic: %s", image_path, exc)
            return None

    def _is_error_retryable(self, error: Exception) -> bool:
        if isinstance(error, (httpx.TimeoutException, httpx.TransportError)):
            return True
        if isinstance(error, httpx.HTTPStatusError):
            return error.response.status_code in {500, 502, 503, 504, 529}
        return super()._is_error_retryable(error)

    def generate_content(
        self,
        prompt: str,
        model_name: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_output_tokens: Optional[int] = None,
        thinking_mode: Optional[str] = None,
        images: Optional[list[str]] = None,
        **kwargs,
    ) -> ModelResponse:
        capabilities = self.get_capabilities(model_name)
        resolved_model = self._resolve_model_name(model_name)

        effective_temperature = capabilities.get_effective_temperature(temperature)
        if effective_temperature is not None:
            self.validate_parameters(model_name, effective_temperature)

        content_blocks: list[dict[str, Any]] = []
        if images and capabilities.supports_images:
            for image_path in images:
                block = self._process_image(image_path)
                if block:
                    content_blocks.append(block)
        elif images and not capabilities.supports_images:
            logger.warning("Model %s does not support images; ignoring %d image(s)", resolved_model, len(images))

        content_blocks.append({"type": "text", "text": prompt})

        cap_limit = capabilities.max_output_tokens or DEFAULT_SYNC_MAX_TOKENS
        effective_max_tokens = (
            min(max_output_tokens, cap_limit)
            if max_output_tokens
            else min(DEFAULT_SYNC_MAX_TOKENS, cap_limit)
        )

        payload: dict[str, Any] = {
            "model": resolved_model,
            "max_tokens": effective_max_tokens,
            "messages": [{"role": "user", "content": content_blocks}],
        }
        if system_prompt:
            payload["system"] = system_prompt
        if effective_temperature is not None:
            payload["temperature"] = effective_temperature

        effective_effort: Optional[str] = None
        if capabilities.supports_extended_thinking:
            requested_mode = (thinking_mode or "").strip().lower()
            default_effort = capabilities.default_reasoning_effort or "medium"
            effective_effort = self.EFFORT_MAP.get(requested_mode, default_effort)
            payload["output_config"] = {"effort": effective_effort}

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
            "content-type": "application/json",
        }
        url = f"{self.base_url}/v1/messages"
        attempt_counter = {"value": 0}

        def _attempt() -> ModelResponse:
            attempt_counter["value"] += 1
            resp = self.client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                if resp.status_code in {500, 502, 503, 504, 529}:
                    resp.raise_for_status()
                raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {resp.text[:500]}")

            data = resp.json()
            text_parts = [
                block.get("text", "")
                for block in (data.get("content") or [])
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            content_text = "".join(text_parts).strip()

            raw_usage = data.get("usage") or {}
            in_tok = int(raw_usage.get("input_tokens") or 0)
            out_tok = int(raw_usage.get("output_tokens") or 0)
            usage = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            }

            return ModelResponse(
                content=content_text,
                usage=usage,
                model_name=resolved_model,
                friendly_name=self.FRIENDLY_NAME,
                provider=ProviderType.ANTHROPIC,
                metadata={
                    "model": data.get("model", resolved_model),
                    "id": data.get("id", ""),
                    "stop_reason": data.get("stop_reason", ""),
                    "effort": effective_effort,
                },
            )

        try:
            return self._run_with_retries(
                operation=_attempt,
                max_attempts=4,
                delays=[1.0, 3.0, 5.0, 8.0],
                log_prefix=f"Anthropic API ({resolved_model})",
            )
        except Exception as exc:
            attempts = max(attempt_counter["value"], 1)
            raise RuntimeError(
                f"Anthropic API error for model {resolved_model} after {attempts} attempt"
                f"{'s' if attempts > 1 else ''}: {exc}"
            ) from exc

    def get_preferred_model(self, category: "ToolModelCategory", allowed_models: list[str]) -> Optional[str]:
        from tools.models import ToolModelCategory

        if not allowed_models:
            return None

        def find_first(preferences: list[str]) -> Optional[str]:
            for model in preferences:
                if model in allowed_models:
                    return model
            return None

        if category == ToolModelCategory.EXTENDED_REASONING:
            return find_first(["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]) or allowed_models[0]
        if category == ToolModelCategory.FAST_RESPONSE:
            return find_first(["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]) or allowed_models[0]
        return find_first(["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]) or allowed_models[0]


AnthropicModelProvider._ensure_registry()
