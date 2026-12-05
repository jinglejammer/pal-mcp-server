#!/usr/bin/env python3
"""Antigravity stdio launcher for PAL MCP Server.

Loads provider API keys at runtime from jonmick.ai/.env.local (generated from Doppler)
so no secrets are hardcoded into Antigravity's mcp_config.json, applies cost-safe
allowlists across OpenAI, Google Gemini, and Anthropic Claude, and starts the server.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ENV_LOCAL = Path("/mnt/c/Users/jonmi/Projects/jonmick.ai/.env.local")


def _load_keys_from_env_local(env_path: Path) -> None:
    if not env_path.exists():
        return
    from dotenv import dotenv_values

    values = dotenv_values(env_path)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = values.get(key)
        if val and not os.environ.get(key):
            os.environ[key] = val
    if not os.environ.get("GEMINI_API_KEY") and os.environ.get("GOOGLE_API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]


def main() -> None:
    env_file = Path(os.environ.get("JONMICK_ENV_LOCAL", str(DEFAULT_ENV_LOCAL)))
    _load_keys_from_env_local(env_file)

    os.environ.setdefault("DEFAULT_MODEL", "gpt-6-luna")
    os.environ.setdefault("DISABLED_TOOLS", "codereview")
    os.environ.setdefault(
        "OPENAI_ALLOWED_MODELS",
        "gpt-6-luna,gpt-6.1-terra,gpt-6.2-sol,gpt-6.1-sol,gpt-6.2-astra,gpt-6-astra,gpt-5.3-codex",
    )
    os.environ.setdefault(
        "GOOGLE_ALLOWED_MODELS",
        "gemini-3.8-flash,gemini-4-hydrogen,gemini-4-neon,gemini-4-carbon,gemini-3.7-flash,gemini-3.1-pro-preview",
    )
    os.environ.setdefault(
        "ANTHROPIC_ALLOWED_MODELS",
        "claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5",
    )
    os.environ.setdefault("LOG_LEVEL", "WARNING")

    import server

    server.run()


if __name__ == "__main__":
    main()
