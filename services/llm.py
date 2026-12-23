"""Optional LLM access via LangChain. API keys come from environment variables only.

Supported (set in ``.env`` or the shell):
    LLM_PROVIDER = openai | anthropic     (auto-detected from whichever key is set)
    OPENAI_API_KEY / ANTHROPIC_API_KEY
    LLM_MODEL    = optional model override

Keys are never logged, never returned to the UI and are scrubbed from error text.
"""
from __future__ import annotations

import os
import re

try:  # .env is a convenience, not a requirement
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-sonnet-5-5"}
_SECRET_PATTERN = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|sk-ant-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._\-]+)")


class LLMUnavailableError(RuntimeError):
    """No usable LLM (no key, missing package, or the API call failed)."""


def redact(text: str) -> str:
    """Remove anything that looks like an API key/token, and any configured key verbatim."""
    out = _SECRET_PATTERN.sub("[REDACTED]", str(text))
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        key = os.getenv(var)
        if key:
            out = out.replace(key, "[REDACTED]")
    return out


def get_provider() -> str | None:
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider in DEFAULT_MODELS:
        return provider if os.getenv(f"{provider.upper()}_API_KEY") else None
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def llm_available() -> bool:
    return get_provider() is not None


def _build_model(provider: str):
    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=0, timeout=30, max_retries=1)
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, temperature=0, timeout=30, max_retries=1)


def ask_llm(system: str, prompt: str) -> str:
    """Single LLM call. Raises :class:`LLMUnavailableError` with a redacted message on any failure."""
    provider = get_provider()
    if provider is None:
        raise LLMUnavailableError("No LLM API key configured (set OPENAI_API_KEY or ANTHROPIC_API_KEY).")
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        reply = _build_model(provider).invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        content = reply.content
        if isinstance(content, list):  # some providers return content blocks
            content = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return str(content).strip()
    except ImportError as exc:
        raise LLMUnavailableError(f"LangChain provider package missing: {redact(exc)}") from None
    except Exception as exc:  # network, auth, rate limit, ...
        raise LLMUnavailableError(f"{type(exc).__name__}: {redact(str(exc))[:200]}") from None
