import re
from collections.abc import Mapping
from typing import Any, Callable, Iterator, List, Optional, Tuple

from retrieval import strip_think_tags, stream_without_think_tags

DEFAULT_MODEL = "openai/gpt-oss-20b"
MODEL_OPTIONS: List[str] = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]

# Explicit output caps prevent Groq OTPM 429 rejections (notably qwen3.8-27b's 1000 OTPM free-tier limit).
MODEL_MAX_TOKENS = {
    "openai/gpt-oss-20b": 1024,
    "openai/gpt-oss-120b": 1024,
    "qwen/qwen3.8-27b": 700,
}

RATE_LIMIT_SIGNALS = (
    "429",
    "rate_limit",
    "rate limit",
    "tokens per minute",
    "otpm",
    "tpm",
    "rpm",
    "too large for model",
    "503",
    "service unavailable",
    "overloaded",
    "capacity",
)


def resolve_secret_key(env_value: str, secrets_obj: Any, session_value: str, key_name: str = "GROQ_API_KEY") -> str:
    """Resolve API key from env, top-level or nested Streamlit secrets (Mapping/AttrDict), or session state."""
    if env_value and env_value.strip():
        return env_value.strip()
    if secrets_obj is not None:
        try:
            if key_name in secrets_obj:
                val = str(secrets_obj[key_name]).strip()
                if val:
                    return val
            for val in secrets_obj.values():
                if isinstance(val, Mapping) and key_name in val:
                    nested = str(val[key_name]).strip()
                    if nested:
                        return nested
        except Exception:
            pass
    return (session_value or "").strip()


def get_fallback_chain(preferred_model: str) -> List[str]:
    """Return ordered list starting with preferred_model followed by remaining configured models."""
    chain = [preferred_model] if preferred_model else []
    for m in MODEL_OPTIONS:
        if m not in chain:
            chain.append(m)
    return chain


def is_rate_limit_error(exc: Exception) -> bool:
    """Detect Groq 429 rate-limit / token-cap / temporary capacity errors."""
    status = getattr(exc, "status_code", None)
    if status in (429, 503):
        return True
    msg = str(exc).lower()
    return any(sig in msg for sig in RATE_LIMIT_SIGNALS)


def sanitize_error_message(exc: Exception) -> str:
    """Convert raw SDK exceptions into clean user-facing errors without leaking org IDs or raw JSON."""
    raw = str(exc)
    lower = raw.lower()
    if is_rate_limit_error(exc):
        return (
            "All configured Groq models temporarily hit rate or token limits. "
            "Please wait a few seconds and try your question again."
        )
    if "401" in lower or "invalid api key" in lower or "authentication" in lower:
        return "Groq authentication failed. Verify that your GROQ_API_KEY is valid."
    if "404" in lower and "model" in lower:
        return "The selected Groq model is currently unavailable. Please choose another model."
    # Strip any internal org IDs (e.g., org_01kv...) before surfacing unexpected errors
    cleaned = re.sub(r"\borg_[a-zA-Z0-9]+\b", "[redacted-org]", raw)
    return cleaned[:240] + ("..." if len(cleaned) > 240 else "")


def _default_client_factory(model_name: str, temperature: float, max_tokens: int, api_key: str):
    from langchain_groq import ChatGroq

    return ChatGroq(
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
    )


def invoke_with_fallback(
    prompt_or_messages: Any,
    preferred_model: str,
    temperature: float,
    api_key: str,
    client_factory: Callable[..., Any] = _default_client_factory,
    strip_reasoning: bool = True,
) -> Tuple[str, str, Optional[str]]:
    """
    Invoke Groq with automatic model fallback on 429 / capacity errors.
    Returns: (response_text, used_model, fallback_notice_or_None)
    """
    chain = get_fallback_chain(preferred_model)
    last_exc: Optional[Exception] = None

    for idx, model_name in enumerate(chain):
        max_tokens = MODEL_MAX_TOKENS.get(model_name, 1024)
        client = client_factory(model_name, temperature, max_tokens, api_key)
        try:
            raw_content = client.invoke(prompt_or_messages).content
            text = strip_think_tags(str(raw_content)) if strip_reasoning else str(raw_content).strip()
            notice = (
                f"Auto-fallback: `{preferred_model}` → `{model_name}` (rate limit)"
                if idx > 0
                else None
            )
            return text, model_name, notice
        except Exception as exc:
            last_exc = exc
            if is_rate_limit_error(exc) and idx < len(chain) - 1:
                continue
            raise

    assert last_exc is not None
    raise last_exc


def start_stream_with_fallback(
    messages: Any,
    preferred_model: str,
    temperature: float,
    api_key: str,
    client_factory: Callable[..., Any] = _default_client_factory,
) -> Tuple[Iterator[str], str, Optional[str]]:
    """
    Open a streaming Groq response with automatic model fallback on 429 / capacity errors
    (primed on the first chunk before returning) and real-time <think> tag stripping.
    Returns: (filtered_chunk_iterator, used_model, fallback_notice_or_None)
    """
    chain = get_fallback_chain(preferred_model)
    last_exc: Optional[Exception] = None

    for idx, model_name in enumerate(chain):
        max_tokens = MODEL_MAX_TOKENS.get(model_name, 1024)
        client = client_factory(model_name, temperature, max_tokens, api_key)
        try:
            raw_stream = iter(client.stream(messages))
            first_chunks: List[str] = []
            # Prime stream so rate-limit exceptions surface before Streamlit starts rendering
            for chunk in raw_stream:
                content = getattr(chunk, "content", chunk)
                if content:
                    first_chunks.append(str(content))
                    break

            def _combined_raw(head=first_chunks, tail=raw_stream) -> Iterator[str]:
                for item in head:
                    yield item
                for chunk in tail:
                    content = getattr(chunk, "content", chunk)
                    if content:
                        yield str(content)

            notice = (
                f"Auto-fallback: `{preferred_model}` → `{model_name}` (rate limit)"
                if idx > 0
                else None
            )
            return stream_without_think_tags(_combined_raw()), model_name, notice
        except Exception as exc:
            last_exc = exc
            if is_rate_limit_error(exc) and idx < len(chain) - 1:
                continue
            raise

    assert last_exc is not None
    raise last_exc
