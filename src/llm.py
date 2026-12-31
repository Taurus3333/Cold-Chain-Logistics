"""Minimal LLM client: Groq primary, OpenAI fallback (both expose an OpenAI-compatible API).

Per provider: timeout + bounded retries. Transient errors (timeouts, 5xx, rate limits) are retried,
waiting as long as the provider's retry-after header asks (capped). Permanent errors (bad request,
auth, unknown model, billing/quota exhausted) skip straight to the next provider. If every provider
fails, raises LLMUnavailable and the agent degrades to deterministic behaviour.
"""
import time

import openai
from openai import OpenAI

from src.config import LLM_MAX_WAIT_S, LLM_RETRIES, LLM_TIMEOUT_S, PROVIDERS, get_logger

log = get_logger("llm")

PERMANENT_429_CODES = ("insufficient_quota", "billing_not_active")


class LLMUnavailable(Exception):
    pass


def configured_providers() -> list[str]:
    return [p["name"] for p in PROVIDERS if p["api_key"]]


def _classify(e: Exception) -> tuple[bool, float]:
    """Return (retryable, wait_seconds)."""
    if isinstance(e, openai.RateLimitError):
        body = str(getattr(e, "body", "") or e)
        if any(code in body for code in PERMANENT_429_CODES):
            return False, 0.0
        resp = getattr(e, "response", None)
        try:
            wait = float(resp.headers.get("retry-after")) if resp is not None else 2.0
        except (TypeError, ValueError):
            wait = 2.0
        return True, min(max(wait, 1.0), LLM_MAX_WAIT_S)
    if isinstance(e, (openai.BadRequestError, openai.AuthenticationError, openai.PermissionDeniedError,
                      openai.NotFoundError, openai.UnprocessableEntityError)):
        return False, 0.0
    return True, 0.0  # timeouts, connection errors, 5xx, unknown


def chat(messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> tuple[object, dict]:
    """Returns (assistant_message, meta{provider, model, latency_s, tokens, fallback_used})."""
    errors = []
    first_provider = None
    for p in PROVIDERS:
        if not p["api_key"]:
            continue
        first_provider = first_provider or p["name"]
        client = OpenAI(api_key=p["api_key"], base_url=p["base_url"], timeout=LLM_TIMEOUT_S, max_retries=0)
        for attempt in range(1, LLM_RETRIES + 1):
            t0 = time.time()
            try:
                kw = {"model": p["model"], "messages": messages, "temperature": 0}
                if tools:
                    kw["tools"] = tools
                if json_mode:
                    kw["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**kw)
                meta = {"provider": p["name"], "model": p["model"], "latency_s": round(time.time() - t0, 2),
                        "tokens": getattr(resp.usage, "total_tokens", None),
                        "fallback_used": p["name"] != first_provider, "retries": len(errors)}
                log.info("llm call ok", extra={"ctx": meta})
                return resp.choices[0].message, meta
            except Exception as e:
                retryable, wait = _classify(e)
                msg = f"{p['name']} attempt {attempt}: {type(e).__name__}: {str(e)[:300]}"
                errors.append(msg)
                log.warning("llm call failed", extra={"ctx": {"error": msg, "retryable": retryable, "wait_s": wait}})
                if not retryable or attempt == LLM_RETRIES:
                    break
                time.sleep(wait or 0.5 * 2 ** (attempt - 1))
    raise LLMUnavailable("; ".join(errors) or "no LLM provider configured (set GROQ_API_KEY / OPENAI_API_KEY)")
