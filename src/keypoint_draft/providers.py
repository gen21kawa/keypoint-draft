"""Direct, non-streaming vision requests using each provider's HTTPS API."""

import base64
import json
import os
import re
import ssl
from datetime import datetime, timezone
from decimal import Decimal
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

import certifi

from .billing import response_receipt
from .catalog_gemini_router import GEMINI_EFFORTS, GEMINI_RELEASE_DATES
from .catalog_openai_anthropic import openai_efforts


class ProviderError(RuntimeError):
    """A request failed before usable annotation text was returned."""


NAMES = {"openai": "OpenAI", "gemini": "Gemini", "anthropic": "Claude", "openrouter": "OpenRouter"}
KEY_ENV = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
           "anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
ENDPOINTS = {
    "openai": "https://api.openai.com/v1/responses",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
COMMON = ("low", "medium", "high")
FULL_EFFORT = (*COMMON, "xhigh", "max")
DEFAULT_MODELS = {"openai": "gpt-5.4-mini", "gemini": "gemini-3.5-flash-lite",
                  "anthropic": "claude-sonnet-5-5", "openrouter": "openai/gpt-5.4-mini"}


def _midnight(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


# Offline choices use the providers' published release dates and OpenRouter's catalog timestamps.
# Account-specific discovery replaces this menu when the model-list API is available.
PRESETS = {
    "openai": {model: (_midnight(day), openai_efforts(model)) for model, day in (
        ("gpt-6.2-astra", "2026-11-17"), ("gpt-6.2-sol", "2026-11-17"), ("gpt-6.1-terra", "2026-10-26"),
        ("gpt-6.1-sol", "2026-09-29"), ("gpt-6-luna", "2026-09-22"), ("gpt-6-sol", "2026-09-22"),
        ("gpt-6-astra", "2026-09-03"), ("gpt-5.4-mini", "2026-03-17"))},
    "gemini": {model: (_midnight(GEMINI_RELEASE_DATES[model]), GEMINI_EFFORTS[model]) for model in (
        "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-argon", "gemini-3.8-flash",
        "gemini-3.6-flash", "gemini-3.5-flash-lite")},
    "anthropic": {model: (_midnight(day), FULL_EFFORT) for model, day in (
        ("claude-fable-5-2", "2026-11-09"), ("claude-haiku-5-5", "2026-10-07"),
        ("claude-sonnet-5-5", "2026-09-28"), ("claude-opus-5-5", "2026-09-22"))},
    "openrouter": {
        "z-ai/glm-5.4": (1796186836, ("low", "high", "max")),
        "google/gemini-4-neon": (1795006977, (*COMMON, "xhigh")),
        "openai/gpt-6.2-astra": (1794938423, FULL_EFFORT),
        "openai/gpt-6.2-sol": (1794938371, FULL_EFFORT),
        "qwen/qwen4-max": (1794795526, ("none", "low", "high", "xhigh")),
        "anthropic/claude-fable-5.2": (1794253781, FULL_EFFORT),
        "anthropic/claude-sonnet-5.5": (1790618686, FULL_EFFORT),
        "x-ai/grok-4.7": (1790007541, (*COMMON, "xhigh")),
        "openai/gpt-5.4-mini": (1773748178, ("none", *COMMON, "xhigh")),
    },
}
CUSTOM_EFFORTS = {
    "openai": ("none", "minimal", *COMMON, "xhigh", "max"),
    "gemini": ("minimal", *COMMON, "xhigh"),
    "anthropic": (*COMMON, "xhigh", "max"),
    "openrouter": ("none", "minimal", *COMMON, "xhigh", "max"),
}


def provider_catalog():
    """Presets are hints. Direct model IDs are also accepted."""
    return [
        {"id": provider, "name": name, "env": KEY_ENV[provider],
         "default_model": DEFAULT_MODELS[provider],
         "models": [{"id": model, "released": released, "efforts": list(efforts)}
                    for model, (released, efforts) in sorted(PRESETS[provider].items(),
                                                              key=lambda item: (-item[1][0], item[0]))],
         "efforts": list(CUSTOM_EFFORTS[provider])}
        for provider, name in NAMES.items()
    ]


def validate_model(provider, model, effort=None):
    if not isinstance(model, str) or not model.strip() or len(model) > 240:
        raise ValueError("Enter a model ID.")
    if provider == "mock" and effort is None:
        return
    if provider not in NAMES:
        raise ValueError("Choose OpenAI, Gemini, Claude, or OpenRouter.")
    if provider == "gemini" and not re.fullmatch(r"[\w.-]+", model):
        raise ValueError("Enter the Gemini model ID, for example gemini-3.5-flash-lite.")
    if provider == "openrouter" and ("@preset/" in model or model == "openrouter/auto"):
        raise ValueError("Choose an explicit OpenRouter vision model ID.")
    # The live catalog can add supported levels after this package is released.
    # Validate the provider's request vocabulary here. The menu uses per-model capabilities.
    allowed = CUSTOM_EFFORTS[provider]
    if effort is not None and effort not in allowed:
        raise ValueError(f"{model} does not support the selected effort. Choose the provider default or "
                         f"{', '.join(allowed)}.")


def _request(provider, model, effort, prompt, image_bytes, schema, key):
    image = base64.b64encode(image_bytes).decode("ascii")
    data_url = "data:image/png;base64," + image
    url = ENDPOINTS[provider]
    headers = {"Content-Type": "application/json"}
    strict_format = {"name": "landmarks", "strict": True, "schema": schema}

    if provider == "gemini":
        url += quote(model, safe="") + ":generateContent"
        headers["x-goog-api-key"] = key
        config = {"responseMimeType": "application/json", "responseJsonSchema": schema}
        if effort:
            config["thinkingConfig"] = {"thinkingLevel": effort.upper()}
        parts = [{"inlineData": {"mimeType": "image/png", "data": image}}, {"text": prompt}]
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}

    elif provider == "anthropic":
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        output = {"format": {"type": "json_schema", "schema": schema}}
        if effort:
            output["effort"] = effort
        blocks = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
                  {"type": "text", "text": prompt}]
        max_tokens = 32768 if effort in ("xhigh", "max") else 8192
        body = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": blocks}],
                "output_config": output}

    elif provider == "openai":
        headers["Authorization"] = "Bearer " + key
        blocks = [{"type": "input_text", "text": prompt},
                  {"type": "input_image", "image_url": data_url, "detail": "high"}]
        body = {"model": model, "store": False, "input": [{"role": "user", "content": blocks}],
                "text": {"format": {"type": "json_schema", **strict_format}}}
        if effort:
            body["reasoning"] = {"effort": effort}

    else:
        headers["Authorization"] = "Bearer " + key
        blocks = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": data_url}}]
        body = {"model": model, "provider": {"require_parameters": True},
                "messages": [{"role": "user", "content": blocks}],
                "response_format": {"type": "json_schema", "json_schema": strict_format}}
        if effort:
            body["reasoning"] = {"effort": effort}

    return Request(url, data=json.dumps(body, allow_nan=False).encode(), headers=headers, method="POST")


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _send(request, *, timeout=180, max_bytes=None):
    context = ssl.create_default_context()
    if not context.get_ca_certs() and not (os.getenv("SSL_CERT_FILE") or os.getenv("SSL_CERT_DIR")):
        # Some portable Python builds have no configured operating-system trust store.
        context.load_verify_locations(cafile=certifi.where())
    opener = build_opener(_NoRedirects(), HTTPSHandler(context=context))
    try:
        response = opener.open(request, timeout=timeout)
    except HTTPError as error:
        response = error
    with response:
        body = response.read() if max_bytes is None else response.read(max_bytes + 1)
        if max_bytes is not None and len(body) > max_bytes:
            raise ProviderError("The provider returned too much model metadata.")
        return response.status, body.decode("utf8", errors="replace")


def _result(provider, raw):
    """Only final text goes into the local prediction cache."""
    if provider == "openai":
        status = raw.get("status")
        blocks = [block for item in raw.get("output", []) if item.get("type") == "message"
                  and item.get("phase") != "commentary" for block in item.get("content", [])]
        if any(block.get("type") == "refusal" for block in blocks):
            status = "refused"
        text = "".join(b["text"] for b in blocks if b["type"] == "output_text")
        complete = status == "completed"
    elif provider == "openrouter":
        choice = raw["choices"][0]
        status = choice.get("finish_reason")
        text = choice["message"].get("content")
        complete = status == "stop" and not choice["message"].get("refusal")
    elif provider == "gemini":
        candidates = raw.get("candidates") or []
        choice = candidates[0] if candidates else {}
        status = choice.get("finishReason") or raw.get("promptFeedback", {}).get("blockReason")
        text = "".join(p["text"] for p in choice.get("content", {}).get("parts", [])
                       if isinstance(p.get("text"), str) and not p.get("thought"))
        complete = status == "STOP"
    else:
        status = raw.get("stop_reason")
        text = "".join(b["text"] for b in raw.get("content", []) if b.get("type") == "text")
        complete = status == "end_turn"
    if not complete or not isinstance(text, str) or not text.strip():
        raise ProviderError(f"{NAMES[provider]} returned no complete annotation (finish: {status or 'unknown'}).")
    return text, {"returned_model": raw.get("modelVersion") if provider == "gemini" else raw.get("model"),
                  "response_id": raw.get("responseId") if provider == "gemini" else raw.get("id")}


def infer(*, provider, model, reasoning_effort, prompt, image_bytes, schema, api_key=None,
          on_send=None, on_response=None):
    validate_model(provider, model, reasoning_effort)
    key = api_key or os.getenv(KEY_ENV[provider])
    if not key or not key.strip():
        raise ValueError(f"Enter a {NAMES[provider]} API key or set {KEY_ENV[provider]}.")
    key = key.strip()
    if not key.isascii() or any(ch.isspace() or not ch.isprintable() for ch in key):
        raise ValueError("The API key contains whitespace or non-ASCII characters.")
    request = _request(provider, model, reasoning_effort, prompt, image_bytes, schema, key)
    if on_send is not None:
        on_send()
    try:
        status, body = _send(request)
    except (OSError, URLError, HTTPException):
        if on_response is not None:
            on_response({"kind": "unknown", "usd": None})
        raise ProviderError(f"Could not reach {NAMES[provider]}. Check the connection and retry.") from None
    try:
        raw = json.loads(body, parse_float=Decimal)
        # Scrub decoded strings too, including credentials escaped by an API error.
        raw = _redact(raw, key)
    except (ValueError, TypeError):
        raw = {}
    if on_response is not None:
        on_response(response_receipt(provider, model, raw, status))
    if status >= 300 or isinstance(raw, dict) and raw.get("error"):
        if status in (401, 403):
            raise ProviderError(f"{NAMES[provider]} rejected the key or model access (HTTP {status}).")
        details = raw.get("error") if isinstance(raw, dict) else None
        message = details.get("message") if isinstance(details, dict) else ""
        raise ProviderError(f"{NAMES[provider]} request failed (HTTP {status}). {str(message or '')[:500]}".strip())
    try:
        return _result(provider, raw)
    except (TypeError, KeyError, IndexError, AttributeError):
        raise ProviderError(f"{NAMES[provider]} returned an unreadable response. Retry the trial image.") from None


def _redact(value, key):
    if isinstance(value, str):
        return value.replace(key, "[redacted]")
    if isinstance(value, list):
        return [_redact(item, key) for item in value]
    if isinstance(value, dict):
        return {name.replace(key, "[redacted]"): _redact(item, key) for name, item in value.items()}
    return value
