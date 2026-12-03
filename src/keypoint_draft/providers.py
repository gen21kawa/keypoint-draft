"""Direct, non-streaming vision requests using each provider's HTTPS API."""

import base64
import json
import os
import re
import ssl
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

import certifi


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
OPENAI_EFFORTS = ("none", *COMMON, "xhigh")
MODEL_EFFORTS = {
    "openai": {"gpt-5.4-mini": OPENAI_EFFORTS, "gpt-6.2-sol": (*COMMON, "xhigh", "max")},
    "gemini": {"gemini-3.5-flash-lite": ("minimal", *COMMON), "gemini-3.8-flash": COMMON},
    "anthropic": {"claude-sonnet-5-5": (*COMMON, "xhigh", "max"),
                  "claude-opus-5-5": (*COMMON, "xhigh", "max")},
    "openrouter": {"openai/gpt-5.4-mini": OPENAI_EFFORTS,
                   "anthropic/claude-sonnet-5.5": (*COMMON, "xhigh", "max")},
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
         "models": [{"id": model, "efforts": list(efforts)}
                    for model, efforts in MODEL_EFFORTS[provider].items()],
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
    allowed = MODEL_EFFORTS[provider].get(model, CUSTOM_EFFORTS[provider])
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


def _send(request):
    context = ssl.create_default_context()
    if not context.get_ca_certs() and not (os.getenv("SSL_CERT_FILE") or os.getenv("SSL_CERT_DIR")):
        # Some portable Python builds have no configured operating-system trust store.
        context.load_verify_locations(cafile=certifi.where())
    opener = build_opener(_NoRedirects(), HTTPSHandler(context=context))
    try:
        response = opener.open(request, timeout=180)
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.read().decode("utf8", errors="replace")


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


def infer(*, provider, model, reasoning_effort, prompt, image_bytes, schema, api_key=None):
    validate_model(provider, model, reasoning_effort)
    key = api_key or os.getenv(KEY_ENV[provider])
    if not key or not key.strip():
        raise ValueError(f"Enter a {NAMES[provider]} API key or set {KEY_ENV[provider]}.")
    key = key.strip()
    if not key.isascii() or any(ch.isspace() or not ch.isprintable() for ch in key):
        raise ValueError("The API key contains whitespace or non-ASCII characters.")
    request = _request(provider, model, reasoning_effort, prompt, image_bytes, schema, key)
    try:
        status, body = _send(request)
    except (OSError, URLError, HTTPException):
        raise ProviderError(f"Could not reach {NAMES[provider]}. Check the connection and retry.") from None
    try:
        raw = json.loads(body)
        # Scrub decoded strings too, including credentials escaped by an API error.
        raw = _redact(raw, key)
    except (ValueError, TypeError):
        raw = {}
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
