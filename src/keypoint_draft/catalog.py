"""Discover vision models for the current provider account, independently of annotation."""

import hashlib
import json
import os
from http.client import HTTPException
from threading import Lock
from time import monotonic
from urllib.request import Request

from .catalog_gemini_router import fetch_gemini, fetch_openrouter
from .catalog_openai_anthropic import fetch_anthropic, fetch_openai
from .providers import CUSTOM_EFFORTS, KEY_ENV, NAMES, ProviderError, _send, provider_catalog


FETCHERS = {"openai": fetch_openai, "gemini": fetch_gemini,
            "anthropic": fetch_anthropic, "openrouter": fetch_openrouter}
CACHE_SECONDS = 15 * 60


def _get_page(url, headers):
    request = Request(url, headers={"Accept": "application/json", **headers}, method="GET")
    status, body = _send(request, timeout=12, max_bytes=16 * 1024 * 1024)
    if status != 200:
        # A provider error body may echo request headers or account details.
        if status in (401, 403):
            raise ProviderError(f"The provider denied access to the model list (HTTP {status}). Check your API key.")
        raise ProviderError(f"The model list request returned HTTP {status}.")
    page = json.loads(body)
    if not isinstance(page, dict) or page.get("error"):
        raise ValueError("Expected a model catalog object.")
    return page


def _menu(provider, rows, presets):
    known = {model["id"]: model for model in presets}
    models = {}
    for row in rows:
        model_id = row["id"]
        preset = known.get(model_id, {})
        released = row.get("released") or preset.get("released")
        efforts = row.get("efforts", preset.get("efforts", []))
        entry = {"id": model_id, "released": released,
                 "efforts": [level for level in CUSTOM_EFFORTS[provider] if level in efforts]}
        if model_id not in models or (released or 0) > (models[model_id]["released"] or 0):
            models[model_id] = entry
    return sorted(models.values(), key=lambda m: (-(m["released"] or 0), m["id"].casefold()))


class ModelCatalog:
    def __init__(self):
        # Each provider holds one account's most recent list for this local app session.
        self._latest = {}
        self._locks = {provider: Lock() for provider in FETCHERS}

    def list_models(self, provider, key=None, *, force=False):
        if provider not in FETCHERS:
            raise ValueError("Choose OpenAI, Gemini, Claude, or OpenRouter.")
        presets = next(p["models"] for p in provider_catalog() if p["id"] == provider)
        fallback = {"models": presets, "source": "fallback"}
        key = (key or os.getenv(KEY_ENV[provider]) or "").strip()
        if not key and provider != "openrouter":
            return {**fallback, "message": f"Showing bundled models. Add a {NAMES[provider]} API key to load your account’s list."}
        if key and (not key.isascii() or any(c.isspace() or not c.isprintable() for c in key)):
            return {**fallback, "message": "Showing bundled models. Check the API key for spaces or invalid characters."}

        account = hashlib.sha256(key.encode()).digest()
        with self._locks[provider]:
            cached = self._latest.get(provider)
            if cached and cached[0] != account:
                cached = None
            if cached and not force and monotonic() - cached[1] < CACHE_SECONDS:
                return {"models": cached[2], "source": "cached"}
            try:
                rows = FETCHERS[provider](key, _get_page)
                models = _menu(provider, rows, presets)
            except ProviderError as exc:
                error = str(exc)
            except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError, OverflowError):
                error = f"Could not read the {NAMES[provider]} model list."
            else:
                self._latest[provider] = (account, monotonic(), models)
                result = {"models": models, "source": "live"}
                if not models:
                    result["message"] = "No compatible vision models were listed. You can enter a custom model ID."
                return result
            if cached:
                return {"models": cached[2], "source": "cached", "message": f"{error} Showing the last successful list."}
            return {**fallback, "message": f"{error} Showing bundled models."}
