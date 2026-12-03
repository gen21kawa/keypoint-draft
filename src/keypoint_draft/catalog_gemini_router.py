"""Vision model discovery for the Gemini Developer API and OpenRouter."""

import re
from datetime import date, datetime, timezone
from urllib.parse import urlencode


# Google's ListModels response omits release dates and per-model thinking levels.
# Dates are for these exact IDs: https://aistudio.google.com/docs/changelog
GEMINI_RELEASE_DATES = {
    "gemini-4-neon": "2026-11-18",
    "gemini-4-hydrogen": "2026-11-12",
    "gemini-4-carbon": "2026-11-10",
    "gemini-4-argon": "2026-10-13",
    "gemini-3.8-flash": "2026-09-02",
    "gemini-robotics-er-2-preview": "2026-07-30",
    "gemini-3.6-flash": "2026-07-21",
    "gemini-3.5-flash-lite": "2026-07-21",
    "gemini-3.1-flash-lite": "2026-05-07",
    "gemini-3.1-pro-preview": "2026-02-19",
    "gemini-3-flash-preview": "2025-12-17",
    "gemini-2.5-flash-lite": "2025-07-22",
}

# https://aistudio.google.com/docs/thinking?generate-content=true
# The app sends thinkingLevel. Gemini 2.5 uses a numeric thinkingBudget instead.
_STANDARD = ("low", "medium", "high")
_FLASH = ("minimal", *_STANDARD)
GEMINI_EFFORTS = {
    "gemini-4-neon": (*_STANDARD, "xhigh"),
    "gemini-4-hydrogen": (*_STANDARD, "xhigh"),
    "gemini-4-carbon": _STANDARD,
    "gemini-4-argon": _STANDARD,
    "gemini-3.8-flash": _STANDARD,
    "gemini-robotics-er-2-preview": _FLASH,
    "gemini-3.6-flash": _FLASH,
    "gemini-3.5-flash-lite": _FLASH,
    "gemini-3.1-flash-lite": _FLASH,
    "gemini-3.1-pro-preview": _STANDARD,
    "gemini-3-flash-preview": _FLASH,
    "gemini-2.5-flash-lite": (),
}


def _gemini_vision(model_id, model):
    if "generateContent" not in (model.get("supportedGenerationMethods") or []):
        return False
    # ListModels has no modality flags. Match the general-purpose Gemini families
    # and exclude specialist variants that also publish generateContent.
    if model_id in GEMINI_RELEASE_DATES:
        return True
    if model_id in {"gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"}:
        return True
    if not re.fullmatch(r"gemini-[2-9]\d*(?:\.\d+)?-[\w.-]+", model_id):
        return False
    specialist = {"image", "audio", "live", "tts", "transcribe", "translate", "video",
                  "embedding", "embeddings", "decision", "computer", "robotics", "omni",
                  "agent", "research", "streaming", "banana", "music"}
    return not specialist.intersection(model_id.split("-"))


def _gemini_release(model_id):
    release = GEMINI_RELEASE_DATES.get(model_id)
    if not release:
        # A complete snapshot date can be used without guessing the year of a preview.
        match = re.search(r"-(\d{4}-\d{2}-\d{2})$", model_id)
        if not match:
            return None
        release = match.group(1)
    try:
        day = date.fromisoformat(release)
    except ValueError:
        return None
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


def fetch_gemini(key, get_page):
    endpoint = "https://generativelanguage.googleapis.com/v1beta/models"
    query = {"pageSize": 1000}
    models = []
    seen = set()
    while True:
        page = get_page(endpoint + "?" + urlencode(query), {"x-goog-api-key": key})
        rows = page.get("models", [])
        if not isinstance(rows, list):
            raise ValueError("Gemini returned an unreadable model list.")
        for model in rows:
            if not isinstance(model, dict):
                continue
            name = model.get("name")
            if not isinstance(name, str) or not name.startswith("models/"):
                continue
            model_id = name.removeprefix("models/")
            if not _gemini_vision(model_id, model):
                continue
            models.append({"id": model_id, "released": _gemini_release(model_id),
                           "efforts": list(GEMINI_EFFORTS.get(model_id, ()))})
        token = page.get("nextPageToken")
        if not token:
            return models
        if not isinstance(token, str) or token in seen or len(seen) >= 100:
            raise ValueError("Gemini returned an invalid model list page token.")
        seen.add(token)
        query["pageToken"] = token


def fetch_openrouter(key, get_page):
    endpoint = "https://openrouter.ai/api/v1/models"
    query = {"output_modalities": "text", "sort": "newest"}
    headers = {}
    if key:
        endpoint += "/user"
        headers["Authorization"] = "Bearer " + key
    else:
        # These server-side filters are supported by the public endpoint.
        query.update(input_modalities="image", supported_parameters="structured_outputs")
    page = get_page(endpoint + "?" + urlencode(query), headers)
    rows = page.get("data")
    if not isinstance(rows, list):
        raise ValueError("OpenRouter returned an unreadable model list.")
    models = []
    for model in rows:
        if not isinstance(model, dict):
            continue
        model_id = model.get("id")
        if (not isinstance(model_id, str) or "/" not in model_id or model_id.startswith("@preset/")
                or model_id in {"openrouter/auto", "openrouter/free"} or model_id.endswith(":batch")):
            continue
        if "endpoints" in model and "/api/v1/chat/completions" not in (model["endpoints"] or []):
            continue
        arch = model.get("architecture") or {}
        parameters = model.get("supported_parameters") or []
        if ("image" not in (arch.get("input_modalities") or [])
                or "text" not in (arch.get("output_modalities") or [])
                or "structured_outputs" not in parameters):
            continue
        created = model.get("created")
        reasoning = model.get("reasoning") or {}
        supported = reasoning.get("supported_efforts") or []
        levels = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        efforts = [level for level in levels if "reasoning" in parameters and level in supported]
        models.append({"id": model_id, "released": created if type(created) is int and created > 0 else None,
                       "efforts": efforts})
    return models
