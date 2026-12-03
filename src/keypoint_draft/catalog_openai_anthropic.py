"""Discover vision models compatible with our structured Responses and Messages requests."""

import re
from datetime import date, datetime, timezone
from urllib.parse import urlencode


_LOW_HIGH = ("low", "medium", "high")
_LOW_MAX = (*_LOW_HIGH, "xhigh", "max")
_NONE_XHIGH = ("none", *_LOW_HIGH, "xhigh")

# /v1/models lists IDs and creation times but not I/O modalities or structured output
# support. These families support both in the Responses API; dated snapshots inherit
# their base model's capabilities. The first GPT-4o snapshot predates strict JSON.
# https://developers.openai.com/api/docs/models/all
_OPENAI_EFFORTS = {
    **dict.fromkeys(("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-astra"), _LOW_MAX),
    **dict.fromkeys(("gpt-6.1-terra", "gpt-6-luna", "gpt-6-sol", "gpt-5.6", "gpt-5.6-luna",
                     "gpt-5.6-terra", "gpt-5.6-sol"), ("none", *_LOW_MAX)),
    **dict.fromkeys(("gpt-5.5", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.2"), _NONE_XHIGH),
    "gpt-5.5-pro": ("medium", "high", "xhigh"),
    **dict.fromkeys(("gpt-5.3-codex", "gpt-5.2-codex"), (*_LOW_HIGH, "xhigh")),
    # A dated snapshot or older alias appears only if the account API still lists
    # it. These all support input_image and structured_outputs on Responses.
    **dict.fromkeys(("chat-latest", "gpt-5.3-chat-latest", "gpt-5.2-chat-latest", "gpt-5.1-chat-latest",
                     "gpt-5-chat-latest", "gpt-5.1-codex-max", "gpt-5.1-codex", "gpt-5.1-codex-mini",
                     "gpt-5-codex", "codex-mini-latest", "gpt-4.5-preview", "o1-pro"), ()),
    "gpt-5.1": ("none", *_LOW_HIGH),
    **dict.fromkeys(("gpt-5", "gpt-5-mini", "gpt-5-nano"), ("minimal", *_LOW_HIGH)),
    "gpt-5-pro": ("high",),
    **dict.fromkeys(("gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o", "gpt-4o-mini"), ()),
    **dict.fromkeys(("o1", "o3", "o4-mini"), _LOW_HIGH),
    "o3-pro": (),  # Use the provider default.
}


def _openai_base(model_id):
    # Fine-tuned model IDs start with ft:<base snapshot>:<organization>:...
    snapshot = model_id.split(":", 2)[1] if model_id.startswith("ft:") else model_id
    if snapshot == "gpt-4o-2024-05-13":
        return ""
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", snapshot)


def openai_efforts(model_id):
    """Return documented supported settings for a known ID, or None if unverified."""
    levels = _OPENAI_EFFORTS.get(_openai_base(model_id))
    return list(levels) if levels is not None else None


def fetch_openai(key, get_page):
    """The OpenAI models endpoint returns the entire account catalog in one request."""
    page = get_page("https://api.openai.com/v1/models", {"Authorization": f"Bearer {key}"})
    today = datetime.now(timezone.utc).date()
    models = []
    if not isinstance(page.get("data"), list):
        raise ValueError("OpenAI returned an unreadable model list.")
    for row in page["data"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            continue
        model_id = row["id"]
        base = _openai_base(model_id)
        efforts = openai_efforts(model_id)
        # Include new revisions of the general-purpose families as they appear in
        # an account. Specialized products such as audio/chat/pro have different
        # contracts and are only offered above when known to accept our request.
        if efforts is None and not re.fullmatch(r"gpt-(?:[5-9]|[1-9]\d+)(?:\.\d+)?(?:-(?:astra|sol|terra|luna|mini|nano))?", base):
            continue
        if row.get("shutdown_date") and date.fromisoformat(row["shutdown_date"]) <= today:
            continue
        created = row.get("created")
        models.append({"id": model_id, "released": created if type(created) is int and created > 0 else None,
                       "efforts": efforts or []})
    return models


# The API sometimes returns null capabilities. Fall back to documented models
# only in that case. A provider's explicit capability flags always take priority.
# https://platform.claude.com/docs/en/build-with-claude/structured-outputs
_CLAUDE_STRUCTURED = {
    "claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1", "claude-mythos-5-1",
    "claude-fable-5", "claude-mythos-5", "claude-mythos-preview", "claude-opus-5-5",
    "claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5", "claude-haiku-5-5",
    "claude-haiku-4-5", "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6",
    "claude-sonnet-4-6", "claude-opus-4-5",
}


def _supports(capabilities, name):
    flag = capabilities.get(name)
    return isinstance(flag, dict) and flag.get("supported") is True


def _anthropic_model(row):
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
        return None
    model_id = row["id"]
    capabilities = row.get("capabilities")
    if row.get("lifecycle") == "retired":
        return None
    if capabilities is None:
        if re.sub(r"-\d{8}$", "", model_id) not in _CLAUDE_STRUCTURED:
            return None
    elif not isinstance(capabilities, dict) or not all(
        _supports(capabilities, name) for name in ("image_input", "structured_outputs")
    ):
        return None

    created = row.get("created_at")
    timestamp = int(datetime.fromisoformat(created).timestamp()) if created else 0
    model = {"id": model_id, "released": timestamp if timestamp > 0 else None}
    effort = (capabilities or {}).get("effort")
    if isinstance(effort, dict):
        model["efforts"] = [level for level in _LOW_MAX if effort.get("supported") and _supports(effort, level)]
    return model


def fetch_anthropic(key, get_page):
    """Read every page, accepting only image input + structured output models."""
    endpoint = "https://api.anthropic.com/v1/models?"
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    params = {"limit": 1000}
    seen_cursors = set()
    models = []
    while True:
        page = get_page(endpoint + urlencode(params), headers)
        if not isinstance(page.get("data"), list):
            raise ValueError("Claude returned an unreadable model list.")
        for row in page["data"]:
            model = _anthropic_model(row)
            if model is not None:
                models.append(model)
        if not page.get("has_more"):
            return models
        cursor = page.get("last_id")
        if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
            raise ValueError("Claude returned an invalid model list cursor.")
        seen_cursors.add(cursor)
        params["after_id"] = cursor
