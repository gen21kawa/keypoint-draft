"""USD receipts for a single, non-streaming image-to-text request.

Public standard-tier prices per million tokens, checked 2026-12-04. Calculations
use the provider's token counts (including image tokens) and decimal arithmetic.
Account-specific discounts, free tiers, credits and taxes are outside these estimates.
"""

import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

# Each row is (ordinary input, cached input, output). Keys are provider model
# IDs, never substrings: e.g. a new "pro" model must have its own rates.
# https://developers.openai.com/api/docs/pricing.md
_OPENAI = {
    "gpt-6.2-astra": ("8", ".4", "40"), "gpt-6.2-sol": ("2", ".1", "10"),
    "gpt-6.1-terra": ("1", ".05", "5"), "gpt-6.1-sol": ("2", ".1", "10"),
    "gpt-6-astra": ("10", "1", "50"), "gpt-6-sol": ("2", ".2", "10"),
    "gpt-6-luna": (".1", ".01", ".5"),
    "gpt-5.6-sol": ("5", ".5", "30"), "gpt-5.6-terra": ("2", ".2", "12"),
    "gpt-5.6-luna": (".2", ".02", "1.2"), "gpt-5.5": ("5", ".5", "30"),
    "gpt-5.4": ("2.5", ".25", "15"), "gpt-5.4-mini": (".75", ".075", "4.5"),
    "gpt-5.4-nano": (".2", ".02", "1.25"), "gpt-5.2": ("1.75", ".175", "14"),
    "gpt-5.1": ("1.25", ".125", "10"), "gpt-5": ("1.25", ".125", "10"),
    "gpt-5-mini": (".25", ".025", "2"), "gpt-5-nano": (".05", ".005", ".4"),
    "gpt-4.1": ("2", ".5", "8"), "gpt-4.1-mini": (".4", ".1", "1.6"),
    "gpt-4o": ("2.5", "1.25", "10"), "gpt-4o-mini": (".15", ".075", ".6"),
    "o3": ("2", ".5", "8"),
}
# https://aistudio.google.com/docs/pricing
_GEMINI = {
    "gemini-4-neon": ("3", ".15", "15"), "gemini-4-carbon": ("4", ".2", "20"),
    "gemini-4-hydrogen": ("1.5", ".075", "7.5"), "gemini-4-argon": ("4", ".2", "20"),
    "gemini-3.8-flash": (".75", ".075", "3.75"), "gemini-3.6-flash": (".75", ".075", "3.75"),
    "gemini-3.5-flash-lite": (".3", ".03", "2.5"), "gemini-3.1-flash-lite": (".25", ".025", "1.5"),
    "gemini-3.1-pro-preview": ("2", ".2", "12"), "gemini-3-flash-preview": (".5", ".05", "3"),
    "gemini-robotics-er-2-preview": ("1", ".1", "5"), "gemini-2.5-flash-lite": (".1", ".01", ".4"),
}
# https://platform.claude.com/docs/en/about-claude/pricing
_CLAUDE = {
    "claude-fable-5-2": ("8", ".2", "40"), "claude-mythos-5-2": ("8", ".2", "40"),
    "claude-opus-5-5": ("4", ".2", "20"), "claude-sonnet-5-5": ("2", ".1", "10"),
    "claude-haiku-5-5": (".1", ".01", ".5"), "claude-fable-5-1": ("10", ".25", "50"),
    "claude-fable-5": ("10", "1", "50"), "claude-opus-5": ("5", ".5", "25"),
    "claude-opus-4-8": ("5", ".5", "25"), "claude-opus-4-7": ("5", ".5", "25"),
    "claude-opus-4-6": ("5", ".5", "25"), "claude-sonnet-5": ("2", ".2", "10"),
    "claude-sonnet-4-6": ("3", ".3", "15"), "claude-haiku-4-5": ("1", ".1", "5"),
}


def _count(obj, field, default=None):
    value = obj.get(field, default)
    if type(value) is not int or value < 0:
        raise ValueError("Missing or invalid token count")
    return value


def _discounted_input(inputs, reads, writes=0):
    ordinary = inputs - reads - writes
    if ordinary < 0:
        raise ValueError("Cache exceeds input")
    return ordinary


def _openai(model, raw, usage):
    if raw.get("service_tier") not in (None, "default"):
        raise ValueError("Unknown service tier")
    # Dated snapshot names use family rates on these models. Older GPT-4o
    # snapshots have different prices, so recognize only the current snapshot.
    if model.startswith("gpt-4o-") and not model.startswith("gpt-4o-mini"):
        if model in ("gpt-4o-2024-08-06", "gpt-4o-2024-11-20"):
            model = "gpt-4o"
    else:
        model = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    ordinary_rate, cached_rate, output_rate = map(Decimal, _OPENAI[model])
    inputs, outputs = _count(usage, "input_tokens"), _count(usage, "output_tokens")
    details = usage.get("input_tokens_details") or {}
    reads, writes = _count(details, "cached_tokens", 0), _count(details, "cache_write_tokens", 0)
    ordinary = _discounted_input(inputs, reads, writes)
    if inputs > 272_000 and (model.startswith(("gpt-6", "gpt-5.6")) or model in ("gpt-5.4", "gpt-5.5")):
        ordinary_rate *= 2
        cached_rate *= 2
        output_rate *= Decimal("1.5")
    # Output already includes reasoning. 30 minutes is the API's default write TTL.
    # https://developers.openai.com/api/docs/guides/prompt-caching
    ttl = details.get("cache_write_tokens_details") or {}
    long_writes = _count(ttl, "ttl_12h_tokens", 0)
    short_writes = _count(ttl, "ttl_30m_tokens", writes - long_writes)
    if short_writes + long_writes != writes or (writes and not model.startswith(("gpt-6", "gpt-5.6"))):
        raise ValueError("Unsupported cache write counts")
    weighted_writes = short_writes * Decimal("1.25") + long_writes * Decimal("2.5")
    return (ordinary + weighted_writes) * ordinary_rate + reads * cached_rate + outputs * output_rate


def _claude(model, usage):
    model = re.sub(r"-\d{8}$", "", model)
    if usage.get("service_tier") not in (None, "standard") or usage.get("inference_geo") not in (None, "global"):
        raise ValueError("Non-standard routing")
    inputs, outputs = _count(usage, "input_tokens"), _count(usage, "output_tokens")
    # Claude reports ordinary inputs, cache reads and cache writes separately.
    reads = _count(usage, "cache_read_input_tokens", 0)
    writes = _count(usage, "cache_creation_input_tokens", 0)
    ttl = usage.get("cache_creation") or {}
    long_writes = _count(ttl, "ephemeral_1h_input_tokens", 0)
    short_writes = _count(ttl, "ephemeral_5m_input_tokens", writes - long_writes)
    if short_writes + long_writes != writes:
        raise ValueError("Inconsistent cache write counts")
    ordinary_rate, cached_rate, output_rate = map(Decimal, _CLAUDE[model])
    if model == "claude-haiku-5-5" and inputs + reads + writes > 100_000:
        ordinary_rate, cached_rate, output_rate = Decimal(".5"), Decimal(".05"), Decimal("2.5")
    weighted_writes = short_writes * Decimal("1.25") + long_writes * 2
    return (inputs + weighted_writes) * ordinary_rate + reads * cached_rate + outputs * output_rate


def _gemini(model, usage, finish):
    tier = str(usage.get("serviceTier", "standard")).lower().removeprefix("service_tier_")
    if tier not in ("standard", "unspecified"):
        raise ValueError("Unknown service tier")
    inputs = _count(usage, "promptTokenCount")
    reads = _count(usage, "cachedContentTokenCount", 0)
    ordinary = _discounted_input(inputs, reads)
    # Gemini's candidate count excludes thoughts; promptTokenCount includes the image.
    outputs = 0
    if finish != "SAFETY":
        if "candidatesTokenCount" in usage or "totalTokenCount" not in usage:
            outputs = _count(usage, "candidatesTokenCount") + _count(usage, "thoughtsTokenCount", 0)
        else:
            outputs = _count(usage, "totalTokenCount") - inputs
            if outputs < _count(usage, "thoughtsTokenCount", 0):
                raise ValueError("Incomplete Gemini usage")
    if _count(usage, "toolUsePromptTokenCount", 0):
        raise ValueError("Unsupported extra tool usage")
    rates = _GEMINI[model]
    if model == "gemini-3.1-pro-preview" and inputs > 200_000:
        rates = ("4", ".4", "18")
    ordinary_rate, cached_rate, output_rate = map(Decimal, rates)
    cost = ordinary * ordinary_rate + reads * cached_rate + outputs * output_rate
    if (datetime.now(timezone.utc).year >= 2027
            and model in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-robotics-er-2-preview")):
        cost *= 2
    return cost


def _amount(value):
    if not isinstance(value, (str, int, float, Decimal)) or isinstance(value, bool):
        raise ValueError("Missing reported cost")
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0 or not -308 <= amount.adjusted() <= 308:
        raise ValueError("Invalid reported cost")
    return amount


def response_receipt(provider, requested_model, raw, status):
    """Use billing evidence even when the provider returned unusable annotation text."""
    try:
        usage = raw.get("usageMetadata" if provider == "gemini" else "usage") or {}
        if provider == "gemini":
            # Unary generateContent has explicit rules for blocked/incomplete outputs.
            # https://aistudio.google.com/docs/billing#am-i-charged-for-failed-requests
            choices = raw.get("candidates") or []
            finish = choices[0].get("finishReason") if choices else None
            blocked = not choices and (raw.get("promptFeedback") or {}).get("blockReason")
            if status >= 400 or blocked or (finish and finish not in ("STOP", "MAX_TOKENS", "CONTINUATION", "SAFETY")):
                return {"kind": "rejected", "usd": "0"}
        if status in (400, 401, 402, 403, 404, 413, 422, 429) and not usage:
            return {"kind": "rejected", "usd": "0"}
        if provider == "openrouter":
            # https://openrouter.ai/docs/cookbook/administration/usage-accounting
            amount = _amount(usage.get("cost"))
            if usage.get("is_byok") is True:
                upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
                amount += _amount(upstream)
                return {"kind": "estimated", "usd": str(amount)}
            return {"kind": "reported", "usd": str(amount)}
        if provider == "gemini":
            model = raw.get("modelVersion") or requested_model
            value = _gemini(model.removeprefix("models/"), usage, finish)
        elif provider == "openai":
            value = _openai(raw.get("model") or requested_model, raw, usage)
        else:
            value = _claude(raw.get("model") or requested_model, usage)
        return {"kind": "estimated", "usd": format(value / 1_000_000, "f")}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, InvalidOperation):
        # A new model, malformed usage or absent rate should never break annotation.
        return {"kind": "unknown", "usd": None}
