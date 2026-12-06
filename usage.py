"""Token counting and cost, for the agent (Agents SDK usage) and the one-shot JSON calls in llm.py.

Prices: Vertex AI, Gemini 3.5 Flash-Lite, Standard tier, global region, USD per 1M tokens,
checked 2026-12-06 on cloud.google.com/vertex-ai/generative-ai/pricing. Override with env vars
if the price or the model changes.
"""

import os
import threading

PRICE_INPUT = float(os.environ.get("MONEYLENS_PRICE_INPUT", "0.30"))
PRICE_CACHED = float(os.environ.get("MONEYLENS_PRICE_CACHED", "0.03"))
PRICE_OUTPUT = float(os.environ.get("MONEYLENS_PRICE_OUTPUT", "2.50"))


def empty() -> dict:
    return {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0}


def cost(u: dict) -> float:
    """Input tokens include the cached ones; cached tokens are billed at the cache price instead."""
    fresh = max(0, u["input_tokens"] - u["cached_tokens"])
    return (fresh * PRICE_INPUT + u["cached_tokens"] * PRICE_CACHED + u["output_tokens"] * PRICE_OUTPUT) / 1e6


def with_cost(u: dict) -> dict:
    return {**u, "cost_usd": round(cost(u), 6)}


def add(total: dict, part: dict) -> dict:
    for k in empty():
        total[k] += part.get(k, 0) or 0
    return total


def from_agents(usage) -> dict:
    """Agents SDK Usage (result.context_wrapper.usage) -> plain dict."""
    details = getattr(usage, "input_tokens_details", None)
    return {"requests": usage.requests, "input_tokens": usage.input_tokens,
            "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
            "output_tokens": usage.output_tokens}


def from_litellm(response) -> dict:
    u = getattr(response, "usage", None)
    if u is None:
        return {**empty(), "requests": 1}
    details = getattr(u, "prompt_tokens_details", None)
    return {"requests": 1, "input_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
            "output_tokens": getattr(u, "completion_tokens", 0) or 0}


# Running total for llm.py calls (column mapping, categories). The evals read it around one
# upload to get the cost of that upload; the app logs it per upload.
_lock = threading.Lock()
_llm_total = empty()


def record_llm(part: dict):
    with _lock:
        add(_llm_total, part)


def llm_snapshot() -> dict:
    with _lock:
        return dict(_llm_total)


def diff(after: dict, before: dict) -> dict:
    return {k: after[k] - before[k] for k in empty()}
