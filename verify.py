"""Number verifier: the critic half of a generator/critic loop.

Every dollar amount in the agent's answer must appear in some tool result from this turn.
A model that adds numbers "in its head" gets caught here and is asked to recompute with a tool.
The critic is plain code, not a second model: it can't be talked out of a wrong number.
"""

import json
import re

DOLLARS = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d{1,2})?")
NUMBERS = re.compile(r"-?\d+(?:\.\d+)?")


def dollar_amounts(text: str) -> list[tuple[str, float, bool]]:
    """[(as written, value, has_cents)] for every $ amount in the text."""
    out = []
    for m in DOLLARS.finditer(text or ""):
        written = m.group(0)
        out.append((written, float(m.group(1).replace(",", "") + (m.group(2) or "")), m.group(2) is not None))
    return out


def tool_numbers(tool_results: list[str]) -> list[float]:
    nums = []
    for r in tool_results:
        nums += [abs(float(n)) for n in NUMBERS.findall(r)]
    return nums


def ungrounded(answer: str, tool_results: list[str]) -> list[str]:
    """Dollar amounts in the answer that no tool returned (cents must match; whole dollars may round)."""
    known = tool_numbers(tool_results)
    bad = []
    for written, value, has_cents in dollar_amounts(answer):
        tolerance = 0.006 if has_cents else 0.5 + 1e-9
        if not any(abs(value - k) <= tolerance for k in known):
            bad.append(written)
    return list(dict.fromkeys(bad))


def correction_prompt(bad: list[str]) -> str:
    return (f"Check your last answer: {', '.join(bad)} did not come from any tool result. "
            "Don't add or multiply numbers yourself. Get each total with SQL (SUM) or run_python, "
            "then give the corrected answer in full.")


def check_payload(bad: list[str], retried: bool) -> dict:
    """What the page shows under the answer."""
    if not bad:
        return {"status": "verified", "note": "Numbers checked against your data" + (" (recomputed once)" if retried else "")}
    return {"status": "unverified", "note": f"Couldn't confirm {', '.join(bad)}. Double-check before relying on it."}


def results_text(tool_calls: list[dict]) -> list[str]:
    return [c.get("full_result", c.get("result", "")) for c in tool_calls] + [json.dumps(c.get("args", {})) for c in tool_calls]
