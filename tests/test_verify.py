"""The number verifier, including the real failure seen with Gemini on 2026-12-06."""

import json

import verify

NOV_BY_CATEGORY = json.dumps({"columns": ["category", "total"], "rows": [
    ["Rent", 1650.0], ["Groceries", 417.61], ["Shopping", 390.02], ["Food Delivery", 169.46], ["Dining", 158.73],
    ["Transportation", 144.91], ["Utilities", 87.22], ["Coffee", 72.08], ["Subscriptions", 71.47], ["Health & Fitness", 15.0]]})


def test_catches_total_added_in_the_models_head():
    # Gemini listed every category correctly but stated a total of $3,777.50 (true: $3,176.50).
    answer = "In November 2026, your total spending was $3,777.50. Rent: $1,650.00, Groceries: $417.61"
    assert verify.ungrounded(answer, [NOV_BY_CATEGORY]) == ["$3,777.50"]


def test_accepts_amounts_that_came_from_tools():
    total = json.dumps({"columns": ["total"], "rows": [[3176.5]]})
    answer = "You spent $3,176.50 in November. Rent was $1,650 and coffee $72.08."
    assert verify.ungrounded(answer, [NOV_BY_CATEGORY, total]) == []


def test_whole_dollars_may_round_but_cents_must_match():
    assert verify.ungrounded("about $418", [NOV_BY_CATEGORY]) == []
    assert verify.ungrounded("$417.62", [NOV_BY_CATEGORY]) == ["$417.62"]


def test_payload():
    assert verify.check_payload([], retried=True)["status"] == "verified"
    assert verify.check_payload(["$1.00"], retried=True)["status"] == "unverified"
