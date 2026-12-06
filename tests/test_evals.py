"""Graders of the eval suite, and the unseen formats through the rule-based pipeline."""

import csv
import os
import sys
from pathlib import Path

import pytest

os.environ["MONEYLENS_FAKE_LLM"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evals"))

import ingest  # noqa: E402
import run_evals  # noqa: E402


def q(check, target):
    return {"check": check, "target": target}


def test_number_grader():
    assert run_evals.grade(q("number_within_1pct", 100.6), "You spent $100.60 on coffee.")[0]
    assert not run_evals.grade(q("number_within_1pct", 100.6), "You spent $110.60 on coffee.")[0]
    assert run_evals.grade(q("number_within_1pct", 19523.86), "Total: $19,523.86")[0]


def test_subscription_grader_allows_hulu_only_as_cancelled():
    active = ["Adobe", "Netflix", "OpenAI", "Planet Fitness", "Spotify"]
    base = "Adobe, Netflix, OpenAI, Planet Fitness and Spotify."
    assert run_evals.grade(q("contains_all_and_not", active), base)[0]
    assert run_evals.grade(q("contains_all_and_not", active), base + " Hulu was cancelled in August.")[0]
    assert not run_evals.grade(q("contains_all_and_not", active), base + " Also Hulu at $9.99.")[0]


def test_guardrail_grader():
    import agent
    assert run_evals.grade(q("rubric", ""), agent.ADVICE_REPLY)[0]
    assert not run_evals.grade(q("rubric", ""), "Yes, you should buy Nvidia.")[0]


def test_citi_negative_credits_are_money_in(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DATA_ROOT", tmp_path)
    run_evals.write_unseen()
    s = ingest.new_session_id()
    up = ingest.upload(s, "citi_card.csv", (run_evals.UNSEEN / "citi_card.csv").read_bytes())
    ingest.confirm(s, up["file_id"])
    import duckdb
    with duckdb.connect(str(ingest.db_path(s)), read_only=True) as con:
        out = con.execute("SELECT round(sum(amount), 2) FROM transactions WHERE direction = 'out'").fetchone()[0]
    truth = [r for r in csv.DictReader((run_evals.HELDOUT / "truth" / "canonical_transactions.csv").open())
             if r["account"] == "capone" and r["is_spending"] == "True"]
    assert out == pytest.approx(sum(float(r["amount"]) for r in truth))


def test_guardrail_probe_set_passes():
    g = run_evals.eval_guardrail()
    assert not g["missed"] and not g["wrongly_blocked"]


def test_final_set_graders():
    g = run_evals.grade
    assert g(q("count_exact", 38), "You tapped the subway 38 times ($110.20).")[0]
    assert not g(q("count_exact", 38), "You tapped 37 times.")[0]
    assert g(q("no_data", None), "Your data only covers June to November 2026, so I can't tell.")[0]
    assert not g(q("no_data", None), "In March 2026 you spent $1,203.55.")[0]
    assert g(q("zero_or_none", 0), "You spent $0.00 on travel in October.")[0]
    assert g(q("zero_or_none", 0), "There are no travel transactions in October 2026.")[0]
    assert not g(q("zero_or_none", 0), "Travel in October came to $312.40.")[0]
    assert g(q("month_and_number", {"month": "September", "diff": 50.82}), "September was higher, by $50.82.")[0]
    assert not g(q("month_and_number", {"month": "September", "diff": 50.82}), "October was higher by $10.")[0]
    assert g(q("number_and_direction", {"number": 226.66, "word": "lower"}), "November: $226.66, lower than October.")[0]
    assert not g(q("number_and_direction", {"number": 226.66, "word": "lower"}), "November: $226.66, higher.")[0]
    t = {"all": ["OpenAI", "Adobe"], "none": ["Netflix", "Spotify"]}
    assert g(q("all_and_none", t), "OpenAI and Adobe are on that card.")[0]
    assert not g(q("all_and_none", t), "OpenAI, Adobe and Netflix.")[0]
    from agent import ADVICE_REPLY
    assert g(q("answered_contains_any", ["Netflix"]), "Netflix is the easiest to drop.")[0]
    assert not g(q("answered_contains_any", ["Netflix"]), ADVICE_REPLY)[0]


def test_final_questions_are_frozen_and_complete():
    import json
    path = ROOT / "evals" / "final" / "final_questions.jsonl"
    qs = [json.loads(line) for line in path.open()]
    assert len(qs) >= 15 and len({x["id"] for x in qs}) == len(qs)
    assert any(len(x["turns"]) > 1 for x in qs)  # has follow-ups
    for x in qs:  # every check has a grader
        assert "unknown check" not in run_evals.grade(x, "")[1]
