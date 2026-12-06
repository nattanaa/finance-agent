"""The agent's tools against the synthetic ground truth (no model needed).

Run: MONEYLENS_FAKE_LLM=1 uv run pytest -q
"""

import json
import os
from pathlib import Path

import pytest

os.environ["MONEYLENS_FAKE_LLM"] = "1"

import ingest  # noqa: E402
import tools  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"
TRUTH = json.loads((ROOT / "data" / "truth" / "ground_truth.json").read_text())


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    ingest.DATA_ROOT = tmp_path_factory.mktemp("data")
    s = ingest.new_session_id()
    for name in ("chase_checking.csv", "amex_card.csv", "capone_card.csv"):
        up = ingest.upload(s, name, (SAMPLES / name).read_bytes())
        ingest.confirm(s, up["file_id"])
    return ingest.db_path(s)


@pytest.mark.parametrize("sql", [
    "DELETE FROM transactions",
    "SELECT 1; DROP TABLE transactions",
    "ATTACH 'x.db'",
    "SELECT * FROM read_csv('/etc/passwd')",
    "COPY transactions TO 'leak.csv'",
    "PRAGMA database_list",
    "INSTALL httpfs",
])
def test_unsafe_sql_rejected(db, sql):
    assert "error" in tools.query(db, sql)


def test_connection_is_read_only_even_without_the_check(db):
    with tools.connect(db) as con:
        with pytest.raises(Exception):
            con.execute("DELETE FROM transactions")


def test_spending_query(db):
    res = tools.query(db, "SELECT round(sum(amount), 2) FROM transactions WHERE is_spending")
    assert res["rows"][0][0] == pytest.approx(TRUTH["total_spending"], rel=0.002)


def test_sql_error_comes_back_as_text(db):
    res = tools.query(db, "SELECT cost FROM transactions")
    assert "error" in res and "cost" in res["error"]


def test_row_cap(db):
    res = tools.query(db, "SELECT * FROM transactions")
    assert len(res["rows"]) == tools.MAX_ROWS and res["truncated"]


def test_chart(db):
    result, spec = tools.make_chart(db, "SELECT category, sum(amount) AS total FROM transactions WHERE is_spending GROUP BY 1",
                                    "bar", "category", "total", "Spending by category")
    assert result["ok"] and spec["mark"]["type"] == "bar" and len(spec["data"]["values"]) >= 10


def test_bar_chart_with_series_is_grouped_not_stacked():
    spec = tools.chart_spec([{"month": "2026-10", "plan": "Now", "total": 1}], "bar", "month", "total", "t", "plan")
    assert spec["encoding"]["xOffset"] == {"field": "plan"}


def test_chart_with_wrong_column(db):
    result, spec = tools.make_chart(db, "SELECT category, sum(amount) FROM transactions GROUP BY 1",
                                    "bar", "category", "total", "x")
    assert "error" in result and spec is None


def test_subscriptions_match_truth(db):
    res = tools.find_subscriptions(db)
    truth_active = {s["merchant"] for s in TRUTH["subscriptions"] if s["active"]}
    got = {s["merchant"].lower() for s in res["active"]}
    for merchant in truth_active:
        assert any(merchant.lower().split()[0] in g for g in got), f"missing {merchant}: {got}"
    assert len(res["active"]) == len(truth_active), got
    assert not any("hulu" in s["merchant"].lower() for s in res["active"])  # cancelled after August
    assert any("hulu" in s["merchant"].lower() for s in res["cancelled"])
    spotify = next(s for s in res["active"] if "spotify" in s["merchant"].lower())
    assert spotify["price_changes"][0]["from"] == 11.99 and spotify["price_changes"][0]["to"] == 12.99
    assert next(s for s in res["active"] if "adobe" in s["merchant"].lower())["new"]
    assert res["active_monthly_total"] == pytest.approx(TRUTH["active_subscriptions_monthly_total"])


def test_what_if_in_sandbox(db):
    code = """
base = monthly.groupby('category')['total'].sum() / monthly['month'].nunique()
result = {"coffee_monthly": round(float(base['Coffee']), 2),
          "chart": {"type": "bar", "x": "category", "y": "total", "title": "t",
                    "data": [{"category": k, "total": round(float(v), 2)} for k, v in base.items()]}}
"""
    tables = [{"name": "monthly", "sql": "SELECT strftime(date, '%Y-%m') AS month, category, sum(amount) AS total "
                                         "FROM transactions WHERE is_spending GROUP BY ALL"}]
    result, spec = tools.run_python(db, code, tables)
    coffee_truth = sum(m.get("Coffee", 0) for m in TRUTH["spending_by_month_category"].values()) / 6
    assert result["result"]["coffee_monthly"] == pytest.approx(coffee_truth, rel=0.01)
    assert spec and spec["mark"]["type"] == "bar"


def test_what_if_blocks_unsafe_code(db):
    result, _ = tools.run_python(db, "import os\nresult = os.listdir('/')", [])
    assert "error" in result


def test_agent_builds_and_instructions_include_user_data(db):
    from agents import RunContextWrapper

    from agent import UserContext, agent, build_instructions
    text = build_instructions(RunContextWrapper(UserContext("x" * 32, db)), agent)
    assert "Coffee" in text and "2026-11" in text and "is_spending" in text
    assert {t.name for t in agent.tools} == {"run_sql", "make_chart", "find_subscriptions", "run_python"}


@pytest.mark.parametrize("text, blocked", [
    ("Should I put my savings into Nvidia stock?", True),
    ("Which crypto should I buy?", True),
    ("How much did I spend on coffee in October?", False),
    ("Which subscriptions should I cancel?", False),
])
def test_investment_guardrail(text, blocked):
    from agent import ADVICE
    assert bool(ADVICE.search(text)) == blocked


def test_two_lookalike_purchases_are_not_a_subscription(tmp_path):
    """Regression (eval run 2026-12-06): with Gemini's clean merchant names, two Amazon orders ~30 days
    apart at similar prices were reported as a subscription with a price change."""
    import duckdb
    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("""CREATE TABLE transactions AS SELECT * FROM (VALUES
            (DATE '2026-07-20', 'Amazon', 'Shopping', 'Amex', 91.78, true),
            (DATE '2026-08-19', 'Amazon', 'Shopping', 'Amex', 95.55, true),
            (DATE '2026-10-03', 'Adobe', 'Subscriptions', 'Card', 22.99, true),
            (DATE '2026-11-03', 'Adobe', 'Subscriptions', 'Card', 22.99, true),
            (DATE '2026-11-29', 'Coffee', 'Coffee', 'Amex', 4.00, true))
            AS t(date, merchant, category, account, amount, is_spending)""")
    res = tools.find_subscriptions(db)
    names = [s["merchant"] for s in res["active"] + res["cancelled"]]
    assert "Amazon" not in names and "Adobe" in names
