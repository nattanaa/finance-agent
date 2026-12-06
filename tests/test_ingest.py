"""Smart Upload against the synthetic data's ground truth, using the rule-based fallback.

Run: MONEYLENS_FAKE_LLM=1 uv run pytest -q
These check the pipeline (header finding, sign handling, transfer exclusion), not the model.
"""

import json
import os
from pathlib import Path

import duckdb
import pytest

os.environ["MONEYLENS_FAKE_LLM"] = "1"

import ingest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"
TRUTH = json.loads((ROOT / "data" / "truth" / "ground_truth.json").read_text())


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DATA_ROOT", tmp_path)
    return ingest.new_session_id()


def load(session, *names):
    for name in names:
        up = ingest.upload(session, Path(name).name, (SAMPLES / name).read_bytes())
        ingest.confirm(session, up["file_id"])
    return duckdb.connect(str(ingest.db_path(session)), read_only=True)


def test_boa_header_found_below_summary_block():
    text = (SAMPLES / "hard" / "boa_checking.csv").read_text()
    assert ingest.find_header(text) == 6  # 0-based: line 7 of the file


@pytest.mark.parametrize("name, expected", [
    ("chase_checking.csv", {"amount_mode": "single", "amount_column": "Amount", "spending_sign": "negative",
                            "date_column": "Posting Date", "account_type": "checking"}),
    ("amex_card.csv", {"amount_mode": "single", "amount_column": "Amount", "spending_sign": "positive",
                       "account_type": "credit_card"}),
    ("capone_card.csv", {"amount_mode": "debit_credit", "debit_column": "Debit", "credit_column": "Credit",
                         "date_column": "Transaction Date", "account_type": "credit_card"}),
    ("hard/boa_checking.csv", {"amount_mode": "single", "amount_column": "Amount", "spending_sign": "negative",
                               "account_type": "checking"}),
])
def test_rule_mapping(session, name, expected):
    up = ingest.upload(session, Path(name).name, (SAMPLES / name).read_bytes())
    for key, value in expected.items():
        assert up["mapping"][key] == value, key


def test_total_spending_excludes_card_payments(session):
    con = load(session, "chase_checking.csv", "amex_card.csv", "capone_card.csv")
    total = con.execute("SELECT round(sum(amount), 2) FROM transactions WHERE is_spending").fetchone()[0]
    assert total == pytest.approx(TRUTH["total_spending"], rel=0.002)


def test_income_and_rent(session):
    con = load(session, "chase_checking.csv")
    income = con.execute("SELECT sum(amount) FROM transactions WHERE is_income").fetchone()[0]
    rent = con.execute("SELECT sum(amount) FROM transactions WHERE is_spending AND category = 'Rent'").fetchone()[0]
    assert income == pytest.approx(TRUTH["total_income"])
    assert rent == pytest.approx(sum(m.get("Rent", 0) for m in TRUTH["spending_by_month_category"].values()))


def test_boa_hard_matches_chase(session):
    """The same checking account in BoA's awkward format must give the same spending."""
    con = load(session, "hard/boa_checking.csv")
    boa = con.execute("SELECT round(sum(amount), 2) FROM transactions WHERE direction = 'out'").fetchone()[0]
    with duckdb.connect() as raw:
        chase = raw.execute(f"SELECT round(-sum(Amount), 2) FROM read_csv('{SAMPLES / 'chase_checking.csv'}') WHERE Amount < 0").fetchone()[0]
    assert boa == pytest.approx(chase)


def test_refund_is_not_spending(session):
    con = load(session, "amex_card.csv")
    row = con.execute("SELECT is_spending, is_refund, amount FROM transactions WHERE description LIKE '%RETURN%'").fetchone()
    assert row == (False, True, 34.99)


def test_coffee_october(session):
    con = load(session, "amex_card.csv")
    coffee = con.execute("""SELECT round(sum(amount), 2) FROM transactions
                            WHERE is_spending AND category = 'Coffee' AND date >= '2026-10-01' AND date < '2026-11-01'""").fetchone()[0]
    assert coffee == pytest.approx(TRUTH["spending_by_month_category"]["2026-10"]["Coffee"])


def test_bad_session_id_rejected():
    with pytest.raises(ingest.IngestError):
        ingest.session_dir("../../etc")


def test_same_file_twice_rejected(session):
    content = (SAMPLES / "amex_card.csv").read_bytes()
    ingest.upload(session, "amex_card.csv", content)
    with pytest.raises(ingest.IngestError):
        ingest.upload(session, "amex_copy.csv", content)


def test_non_csv_rejected(session):
    with pytest.raises(ingest.IngestError):
        ingest.upload(session, "statement.pdf", b"%PDF-1.4")


def test_reopen_and_live_preview(tmp_path, monkeypatch):
    """A confirmed file can be reopened, and an edited mapping previews without saving anything."""
    monkeypatch.setattr(ingest, "DATA_ROOT", tmp_path)
    s = ingest.new_session_id()
    up = ingest.upload(s, "amex_card.csv", (SAMPLES / "amex_card.csv").read_bytes())
    assert up["totals"]["out_rows"] > up["totals"]["in_rows"] > 0      # charges out, payments and a refund in
    assert any(r["direction"] == "in" for r in up["preview"])          # preview shows money in, not just the first rows
    ingest.confirm(s, up["file_id"])
    again = ingest.file_detail(s, up["file_id"])
    assert again["status"] == "confirmed" and again["mapping"] == up["mapping"]
    flipped = ingest.file_detail(s, up["file_id"], {**up["mapping"], "spending_sign": "negative"})
    assert flipped["totals"]["in_total"] == up["totals"]["out_total"]  # a wrong sign shows up in the totals
    assert ingest.file_detail(s, up["file_id"])["mapping"]["spending_sign"] == "positive"  # nothing was saved
    with pytest.raises(ingest.IngestError):
        ingest.file_detail(s, up["file_id"], {**up["mapping"], "account_type": "savings"})


def test_confirm_marks_edited_only_when_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DATA_ROOT", tmp_path)
    s = ingest.new_session_id()
    up = ingest.upload(s, "amex_card.csv", (SAMPLES / "amex_card.csv").read_bytes())
    form = {k: v for k, v in up["mapping"].items() if k != "note"}   # what the page sends
    ingest.confirm(s, up["file_id"], form)
    assert ingest.file_detail(s, up["file_id"])["mapping_edited"] is False
    ingest.confirm(s, up["file_id"], {**form, "account_name": "My Amex"})
    assert ingest.file_detail(s, up["file_id"])["mapping_edited"] is True
