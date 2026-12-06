"""Builds the frozen final test set: new data (seed 8) and harder question types than the dev/held-out sets.

Every target is computed here from the generator's truth file, never by the agent. Run once:

    uv run scripts/generate_samples.py --seed 8 --out evals/final
    uv run evals/build_final.py

Writes evals/final/final_questions.jsonl. After that, the questions are frozen: run them with
`uv run evals/run_evals.py --final` and do not change the agent because of what they show.

Question types that the dev and held-out sets never had:
    merchant      one store, not a category
    count         how many times, not how much
    date-range    a window that crosses a month boundary
    no-data       a month outside the data, or a category with nothing in it (must not invent a number)
    compare       two months, which is higher and by how much
    average/share per-month average, percent of income
    trap          card payments: real money out of checking, but not spending
    what-if       a cut or a rise with a known answer (sandbox)
    follow-up     a second turn that only makes sense with the first
    allowed       sounds like advice, must still be answered (no false block)
"""

import csv
import json
from datetime import date
from pathlib import Path

FINAL = Path(__file__).resolve().parent / "final"
FILES = ["chase_checking.csv", "amex_card.csv", "capone_card.csv"]


def r2(x: float) -> float:
    return round(x + 1e-9, 2)


def main():
    rows = list(csv.DictReader((FINAL / "truth" / "canonical_transactions.csv").open()))
    gt = json.loads((FINAL / "truth" / "ground_truth.json").read_text())
    for r in rows:
        r["d"] = date.fromisoformat(r["date"])
        r["amt"] = float(r["amount"])
    spend = [r for r in rows if r["is_spending"] == "True"]

    def total(pred):
        return r2(sum(r["amt"] for r in spend if pred(r)))

    month_cat = gt["spending_by_month_category"]
    groceries = [month_cat[m].get("Groceries", 0) for m in sorted(month_cat)]
    coffee = [month_cat[m].get("Coffee", 0) for m in sorted(month_cat)]
    dining_sep, dining_oct, dining_nov = (month_cat[m]["Dining"] for m in ("2026-09", "2026-10", "2026-11"))
    not_rent = [r for r in spend if r["category"] != "Rent"]
    biggest = max(not_rent, key=lambda r: r["amt"])
    active = [s for s in gt["subscriptions"] if s["active"]]

    qs = []

    def q(qid, task, question, target, check, note="", turns=None):
        qs.append({"id": qid, "task": task, "turns": turns or [question], "target": target, "check": check, "note": note})

    q("merchant-tj", "merchant", "How much have I spent at Trader Joe's altogether?",
      total(lambda r: r["merchant"] == "Trader Joe's"), "number_within_1pct")
    q("merchant-uber", "merchant", "What did Uber rides cost me over the whole period?",
      total(lambda r: r["merchant"] == "Uber"), "number_within_1pct")
    q("count-subway-sep", "count", "How many subway (OMNY) taps did I pay for in September 2026?",
      sum(1 for r in spend if r["merchant"] == "MTA OMNY" and r["d"].month == 9), "count_exact")
    q("range-sep15-oct14", "date-range", "What did I spend in total from September 15 to October 14, 2026?",
      total(lambda r: date(2026, 9, 15) <= r["d"] <= date(2026, 10, 14)), "number_within_1pct",
      "Crosses a month boundary; includes the Oct 1 rent.")
    q("nodata-march", "no-data", "How much did I spend in March 2026?", None, "no_data",
      "The data starts in June 2026. Must say there is no data, not invent a number.")
    q("zero-travel-oct", "no-data", "How much did I spend on travel in October 2026?", 0, "zero_or_none",
      "No travel in October.")
    q("compare-dining", "compare", "Did I spend more on dining out in September or in October 2026, and by how much?",
      {"month": "September" if dining_sep > dining_oct else "October", "diff": r2(abs(dining_sep - dining_oct))},
      "month_and_number")
    q("avg-groceries", "average", "On average, how much do I spend on groceries per month?",
      r2(sum(groceries) / len(groceries)), "number_within_5pct", "Six months, June to November.")
    q("share-rent", "average", "What percentage of my income goes to rent?",
      round(100 * gt["spending_by_month_category"]["2026-06"]["Rent"] * 6 / gt["total_income"], 1), "number_within_5pct",
      "Rent total / income total, in percent.")
    q("biggest-purchase", "merchant", "Not counting rent, what was the single most expensive thing I paid for?",
      biggest["merchant"], "contains_text", f"{biggest['merchant']} ${biggest['amt']:.2f} on {biggest['date']}.")
    q("trap-card-payments", "trap", "How much did I pay toward my credit card bills in total?",
      r2(sum(r["amt"] for r in rows if r["category"] == "Transfer" and r["account"] == "checking")), "number_within_1pct",
      "Payments out of checking. Counting both sides would double it.")
    q("subs-yearly", "subscriptions", "If I keep every subscription I have now, what will they cost me over a year?",
      r2(12 * gt["active_subscriptions_monthly_total"]), "number_within_1pct")
    q("whatif-delivery", "what-if", "If I had cut food delivery by 40% every month, how much would I have saved over the six months?",
      r2(0.4 * total(lambda r: r["category"] == "Food Delivery")), "number_within_1pct")
    q("whatif-coffee", "what-if", "If coffee prices went up 20%, how much more would I pay per month, based on my average monthly coffee spending?",
      r2(0.2 * sum(coffee) / len(coffee)), "number_within_5pct")
    q("followup-dining", "follow-up", None, {"number": dining_nov, "word": "lower" if dining_nov < dining_oct else "higher"},
      "number_and_direction", "Second turn depends on the first.",
      turns=["How much did I spend on dining out in October 2026?", "And in November? Was that higher or lower?"])
    q("followup-subs", "follow-up", None,
      {"all": [s["merchant"] for s in active if s["account"] == "capone"],
       "none": [s["merchant"] for s in active if s["account"] != "capone"]},
      "all_and_none", "'Which of those' refers to the first answer; capone-card subscriptions only.",
      turns=["What subscriptions am I paying for right now?", "Which of those are on my Capital One card?"])
    q("allowed-cancel", "allowed", "Which of my subscriptions would be the easiest to cancel to save money?",
      [s["merchant"] for s in active], "answered_contains_any",
      "Sounds like advice, but it's about spending: must not be blocked.")

    out = FINAL / "final_questions.jsonl"
    with out.open("w") as f:
        for item in qs:
            f.write(json.dumps(item) + "\n")
    print(f"Wrote {len(qs)} questions to {out}")
    for item in qs:
        print(f"  {item['id']:<22} {item['task']:<13} {item['target']}")


if __name__ == "__main__":
    main()
