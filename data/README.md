# Data

Everything in `samples/` and `truth/` is **synthetic**. It describes a made-up
grad student ("Alex Kim") in NYC from June to November 2026. No real person's
bank data is in this repo.

## Synthetic samples (committed)

Regenerate with `uv run scripts/generate_samples.py` (seed 4570 by default).

| File | Styled after | How money out is shown |
|---|---|---|
| `samples/chase_checking.csv` | Chase checking export | `Amount` is negative |
| `samples/amex_card.csv` | Amex card export | `Amount` is positive (payments and refunds are negative) |
| `samples/capone_card.csv` | Capital One card export | separate `Debit` / `Credit` columns, plus the bank's own `Category` |
| `samples/hard/boa_checking.csv` | Bank of America export | summary block above the header (header on line 7), `"1,234.56"` amounts |

Traps planted on purpose (the evals check for them):
- **Double counting:** card payments leave checking *and* show up as credits on the cards. They are transfers, not spending.
- **Price increase:** Spotify goes from $11.99 to $12.99 in September.
- **Trial conversion:** Adobe starts charging $22.99 in October.
- **Cancelled subscription:** Hulu stops after August and must not be listed as active.
- **Refund:** one Amazon return on 2026-10-07.
- **Category disagreement:** Capital One's own `Category` column is coarse ("Dining" for coffee and delivery).

## Ground truth (committed)

- `truth/canonical_transactions.csv`: every transaction with its true file, category and `is_spending` flag. This is the gold set for the schema mapper and the categorizer.
- `truth/ground_truth.json`: exact answers (spending by month and category, subscriptions, totals).
- `truth/eval_questions.jsonl`: silver Q&A for the agent. Fields: `input`, `files` to upload, `target`, `check` (how to grade), `difficulty`, `note`.

## Public datasets (not committed, see `scripts/fetch_public_data.py`)

| Dataset | Use | How to get it |
|---|---|---|
| Hugging Face `DoDataThings/us-bank-transaction-categories` | Gold labels to measure categorization accuracy | `uv run scripts/fetch_public_data.py hf` |
| IBM TabFormer synthetic credit card transactions | "Mystery format" card exports the agent has never seen | Manual download (https://ibm.box.com/v/tabformer-data), then `uv run scripts/fetch_public_data.py tabformer` |
| Berka / PKDD'99 Czech bank data | Real (anonymized) bank data in an unfamiliar format | https://relational.fel.cvut.cz/dataset/Financial |
| MoneyData (Mendeley Data) | Real (anonymized) transactions with debit/credit and balance | https://data.mendeley.com/datasets/dnxtg6n4rv/1 |

Check each dataset's license before you use it, and cite it in the main README.

**Never commit a real bank export.** `data/private/` is in `.gitignore` for your own testing.
