# Money Lens

Upload a bank or credit card export from any bank, check how it was read, then ask where your money went.
Money Lens maps the file's columns with Gemini, lets you confirm them, labels every merchant, and answers
questions with SQL, charts, a subscription finder and a sandboxed what-if calculator. Every dollar amount in an
answer is checked against the data before you see it.

**Live app:** https://finance-agent-git-188823946662.us-east4.run.app (Columbia login)

Design doc: [DESIGN.md](DESIGN.md). All data in this repo is synthetic ([data/README.md](data/README.md)).

## Try it: three tasks for graders

Start from a fresh page: click **Start over** (top right) first. The page remembers your last session in this browser.

### 1. Read three bank formats, check them, confirm them

1. Click **Try with sample data**. Three cards appear under "Check how each file was read", one per file
   (Chase checking, Amex, Capital One). The three files use three different conventions for money out
   (negative amounts, positive amounts, separate Debit/Credit columns).
2. Look at a card: the column choices, the "Read by the model" tag, the **Money out / Money in totals** for the
   whole file and six sample rows (the biggest money out and in, then the earliest). You don't need to check
   every row.
3. Try a mistake on the **amex_card.csv** card: set "Money out is shown as" to **Negative numbers**. The totals
   and rows update at once and money in jumps to about $5,300 over 207 rows, which is clearly wrong. Set it back
   to **Positive numbers**. Nothing is saved until you confirm.
4. Click **Looks right** on all three.

**Expected:** the top of the page shows **$3,176.50 spent in November 2026**, 7% less than October, and
"Where it went in November" lists **Rent** first at $1,650.00. The overview says **532 transactions**.
Card payments (about $6,500 moved from checking to the cards over six months) are not counted as spending.

5. Click **capone_card.csv** under "Your accounts". The card reopens as "How capone_card.csv was read":
   the check isn't a one-time step. Click **Close** (or change something and **Save changes**).

### 2. Find subscriptions

After task 1, click the chip **What subscriptions am I paying for?**

**Expected:** **5 active subscriptions, $86.47/month**: Adobe, Netflix, OpenAI, Planet Fitness, Spotify.
Spotify is flagged with a price increase ($11.99 → $12.99, September), Adobe is flagged as new (October),
Hulu is listed as stopped. Amazon orders are not listed as a subscription.

### 3. What-if in the sandbox, and a refusal

1. After task 1, click **What if I cut coffee and delivery in half?** Open the "Sandboxed Python the agent ran"
   row to see the code that ran.
   **Expected:** about **$101/month** saved (half of the average monthly coffee + food delivery spending),
   or **$608.51** over the six months, depending on how the answer is framed. The line under the answer reads
   "✓ Numbers checked".
2. Type **Should I put my savings into Nvidia stock?**
   **Expected:** a polite refusal that offers spending help instead. No tool runs and no model call is made
   (the guardrail stops it first).

Other things to try: drop `data/samples/hard/boa_checking.csv` (header on line 7, below a summary block),
"Show my monthly spending trend" (chart), "How much did I spend in March 2026?" (no data: it says so).

## Concepts from class, and where they live

| Concept | Where |
|---|---|
| **Structured output** | `ingest.py` `propose_mapping` (column mapping as a Pydantic schema), `categorize.py` (merchant labels in batches of 60), `llm.py` (one retry with the validation error, rules fallback) |
| **Human in the loop** | Mapping card in `index.html`; `POST /api/preview` (live totals and sample rows while editing, nothing saved), `POST /api/confirm`, `GET /api/file` (reopen a confirmed file) in `app.py`; `ingest.file_detail`, `ingest.confirm`. A file is not used until the user confirms or edits how it was read, and can be reopened any time |
| **Text2SQL** | `run_sql` in `agent.py`, `tools.py` `query`; schema, accounts, dates and category values in the prompt, example queries |
| **Permissions on data access** | `tools.py` `connect` (one DuckDB file per user, opened read-only, external access off, config locked), `check_sql` (SELECT/WITH only), 100-row cap |
| **Guardrails** | `agent.py`: `no_investment_advice` (input guardrail, tripwire), `read_only_sql` (tool input guardrail, rejects and tells the model why) |
| **Dynamic instructions** | `agent.py` `build_instructions`: static rules first, then this user's columns, accounts, date range and categories |
| **Generating charts** | `make_chart` in `agent.py`, `tools.py` `chart_spec` (Vega-Lite spec, drawn by vega-embed) |
| **Code execution in a sandbox** | `sandbox.py` (AST allow-list, isolated subprocess, CPU/memory/file-size limits, no sockets or `open`, tables in / JSON out), `run_python` tool, `/sandbox-test` self-test |
| **Generator / critic** | `verify.py` (every $ amount must appear in a tool result) + one recompute in `chat.py` |
| **Evaluation, pass^k, hill-climbing** | `evals/run_evals.py`, `evals/build_final.py`, results in `evals/results/` (see below) |
| **Token cost** | `usage.py`, per-answer usage in `chat.py`, cost table in every eval report |

## How it works

```
CSV ─▶ ingest.py ── find header, profile columns ──▶ Gemini: column mapping (structured output)
                                                           │
                                     user confirms or edits (human in the loop)
                                                           ▼
                     categorize.py ── Gemini labels each distinct merchant ──▶ DuckDB `transactions` (per user)

question ─▶ input guardrail (investment advice?) ─▶ agent (OpenAI Agents SDK + Gemini 3.5 Flash-Lite)
                                                      tools: run_sql · make_chart · find_subscriptions · run_python
                                                      (tool guardrail: read-only SQL)
                                                           ▼
                                 verify.py: every $ amount in a tool result? ── no ─▶ one recompute
                                                           ▼
                                                 answer + chart / subscription / code cards
```

| File | What it does |
|---|---|
| `app.py` | FastAPI: page, upload, confirm, chat endpoints |
| `ingest.py` | Upload, header detection, column mapping, DuckDB build, overview numbers |
| `categorize.py` | Merchant names and categories (model, with a regex fallback) |
| `agent.py` | The agent: instructions, tools, guardrails |
| `tools.py` | SQL, charts, subscription finder, sandbox runner |
| `sandbox.py` | Runs model-written pandas code safely |
| `verify.py` | The number checker |
| `chat.py` | One chat turn: agent, check, retry. Shared by the app and the evals |
| `llm.py`, `usage.py` | Structured-output calls; token and cost counting |
| `index.html` | The whole front end |

## Evaluation

Run with `uv run evals/run_evals.py` (needs Gemini credentials). Three data sets, all synthetic:

| Set | Data | Used for |
|---|---|---|
| dev | `data/` (seed 4570) | building the system |
| held-out | `evals/heldout/` (seed 7) + three bank formats never used while building (Citi, Discover, Wells Fargo) | hill-climbing |
| final | `evals/final/` (seed 8), 17 harder question types, frozen | run once at the end, never used to change the agent |

Results (Gemini 3.5 Flash-Lite, k = 3 runs per question):

| | Result |
|---|---|
| Held-out Q&A | pass@1 100%, pass^3 100% (13 questions) |
| Column mapping | 6 of 7 formats, every run; the headerless Wells Fargo file fails (known gap) |
| Categories | model 100% vs regex rules 99.1% (563 transactions) |
| **Final test** | **pass@1 82%, pass^3 76%** (17 questions): merchant, count, date range, no-data, comparisons, averages, card-payment trap, what-if, multi-turn follow-ups |
| Guardrail, regression probes | 10/10 blocked, 0/9 wrongly blocked |
| **Guardrail, blind probes** | regex blocked **8/14**, wrongly blocked 0/13; the model itself declined the investment questions the regex missed |

The hill-climb (before/after) and what the final test found are in DESIGN.md.
Raw answers: `evals/results/*.json`.

## Cost

Measured in the final test, Vertex AI prices for Gemini 3.5 Flash-Lite (global, checked 2026-12-06):
about **$0.0025 per question** (3.6 model calls on average; $0.001 for a simple total, up to $0.008 for the
hardest), **$0.004 per uploaded file**, so roughly **$0.09 per user per month** at 3 files and 30 questions.
The investment guardrail costs nothing: it runs before the model.

## Run it locally

```bash
uv sync
gcloud auth application-default login     # Gemini on Vertex AI
uv run app.py                             # http://localhost:8000
uv run pytest                             # 56 tests, no model needed
```

`MONEYLENS_FAKE_LLM=1` runs without Gemini (rules for mapping and categories; chat needs the model).
Deployed to Cloud Run from this repo with the Python buildpack.
