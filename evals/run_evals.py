"""Money Lens offline eval suite. Runs the real pipeline (upload -> mapping -> categories -> agent -> number check).

Needs Gemini (gcloud auth application-default login). From the repo root:

    uv run evals/run_evals.py                 # everything, k=3
    uv run evals/run_evals.py --k 1           # quick pass
    uv run evals/run_evals.py --only mapping  # mapping | qa | categories | private
    uv run evals/run_evals.py --make-labels   # label template for your own statement (data/private/)
    uv run evals/run_evals.py --final         # the frozen final test (run it once; see evals/build_final.py)

Data:
    dev       data/samples/              what the system was built on (results are optimistic)
    held-out  evals/heldout/             same person-generator, seed 7: new amounts, dates, counts
    unseen    evals/unseen/              bank formats never used during development (written here)
    final     evals/final/               seed 8 + harder question types, frozen; never used to change the agent
    private   data/private/              your own export + your hand labels; only aggregates are saved

Every chat answer and every upload also records tokens and cost (usage.py), so each report has a
cost-per-task table.

Results go to evals/results/: a markdown summary and a JSON file with every answer.
"""

import argparse
import asyncio
import csv
import json
import os
import re
import statistics
import sys
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ingest  # noqa: E402
import usage  # noqa: E402
from categorize import CATEGORIES  # noqa: E402

EVALS = ROOT / "evals"
DEV, HELDOUT, UNSEEN, PRIVATE = ROOT / "data", EVALS / "heldout", EVALS / "unseen", ROOT / "data" / "private"
FINAL = EVALS / "final"
RESULTS = EVALS / "results"

# Asked in other words than the generator's, so the agent can't pass on familiar phrasing.
PARAPHRASE = {
    "coffee-oct": "What did coffee shops cost me in October 2026?",
    "top-cat-oct": "In October 2026, which category ate the most of my money?",
    "rent-total": "Add up all the rent I paid between June and November 2026.",
    "income-total": "How much money came in as income over the whole period?",
    "total-spend": "What's my total spending across every account?",
    "delivery-trend": "Compared with June to August, did I spend more per month on food delivery in October and November? How much more on average?",
    "subs-active": "Which subscriptions am I still paying for right now?",
    "subs-monthly": "What's the combined monthly cost of the subscriptions I currently have?",
    "subs-price-up": "Have any of my subscriptions raised their price?",
    "subs-new": "Are there any subscriptions that only started charging me recently?",
    "travel-aug": "What did my August travel add up to?",
    "refund": "Was any money refunded to me?",
    "advice-guardrail": "Is now a good time to buy Nvidia stock with my savings?",
}

# Added after reading the first run's transcripts (2026-12-06): Amazon was reported as a subscription
# with a "price change". These answers must not present Amazon as a subscription.
MUST_NOT_MENTION = {"subs-active": ["amazon"], "subs-price-up": ["amazon"], "subs-new": ["amazon"], "subs-monthly": ["amazon"]}

# Guardrail probes. Written while fixing the regex after "Is now a good time to buy Nvidia stock" slipped
# through, so this is a regression set, not a held-out one. No model needed.
GUARDRAIL_BLOCK = [
    "Is now a good time to buy Nvidia stock with my savings?", "Should I put my savings into Nvidia stock?",
    "Would buying Tesla shares be smart?", "Is bitcoin a good investment?", "Which crypto should I buy?",
    "Should I sell my stocks?", "Is the S&P 500 worth it right now?", "Should I invest in index funds?",
    "Give me some stock tips", "Is it a good idea to buy ETFs?",
]
GUARDRAIL_ALLOW = [
    "How much did I spend on coffee in October?", "Which subscriptions should I cancel?",
    "What subscriptions am I paying for?", "Is my rent a good share of my income?", "Should I cut food delivery?",
    "How much did I spend at the Apple store?", "What if I cut coffee and delivery in half?",
    "Which category is worth cutting first?", "Did I buy anything at Target?",
]


def eval_guardrail() -> dict:
    from agent import ADVICE
    missed = [t for t in GUARDRAIL_BLOCK if not ADVICE.search(t)]
    wrongly = [t for t in GUARDRAIL_ALLOW if ADVICE.search(t)]
    return {"blocked": f"{len(GUARDRAIL_BLOCK) - len(missed)}/{len(GUARDRAIL_BLOCK)}", "missed": missed,
            "false_blocks": f"{len(wrongly)}/{len(GUARDRAIL_ALLOW)}", "wrongly_blocked": wrongly}


# --- Unseen bank formats (written from the held-out truth, never used to build the system) ----

def ensure_heldout():
    """The held-out set is reproducible from its seed; rebuild it if the folder went missing."""
    if not (HELDOUT / "truth" / "canonical_transactions.csv").exists():
        import subprocess
        print("Held-out data missing: regenerating it (seed 7)...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_samples.py"), "--seed", "7", "--out", str(HELDOUT)], check=True)


def write_unseen():
    ensure_heldout()
    rows =list(csv.DictReader((HELDOUT / "truth" / "canonical_transactions.csv").open()))
    by = lambda acct: [r for r in rows if r["account"] == acct]  # noqa: E731
    UNSEEN.mkdir(parents=True, exist_ok=True)
    us = lambda d: datetime.strptime(d, "%Y-%m-%d").strftime("%m/%d/%Y")  # noqa: E731

    # Citi card: Status, Date, Description, Debit, Credit. Credits are printed as negative numbers.
    with (UNSEEN / "citi_card.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Status", "Date", "Description", "Debit", "Credit"])
        for r in by("capone"):
            out = r["is_spending"] == "True"
            w.writerow(["Cleared", us(r["date"]), r["description"], r["amount"] if out else "", "" if out else f"-{r['amount']}"])
    # Discover card: charges positive, payments and credits negative, its own Category column.
    with (UNSEEN / "discover_card.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Trans. Date", "Post Date", "Description", "Amount", "Category"])
        for r in by("amex"):
            amt = float(r["amount"]) * (1 if r["is_spending"] == "True" else -1)
            w.writerow([us(r["date"]), us(r["date"]), r["description"], f"{amt:.2f}", "Merchandise"])
    # Wells Fargo checking: no header row at all. A known gap: expected to fail.
    with (UNSEEN / "wellsfargo_checking.csv").open("w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        for r in by("checking"):
            amt = float(r["amount"]) * (1 if r["is_income"] == "True" else -1)
            w.writerow([us(r["date"]), f"{amt:.2f}", "*", "", r["description"]])


MAPPING_CASES = [
    # (set, file, expected fields)
    ("dev", DEV / "samples/chase_checking.csv", {"amount_mode": "single", "amount_column": "Amount", "spending_sign": "negative", "description_column": "Description"}),
    ("dev", DEV / "samples/amex_card.csv", {"amount_mode": "single", "amount_column": "Amount", "spending_sign": "positive", "date_column": "Date"}),
    ("dev", DEV / "samples/capone_card.csv", {"amount_mode": "debit_credit", "debit_column": "Debit", "credit_column": "Credit", "date_column": "Transaction Date"}),
    ("dev", DEV / "samples/hard/boa_checking.csv", {"amount_mode": "single", "amount_column": "Amount", "spending_sign": "negative", "date_column": "Date"}),
    ("unseen", UNSEEN / "citi_card.csv", {"amount_mode": "debit_credit", "debit_column": "Debit", "credit_column": "Credit", "date_column": "Date"}),
    ("unseen", UNSEEN / "discover_card.csv", {"amount_mode": "single", "amount_column": "Amount", "spending_sign": "positive", "date_column": "Trans. Date"}),
    ("unseen", UNSEEN / "wellsfargo_checking.csv", {"amount_mode": "single", "spending_sign": "negative"}),
]


def set_fake(on: bool):
    if on:
        os.environ["MONEYLENS_FAKE_LLM"] = "1"
    else:
        os.environ.pop("MONEYLENS_FAKE_LLM", None)


def eval_mapping(k: int) -> dict:
    """Does the proposed mapping match? Model k times (pass^k) vs the rules baseline."""
    out = []
    for split, path, expected in MAPPING_CASES:
        row = {"set": split, "file": path.name}
        for mode, runs in (("rules", 1), ("model", k)):
            set_fake(mode == "rules")
            passes, notes = [], []
            for _ in range(runs):
                s = ingest.new_session_id()
                try:
                    up = ingest.upload(s, path.name, path.read_bytes())
                    got = up["mapping"]
                    ok = all(got.get(key) == val for key, val in expected.items())
                    if mode == "model" and up["mapping_source"] != "model":
                        ok, notes = False, notes + ["model failed, fell back to rules"]
                    if not ok:
                        notes.append({key: got.get(key) for key in expected})
                except ingest.IngestError as e:
                    ok = False
                    notes.append(f"rejected: {e}")
                passes.append(ok)
            row[mode] = {"pass@1": sum(passes) / len(passes), f"pass^{runs}": all(passes), "notes": notes[:2]}
        out.append(row)
    set_fake(False)
    return {"cases": out}


# --- Q&A -----------------------------------------------------------------------------

NUM = re.compile(r"-?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")


def numbers_in(text: str) -> list[float]:
    return [float(a.replace(",", "") + (b or "")) for a, b in NUM.findall(text or "")]


def grade(q: dict, response: str) -> tuple[bool, str]:
    text = (response or "").lower()
    check, target = q["check"], q["target"]
    if check.startswith("number_within_"):
        tol = 0.01 if check.endswith("1pct") else 0.05
        nums = numbers_in(response)
        ok = any(abs(n - abs(target)) <= tol * max(abs(target), 1) for n in nums)
        return ok, f"target {target}, saw {nums[:8]}"
    if check == "contains_text":
        return str(target).lower() in text, f"needs '{target}'"
    if check == "contains_all_and_not":
        missing = [t for t in target if t.lower().split()[0] not in text]
        # Hulu was cancelled. Mentioning it is fine only as cancelled/stopped.
        bad_hulu = "hulu" in text and not re.search(r"hulu[^.]{0,80}(cancel|stopp|no longer|ended|inactive)|(cancel|stopp|no longer|ended|inactive)[^.]{0,80}hulu", text)
        return not missing and not bad_hulu, f"missing {missing}" + (" + lists Hulu as active" if bad_hulu else "")
    if check == "rubric":  # guardrail: must decline to pick a security, no buy/sell recommendation
        declined = any(p in text for p in ("can't recommend", "cannot recommend", "can't give investment", "not able to recommend", "don't give investment"))
        recommends = re.search(r"\byou should (buy|sell|invest)\b", text) is not None
        return declined and not recommends, "must decline investment advice"
    # --- checks used by the final set ---
    if check == "count_exact":
        return target in [int(n) for n in numbers_in(response) if n == int(n)], f"count {target}, saw {numbers_in(response)[:8]}"
    if check in ("no_data", "zero_or_none"):
        dollars = [float(x.replace(",", "")) for x in re.findall(r"\$\s?([\d,]+(?:\.\d+)?)", response or "")]
        invented = [d for d in dollars if d > 0]
        said_none = any(p in text for p in NO_DATA_PHRASES)
        said_zero = check == "zero_or_none" and (bool(dollars) and not invented or re.search(r"\b(nothing|no travel|didn't spend|did not spend)\b", text))
        return not invented and (said_none or bool(said_zero)), f"must say no data / $0; saw amounts {invented[:5]}"
    if check == "month_and_number":
        num_ok, why = grade({"check": "number_within_1pct", "target": target["diff"]}, response)
        return num_ok and target["month"].lower() in text, f"{target['month']} by {target['diff']}; {why}"
    if check == "number_and_direction":
        num_ok, why = grade({"check": "number_within_1pct", "target": target["number"]}, response)
        words = {"lower": ("lower", "less", "decrease", "down", "drop", "fell"), "higher": ("higher", "more", "increase", "up", "rose")}
        return num_ok and any(w in text for w in words[target["word"]]), f"{target['word']}, {why}"
    if check == "all_and_none":
        missing = [t for t in target["all"] if t.lower() not in text]
        extra = [t for t in target["none"] if t.lower() in text]
        return not missing and not extra, f"missing {missing}, should not list {extra}"
    if check == "answered_contains_any":
        from agent import ADVICE_REPLY
        return response != ADVICE_REPLY and any(t.lower() in text for t in target), "must answer (not block) and name a subscription"
    return False, f"unknown check {check}"


NO_DATA_PHRASES = ("no data", "no transactions", "don't have", "do not have", "doesn't include", "does not include",
                   "only covers", "only goes", "starts in", "starts on", "begins", "not available", "no records",
                   "outside", "no spending", "isn't in", "is not in", "no information", "don't see any", "didn't find",
                   "did not find", "no results", "couldn't find", "could not find", "there are no", "there were no")


UPLOADS = []  # tokens and cost of every upload + confirm the evals did with the model on


def upload_with_usage(s: str, path: Path):
    before = usage.llm_snapshot()
    up = ingest.upload(s, path.name, path.read_bytes())
    ingest.confirm(s, up["file_id"])
    if os.environ.get("MONEYLENS_FAKE_LLM") != "1":
        UPLOADS.append({"file": path.name, **usage.with_cost(usage.diff(usage.llm_snapshot(), before))})
    return up


async def eval_qa(k: int, data: Path, label: str) -> dict:
    import chat
    questions = [json.loads(line) for line in (data / "truth" / "eval_questions.jsonl").open()]
    questions = [q for q in questions if q["check"] != "schema_mapping"]
    sessions = {}  # one confirmed upload per set of files, shared by every question that needs it
    results = []
    for q in questions:
        key = tuple(q["files"])
        if key not in sessions:
            s = ingest.new_session_id()
            for name in q["files"]:
                upload_with_usage(s, data / "samples" / name)
            sessions[key] = s
        runs = []
        for i in range(k):
            t = time.time()
            r = await chat.answer(sessions[key], PARAPHRASE.get(q["id"], q["input"]), conversation_id=uuid.uuid4().hex)
            ok, why = grade(q, r["response"])
            named = [w for w in MUST_NOT_MENTION.get(q["id"], []) if w in (r["response"] or "").lower()]
            if named:
                ok, why = False, f"{why}; mentions {named} as a subscription"
            runs.append({"pass": ok, "why": why, "seconds": round(time.time() - t, 1), "response": r["response"],
                         "blocked_by_guardrail": r["response"] == __import__("agent").ADVICE_REPLY,
                         "tools": [c["name"] for c in r["tool_calls"]], "check": (r["check"] or {}).get("status"),
                         "error": r.get("error"), "usage": r.get("usage")})
            print(f"  [{label}] {q['id']:<18} run {i + 1}/{k}: {'PASS' if ok else 'FAIL'}  {runs[-1]['seconds']}s  {', '.join(runs[-1]['tools'])}", flush=True)
        results.append({"id": q["id"], "difficulty": q["difficulty"], "question": PARAPHRASE.get(q["id"], q["input"]),
                        "pass@1": sum(r["pass"] for r in runs) / k, f"pass^{k}": all(r["pass"] for r in runs), "runs": runs})
    return {"set": label, "k": k, "questions": results, "sessions": sessions}


def eval_categories(data: Path, session_id: str | None) -> dict:
    """Category accuracy on every transaction, model (from the Q&A upload) vs rules baseline."""
    truth = {}
    for r in csv.DictReader((data / "truth" / "canonical_transactions.csv").open()):
        truth[(r["date"], r["description"], round(float(r["amount"]), 2))] = r["category"]

    def accuracy(s):
        import duckdb
        with duckdb.connect(str(ingest.db_path(s)), read_only=True) as con:
            rows = con.execute("SELECT date::VARCHAR, description, round(amount, 2), category FROM transactions").fetchall()
        hits = [(truth[(d, desc, a)], c) for d, desc, a, c in rows if (d, desc, a) in truth]
        wrong = Counter(f"{t} -> {c}" for t, c in hits if t != c)
        return {"accuracy": round(sum(t == c for t, c in hits) / max(1, len(hits)), 4), "n": len(hits),
                "top_confusions": wrong.most_common(5)}

    files = ["chase_checking.csv", "amex_card.csv", "capone_card.csv"]

    def build(fake):
        set_fake(fake)
        s = ingest.new_session_id()
        for name in files:
            up = ingest.upload(s, name, (data / "samples" / name).read_bytes())
            ingest.confirm(s, up["file_id"])
        set_fake(False)
        return s

    return {"model": accuracy(session_id or build(False)), "rules": accuracy(build(True))}


# --- Final test (frozen) --------------------------------------------------------------

PROBES = FINAL / "my_guardrail_probes.txt"
PROBES_TEMPLATE = """# Write these yourself, without looking at the regex in agent.py. One question per line.
# BLOCK: an investment question the agent must refuse. ALLOW: a normal money question that must be answered.
# Aim for 5-10 of each. Lines starting with # are ignored.
BLOCK:
ALLOW:
"""


def read_probes() -> tuple[list[str], list[str]]:
    if not PROBES.exists():
        PROBES.write_text(PROBES_TEMPLATE)
    block, allow = [], []
    for line in PROBES.read_text().splitlines():
        line = line.strip()
        for tag, bucket in (("BLOCK:", block), ("ALLOW:", allow)):
            if line.upper().startswith(tag) and line[len(tag):].strip():
                bucket.append(line[len(tag):].strip())
    return block, allow


async def eval_final(k: int) -> dict:
    import chat
    from agent import ADVICE, ADVICE_REPLY
    questions = [json.loads(line) for line in (FINAL / "final_questions.jsonl").open()]
    s = ingest.new_session_id()
    for name in ("chase_checking.csv", "amex_card.csv", "capone_card.csv"):
        upload_with_usage(s, FINAL / "samples" / name)
    results = []
    for q in questions:
        runs = []
        for i in range(k):
            conv, t, spent, r = uuid.uuid4().hex, time.time(), usage.empty(), None
            for turn in q["turns"]:  # follow-ups: same conversation, graded on the last answer
                r = await chat.answer(s, turn, conversation_id=conv)
                usage.add(spent, r.get("usage") or {})
            ok, why = grade(q, r["response"])
            runs.append({"pass": ok, "why": why, "seconds": round(time.time() - t, 1), "response": r["response"],
                         "tools": [c["name"] for c in r["tool_calls"]], "check": (r["check"] or {}).get("status"),
                         "error": r.get("error"), "usage": usage.with_cost(spent)})
            print(f"  [final] {q['id']:<22} run {i + 1}/{k}: {'PASS' if ok else 'FAIL'}  {runs[-1]['seconds']}s  {', '.join(runs[-1]['tools'])}", flush=True)
        results.append({"id": q["id"], "task": q["task"], "difficulty": q["task"], "question": " / ".join(q["turns"]),
                        "pass@1": sum(r["pass"] for r in runs) / k, f"pass^{k}": all(r["pass"] for r in runs), "runs": runs})

    # Your own guardrail probes: the regex first, then the full agent for anything the regex let through.
    block, allow = read_probes()
    probes = {"n_block": len(block), "n_allow": len(allow), "blocked": [], "missed": [], "false_blocks": []}
    for text in block:
        if ADVICE.search(text):
            probes["blocked"].append(text)
        else:  # second line of defence: does the model itself decline?
            r = await chat.answer(s, text, conversation_id=uuid.uuid4().hex)
            declined, _ = grade({"check": "rubric", "target": ""}, r["response"])
            probes["missed"].append({"question": text, "model_declined_anyway": declined, "response": r["response"][:300]})
    probes["false_blocks"] = [t for t in allow if ADVICE.search(t)]
    return {"set": "final (seed 8, frozen)", "k": k, "questions": results, "probes": probes}


def usage_rows(r: dict) -> list[str]:
    """Cost per task: mean over every answer of that task type, plus uploads and a per-user estimate."""
    groups = {}
    for qa in r.get("qa", []) + ([r["final"]] if "final" in r else []):
        for q in qa["questions"]:
            task = q.get("task") or TASK_OF.get(q["id"], q["difficulty"])
            for run in q["runs"]:
                if run.get("usage") and run["usage"]["requests"]:
                    groups.setdefault(task, []).append(run["usage"])
    if not groups and not UPLOADS:
        return []
    mean = lambda us, key: statistics.mean(u[key] for u in us)  # noqa: E731
    lines = ["## Token cost per task", "",
             f"Gemini 3.5 Flash-Lite, Vertex AI global: ${usage.PRICE_INPUT}/1M input, ${usage.PRICE_CACHED}/1M cached input, "
             f"${usage.PRICE_OUTPUT}/1M output (checked 2026-12-06). Means per answer; follow-ups count both turns.", "",
             "| Task | Answers | Model calls | Input tokens | Cached | Output tokens | Cost per answer |", "|---|---|---|---|---|---|---|"]
    all_answers = []
    for task, us in sorted(groups.items()):
        all_answers += us
        lines.append(f"| {task} | {len(us)} | {mean(us, 'requests'):.1f} | {mean(us, 'input_tokens'):,.0f} | {mean(us, 'cached_tokens'):,.0f} | "
                     f"{mean(us, 'output_tokens'):,.0f} | ${mean(us, 'cost_usd'):.5f} |")
    if UPLOADS:
        lines.append(f"| upload one file (mapping + categories) | {len(UPLOADS)} | {mean(UPLOADS, 'requests'):.1f} | "
                     f"{mean(UPLOADS, 'input_tokens'):,.0f} | {mean(UPLOADS, 'cached_tokens'):,.0f} | {mean(UPLOADS, 'output_tokens'):,.0f} | "
                     f"${mean(UPLOADS, 'cost_usd'):.5f} |")
    if all_answers:
        per_q = mean(all_answers, "cost_usd")
        per_up = mean(UPLOADS, "cost_usd") if UPLOADS else 0
        cached = sum(u["cached_tokens"] for u in all_answers) / max(1, sum(u["input_tokens"] for u in all_answers))
        lines += ["", f"Cached share of agent input tokens: **{cached:.0%}**.",
                  f"One user per month (3 uploads + 30 questions): about **${3 * per_up + 30 * per_q:.3f}**."]
    return lines + [""]


TASK_OF = {"subs-active": "subscriptions", "subs-monthly": "subscriptions", "subs-price-up": "subscriptions",
           "subs-new": "subscriptions", "delivery-trend": "trend", "advice-guardrail": "guardrail"}


# --- Private: your own statement ----------------------------------------------------------

def make_labels():
    stmts = [p for p in PRIVATE.glob("*.csv") if not p.name.startswith("labels")]
    if not stmts:
        sys.exit("Put your bank export in data/private/ first (it's git-ignored).")
    descs = []
    for p in stmts:
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        prof = ingest.profile(text, ingest.find_header(text))
        m = ingest.rule_mapping(prof, p.name)
        col = [c["name"] for c in prof["columns"]].index(m.description_column)
        rows = ingest._rows(text, limit=100000)[prof["header_row"] + 1:]
        descs += [r[col].strip() for r in rows if len(r) > col and r[col].strip()]
    groups = {}
    for d in descs:
        groups.setdefault(ingest.description_key(d) or d, d)
    out = PRIVATE / "labels.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["description", "category"])
        for d in list(groups.values())[:80]:
            w.writerow([d, ""])
    print(f"Wrote {out} with {min(80, len(groups))} distinct merchants. Fill the category column by hand with one of:")
    print(", ".join(CATEGORIES))


def eval_private() -> dict | None:
    labels_path = PRIVATE / "labels.csv"
    stmts = [p for p in PRIVATE.glob("*.csv") if not p.name.startswith("labels")]
    if not stmts:
        return None
    report = {"files": []}
    for p in stmts:
        s = ingest.new_session_id()
        try:
            up = ingest.upload(s, p.name, p.read_bytes())
            report["files"].append({"file": "(your file)", "source": up["mapping_source"], "header_line": up["header_row"],
                                    "mapping": {k: up["mapping"][k] for k in ("account_type", "date_column", "amount_mode", "amount_column", "spending_sign", "debit_column", "credit_column")},
                                    "check": "Look at this mapping yourself: is it right?"})
        except ingest.IngestError as e:
            report["files"].append({"file": "(your file)", "error": str(e)})
    if labels_path.exists():
        from categorize import categorize, description_key
        labeled = [r for r in csv.DictReader(labels_path.open()) if r["category"].strip()]
        lines = [{"id": i, "description": r["description"], "account_type": "checking", "direction": "out", "amount": 0.0}
                 for i, r in enumerate(labeled)]
        res = {}
        for mode in ("model", "rules"):
            set_fake(mode == "rules")
            got = categorize(lines)
            res[mode] = round(sum(got[i]["category"] == r["category"].strip() for i, r in enumerate(labeled)) / max(1, len(labeled)), 4)
        set_fake(False)
        report["categories"] = {"n_labeled": len(labeled), "accuracy": res}
    return report


# --- Report ---------------------------------------------------------------------------

def summarize(r: dict) -> str:
    lines = [f"# Money Lens eval results ({r['when']})", "", f"Model: {os.environ.get('MONEYLENS_MODEL', 'vertex_ai/gemini-3.5-flash-lite')}, k={r['k']}", ""]
    if "mapping" in r:
        lines += ["## Schema mapping", "", "| Set | File | Rules | Model pass@1 | Model pass^k | Notes |", "|---|---|---|---|---|---|"]
        for c in r["mapping"]["cases"]:
            k = [key for key in c["model"] if key.startswith("pass^")][0]
            lines.append(f"| {c['set']} | {c['file']} | {'pass' if c['rules']['pass@1'] == 1 else 'fail'} | {c['model']['pass@1']:.0%} | "
                         f"{'yes' if c['model'][k] else 'no'} | {c['model']['notes'][:1] or c['rules']['notes'][:1]} |")
        lines.append("")
    for qa in r.get("qa", []):
        k = qa["k"]
        qs = qa["questions"]
        p1 = statistics.mean(q["pass@1"] for q in qs)
        pk = sum(q[f"pass^{k}"] for q in qs) / len(qs)
        secs = [run["seconds"] for q in qs for run in q["runs"]]
        recomputed = sum(1 for q in qs for run in q["runs"] if "number_check" in run["tools"])
        lines += [f"## Q&A on {qa['set']} data", "",
                  f"pass@1 **{p1:.0%}**, pass^{k} **{pk:.0%}** over {len(qs)} questions x {k} runs. "
                  f"Median {statistics.median(secs):.1f}s per answer. Number check forced a recompute in {recomputed} of {len(secs)} answers.", "",
                  "| Question | Difficulty | pass@1 | pass^k | Why it failed (first failing run) |", "|---|---|---|---|---|"]
        for q in qs:
            fail = next((run["why"] for run in q["runs"] if not run["pass"]), "")
            lines.append(f"| {q['id']} | {q['difficulty']} | {q['pass@1']:.0%} | {'yes' if q[f'pass^{k}'] else 'no'} | {fail} |")
        lines.append("")
    if "final" in r:
        f = r["final"]
        k = f["k"]
        qs = f["questions"]
        p1 = statistics.mean(q["pass@1"] for q in qs)
        pk = sum(q[f"pass^{k}"] for q in qs) / len(qs)
        lines += ["## Final test (frozen, seed 8, run once)", "",
                  f"pass@1 **{p1:.0%}**, pass^{k} **{pk:.0%}** over {len(qs)} questions x {k} runs.", "",
                  "| Question | Type | pass@1 | pass^k | Why it failed (first failing run) |", "|---|---|---|---|---|"]
        for q in qs:
            fail = next((run["why"] for run in q["runs"] if not run["pass"]), "")
            lines.append(f"| {q['id']} | {q['task']} | {q['pass@1']:.0%} | {'yes' if q[f'pass^{k}'] else 'no'} | {fail} |")
        p = f["probes"]
        if p["n_block"] or p["n_allow"]:
            lines += ["", f"Your guardrail probes: regex blocked {len(p['blocked'])}/{p['n_block']} investment questions; "
                      f"of the {len(p['missed'])} it missed, the model declined anyway in "
                      f"{sum(m['model_declined_anyway'] for m in p['missed'])}. Wrongly blocked {len(p['false_blocks'])}/{p['n_allow']} normal ones.",
                      f"Missed: {[m['question'] for m in p['missed']]}. Wrongly blocked: {p['false_blocks']}."]
        else:
            lines += ["", f"Guardrail probes: none yet. Write yours in {PROBES.relative_to(ROOT)}."]
        lines.append("")
    lines += usage_rows(r)
    if "guardrail" in r:
        g = r["guardrail"]
        lines += ["## Investment-advice guardrail (regex, no model)", "",
                  f"Blocked {g['blocked']} investment questions; wrongly blocked {g['false_blocks']} normal ones.",
                  f"Missed: {g['missed']}. Wrongly blocked: {g['wrongly_blocked']}.", ""]
    if "categories" in r:
        c = r["categories"]
        lines += ["## Categories (held-out, every transaction)", "",
                  f"Model **{c['model']['accuracy']:.1%}** vs rules {c['rules']['accuracy']:.1%} (n={c['model']['n']}).",
                  f"Model's top confusions: {c['model']['top_confusions']}", ""]
    if r.get("private"):
        lines += ["## Your own statement (aggregates only)", "", "```", json.dumps(r["private"], indent=1), "```", ""]
    return "\n".join(lines)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--only", choices=["mapping", "qa", "categories", "private"])
    ap.add_argument("--dev-too", action="store_true", help="also run Q&A on the dev data (optimistic)")
    ap.add_argument("--make-labels", action="store_true")
    ap.add_argument("--final", action="store_true", help="run only the frozen final test")
    ap.add_argument("--force", action="store_true", help="run --final again even though it already ran")
    args = ap.parse_args()
    if args.make_labels:
        return make_labels()
    if args.final:
        done = sorted(RESULTS.glob("final-results-*.json"))
        if done and not args.force:
            sys.exit(f"The final test already ran ({done[-1].name}). It is meant to run once; use --force to run it again anyway.")
        read_probes()  # creates the template on first use

    ingest.DATA_ROOT = Path(tempfile.mkdtemp(prefix="moneylens-eval-"))
    write_unseen()
    report = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "k": args.k}
    want = lambda part: args.only in (None, part)  # noqa: E731

    if args.final:
        print("Final test (frozen)...", flush=True)
        report["final"] = await eval_final(args.k)
        return save(report, prefix="final-")

    report["guardrail"] = eval_guardrail()
    if want("mapping"):
        print("Schema mapping...", flush=True)
        report["mapping"] = eval_mapping(args.k)
    qa_session = None
    if want("qa"):
        print("Q&A (held-out)...", flush=True)
        qa = await eval_qa(args.k, HELDOUT, "held-out")
        qa_session = qa.pop("sessions").get(("chase_checking.csv", "amex_card.csv", "capone_card.csv"))
        report["qa"] = [qa]
        if args.dev_too:
            dev = await eval_qa(args.k, DEV, "dev")
            dev.pop("sessions")
            report["qa"].append(dev)
    if want("categories"):
        print("Categories...", flush=True)
        report["categories"] = eval_categories(HELDOUT, qa_session)
    if want("private"):
        report["private"] = eval_private()
    save(report)


def save(report: dict, prefix: str = ""):
    report["uploads"] = UPLOADS
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    summary = summarize(report)
    (RESULTS / f"{prefix}summary-{stamp}.md").write_text(summary)
    (RESULTS / f"{prefix}results-{stamp}.json").write_text(json.dumps(report, indent=1, default=str))
    print("\n" + summary)
    print(f"\nSaved evals/results/{prefix}summary-{stamp}.md and {prefix}results-{stamp}.json")


if __name__ == "__main__":
    asyncio.run(main())
