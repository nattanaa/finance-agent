"""Smart Upload: any bank CSV -> one clean `transactions` table per user.

1. find_header()     Banks put summary lines above the real header (BoA). Find where the table starts.
2. profile()         Describe each column: samples, how many values are numbers, dates, negative.
3. propose_mapping() The model maps columns to our schema (structured output). Rules are the fallback.
4. The user confirms or fixes the mapping (human in the loop) -> apply_mapping().
5. rebuild()         Union every confirmed file, label merchants and categories, flag spending.

Each user (session) gets a folder with its own DuckDB file. The agent later opens it read-only.
"""

import csv
import hashlib
import io
import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, Field, ValidationError

from categorize import categorize, description_key
from llm import LLMUnavailable, llm_json

DATA_ROOT = Path("/tmp/moneylens")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DATE_FORMATS = ["%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y", "%b %d, %Y"]
SESSION_RE = re.compile(r"^[0-9a-f]{32}$")


class IngestError(Exception):
    """A problem the user can fix (wrong file type, unreadable CSV). The message is shown to them."""


# --- Sessions -----------------------------------------------------------------------

def new_session_id() -> str:
    return uuid.uuid4().hex


def session_dir(session_id: str) -> Path:
    # The id becomes a folder name: only accept ids we could have issued.
    if not SESSION_RE.match(session_id or ""):
        raise IngestError("Unknown session. Reload the page.")
    d = DATA_ROOT / session_id
    (d / "raw").mkdir(parents=True, exist_ok=True)
    return d


def db_path(session_id: str) -> Path:
    return session_dir(session_id) / "money.duckdb"


def _files_meta(session_id: str) -> dict:
    p = session_dir(session_id) / "files.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _save_files_meta(session_id: str, meta: dict) -> None:
    (session_dir(session_id) / "files.json").write_text(json.dumps(meta, indent=2))


def list_files(session_id: str) -> list[dict]:
    return [{"file_id": k, **{f: v[f] for f in ("filename", "status", "rows")}} for k, v in _files_meta(session_id).items()]


# --- 1. Find the header -------------------------------------------------------------

def _rows(text: str, limit: int = 400) -> list[list[str]]:
    reader = csv.reader(io.StringIO(text))
    return [row for _, row in zip(range(limit), reader)]


def find_header(text: str) -> int:
    """Index of the header line: the first line with the table's width whose cells are all text."""
    rows = _rows(text)
    widths = [len(r) for r in rows if any(c.strip() for c in r)]
    if not widths:
        raise IngestError("The file is empty.")
    tail = widths[len(widths) // 3:]  # the body of the table dominates the bottom of the file
    width = max(set(tail), key=tail.count)
    for i, row in enumerate(rows):
        cells = [c.strip() for c in row]
        if len(row) == width and sum(bool(c) for c in cells) >= 2 and not any(_looks_numeric(c) or _parse_date(c) for c in cells if c):
            return i
    raise IngestError("Couldn't find a header row. Is this a transactions CSV?")


# --- 2. Profile -----------------------------------------------------------------------

def _looks_numeric(s: str) -> bool:
    return _to_number(s) is not None


def _to_number(s: str) -> float | None:
    t = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def _parse_date(s: str) -> str | None:
    for fmt in DATE_FORMATS:
        try:
            datetime.strptime(s.strip(), fmt)
            return fmt
        except ValueError:
            continue
    return None


def profile(text: str, header_row: int) -> dict:
    rows = _rows(text, limit=header_row + 2000)
    header = [h.strip() for h in rows[header_row]]
    body = [r for r in rows[header_row + 1:] if len(r) == len(header) and any(c.strip() for c in r)]
    cols = []
    for j, name in enumerate(header):
        values = [r[j].strip() for r in body if r[j].strip()]
        nums = [v for v in (_to_number(x) for x in values) if v is not None]
        date_fmts = {_parse_date(x) for x in values[:50]} - {None}
        cols.append({
            "name": name,
            "samples": list(dict.fromkeys(values))[:5],
            "filled_pct": round(100 * len(values) / max(1, len(body))),
            "numeric_pct": round(100 * len(nums) / max(1, len(values))),
            "negative_pct": round(100 * sum(v < 0 for v in nums) / max(1, len(nums))),
            "date_format": next(iter(date_fmts)) if len(date_fmts) == 1 else None,
        })
    return {"header_row": header_row, "rows": len(body), "columns": cols}


# --- 3. Propose a mapping -------------------------------------------------------------

class ColumnMapping(BaseModel):
    account_name: str = Field(description="Short label for this account, e.g. 'Chase checking' or 'Amex card'")
    account_type: Literal["checking", "credit_card"]
    date_column: str
    description_column: str
    amount_mode: Literal["single", "debit_credit"] = Field(
        description="'single': one signed amount column. 'debit_credit': separate money-out and money-in columns.")
    amount_column: str | None = None
    spending_sign: Literal["negative", "positive"] | None = Field(
        None, description="For 'single': is money OUT shown as negative or positive numbers?")
    debit_column: str | None = Field(None, description="For 'debit_credit': the money-out column")
    credit_column: str | None = Field(None, description="For 'debit_credit': the money-in column")
    note: str = Field("", description="One sentence for the user about anything unusual in this file")


MAPPING_PROMPT = """You map a bank or credit card CSV export to a standard schema.
Here is a profile of the file "{filename}" (header found on line {line}): column names, sample values,
how many values are numbers, how many numbers are negative, and the detected date format.

{profile}

Decide which column is the transaction date (prefer the transaction date over the posting date), which is the
description, and how money is shown. Card exports often show charges as positive numbers and payments as negative.
Checking exports usually show money out as negative. Some exports have separate debit and credit columns.
Ignore balance, category, card number and type columns. Use the exact column names from the profile."""


def propose_mapping(prof: dict, filename: str) -> tuple[ColumnMapping, str]:
    """Return (mapping, source) where source is 'model' or 'rules'."""
    names = {c["name"] for c in prof["columns"]}
    try:
        m = llm_json(MAPPING_PROMPT.format(filename=filename, line=prof["header_row"] + 1,
                                           profile=json.dumps(prof["columns"], indent=1)), ColumnMapping)
        problems = validate_mapping(m, names)
        if not problems:
            return m, "model"
    except LLMUnavailable:
        pass
    return rule_mapping(prof, filename), "rules"


def validate_mapping(m: ColumnMapping, names: set[str]) -> list[str]:
    used = [m.date_column, m.description_column] + (
        [m.amount_column] if m.amount_mode == "single" else [m.debit_column, m.credit_column])
    problems = [f"Column '{c}' is not in the file." for c in used if c not in names]
    if m.amount_mode == "single" and not m.spending_sign:
        problems.append("Say whether money out is negative or positive.")
    return problems


def rule_mapping(prof: dict, filename: str) -> ColumnMapping:
    """Header-name heuristics. Good enough for common banks; the baseline the model must beat."""
    cols = prof["columns"]
    by = lambda pred: [c for c in cols if pred(c["name"].lower())]  # noqa: E731
    dates = [c for c in cols if c["date_format"]]
    date = next((c for c in dates if "trans" in c["name"].lower()), dates[0] if dates else cols[0])
    desc = (by(lambda n: "desc" in n) or by(lambda n: any(k in n for k in ("payee", "merchant", "name", "memo"))) or cols[1:2])[0]
    debit, credit = by(lambda n: n.startswith("debit")), by(lambda n: n.startswith("credit"))
    lower = " ".join(c["name"].lower() for c in cols)
    has_balance = "bal" in lower
    is_card = any(k in lower for k in ("card", "posted date")) and not has_balance
    if debit and credit:
        return ColumnMapping(account_name=_name_from(filename, is_card), account_type="credit_card" if is_card else "checking",
                             date_column=date["name"], description_column=desc["name"], amount_mode="debit_credit",
                             debit_column=debit[0]["name"], credit_column=credit[0]["name"])
    amount = (by(lambda n: "amount" in n or n.endswith("amt") or "amt." in n) or [c for c in cols if c["numeric_pct"] > 90])[0]
    mostly_negative = amount["negative_pct"] > 50
    return ColumnMapping(account_name=_name_from(filename, is_card or not mostly_negative),
                         account_type="checking" if mostly_negative or has_balance else "credit_card",
                         date_column=date["name"], description_column=desc["name"], amount_mode="single",
                         amount_column=amount["name"], spending_sign="negative" if mostly_negative else "positive")


def _name_from(filename: str, is_card: bool) -> str:
    stem = re.sub(r"[_\-]+", " ", Path(filename).stem).strip().title()
    return stem or ("Card" if is_card else "Checking")


# --- Upload / confirm ------------------------------------------------------------------

def upload(session_id: str, filename: str, content: bytes) -> dict:
    """Store the raw file and propose a mapping. Nothing is added to the user's data until confirm()."""
    if not filename.lower().endswith(".csv"):
        raise IngestError("Upload a .csv file exported from your bank.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise IngestError("That file is over 5 MB. Export a shorter date range.")
    digest = hashlib.sha256(content).hexdigest()
    same = next((f for f in _files_meta(session_id).values() if f.get("sha256") == digest), None)
    if same:
        # Same bytes twice would count every transaction twice.
        raise IngestError(f"This file is already added as {same['filename']}.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    header_row = find_header(text)
    prof = profile(text, header_row)
    if prof["rows"] == 0:
        raise IngestError("No transactions found under the header row.")
    mapping, source = propose_mapping(prof, filename)

    file_id = uuid.uuid4().hex[:8]
    d = session_dir(session_id)
    (d / "raw" / f"{file_id}.csv").write_text(text)
    meta = _files_meta(session_id)
    meta[file_id] = {"filename": Path(filename).name, "sha256": digest, "status": "pending", "rows": prof["rows"],
                     "header_row": header_row, "profile": prof, "mapping": mapping.model_dump(), "mapping_source": source}
    _save_files_meta(session_id, meta)
    return file_detail(session_id, file_id)


def preview(session_id: str, file_id: str, mapping: ColumnMapping, n: int = 6) -> list[dict]:
    """A few rows as they would be stored, picked to be worth checking: the biggest money out, the biggest
    money in, and the first rows by date. Shown in date order."""
    with duckdb.connect() as con:
        rows = con.execute(_mapped_sql(session_id, file_id, mapping) + " ORDER BY date").fetchall()
    outs = sorted((r for r in rows if r[3] == "out"), key=lambda r: -r[2])
    ins = sorted((r for r in rows if r[3] == "in"), key=lambda r: -r[2])
    picked = []
    for r in outs[:2] + ins[:2] + rows:  # rows: fill the rest with the earliest ones
        if r not in picked:
            picked.append(r)
        if len(picked) == n:
            break
    picked.sort(key=lambda r: (r[0], -r[2]))
    return [{"date": str(r[0]), "description": r[1], "amount": r[2], "direction": r[3]} for r in picked]


def preview_totals(session_id: str, file_id: str, mapping: ColumnMapping) -> dict:
    """Money in and out over the whole file: the quickest way to spot a flipped sign."""
    with duckdb.connect() as con:
        out_n, out_sum, in_n, in_sum, first, last = con.execute(f"""
            SELECT count(*) FILTER (WHERE direction = 'out'), round(coalesce(sum(amount) FILTER (WHERE direction = 'out'), 0), 2),
                   count(*) FILTER (WHERE direction = 'in'), round(coalesce(sum(amount) FILTER (WHERE direction = 'in'), 0), 2),
                   min(date)::VARCHAR, max(date)::VARCHAR
            FROM ({_mapped_sql(session_id, file_id, mapping)})""").fetchone()
    return {"out_rows": out_n, "out_total": out_sum, "in_rows": in_n, "in_total": in_sum, "first_date": first, "last_date": last}


def file_detail(session_id: str, file_id: str, mapping: dict | None = None) -> dict:
    """Everything the mapping card shows, for the stored mapping or for one the user is editing.
    Used after upload, when reopening a confirmed file, and to refresh the preview as fields change."""
    meta = _files_meta(session_id)
    if file_id not in meta:
        raise IngestError("Unknown file. Upload it again.")
    f = meta[file_id]
    try:
        m = ColumnMapping.model_validate(mapping or f["mapping"])
    except ValidationError as e:
        raise IngestError("That combination of fields isn't valid: " + "; ".join(x["msg"] for x in e.errors())) from e
    problems = validate_mapping(m, {c["name"] for c in f["profile"]["columns"]})
    if problems:
        raise IngestError(" ".join(problems))
    return {"file_id": file_id, "filename": f["filename"], "status": f["status"], "header_row": f["header_row"] + 1,
            "rows": f["rows"], "columns": [c["name"] for c in f["profile"]["columns"]],
            "mapping": m.model_dump(), "mapping_source": f["mapping_source"], "mapping_edited": f.get("mapping_edited", False),
            "preview": preview(session_id, file_id, m), "totals": preview_totals(session_id, file_id, m)}


def confirm(session_id: str, file_id: str, mapping: dict | None = None) -> dict:
    """The user accepted (or edited) the mapping. Validate it, then rebuild the user's database."""
    meta = _files_meta(session_id)
    if file_id not in meta:
        raise IngestError("Unknown file. Upload it again.")
    saved = meta[file_id]["mapping"]
    try:
        # Fields the form doesn't send (the model's note) keep their saved value.
        m = ColumnMapping.model_validate({**saved, **(mapping or {})})
    except ValidationError as e:
        raise IngestError("That combination of fields isn't valid: " + "; ".join(x["msg"] for x in e.errors())) from e
    problems = validate_mapping(m, {c["name"] for c in meta[file_id]["profile"]["columns"]})
    if problems:
        raise IngestError(" ".join(problems))
    # "Edited" means different from what the model (or rules) first proposed, ignoring the note.
    proposed = ColumnMapping.model_validate(meta[file_id].get("proposed", saved))
    meta[file_id].update(status="confirmed", mapping=m.model_dump(), proposed=proposed.model_dump(),
                         mapping_edited=m.model_dump(exclude={"note"}) != proposed.model_dump(exclude={"note"}))
    _save_files_meta(session_id, meta)
    return rebuild(session_id)


# --- Apply the mapping and build the database ------------------------------------------

def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _num(col: str) -> str:
    """SQL that turns '$1,234.56', '(12.00)' or '-3.5' into a DOUBLE."""
    t = f"replace(replace(replace(trim({_q(col)}), '$', ''), ',', ''), ' ', '')"
    return (f"CASE WHEN {t} LIKE '(%)' THEN -TRY_CAST(trim({t}, '()') AS DOUBLE) "
            f"ELSE TRY_CAST({t} AS DOUBLE) END")


def _mapped_sql(session_id: str, file_id: str, m: ColumnMapping) -> str:
    meta = _files_meta(session_id)[file_id]
    path = str(session_dir(session_id) / "raw" / f"{file_id}.csv").replace("'", "''")
    date_fmt = next(c["date_format"] for c in meta["profile"]["columns"] if c["name"] == m.date_column) or "%m/%d/%Y"
    if m.amount_mode == "single":
        signed = _num(m.amount_column) if m.spending_sign == "negative" else f"-({_num(m.amount_column)})"
    else:
        # The column says the direction; some banks also print credits as negative numbers (Citi).
        signed = f"coalesce(abs({_num(m.credit_column)}), 0) - coalesce(abs({_num(m.debit_column)}), 0)"
    return f"""
        SELECT try_strptime(trim({_q(m.date_column)}), '{date_fmt}')::DATE AS date,
               trim({_q(m.description_column)}) AS description,
               round(abs({signed}), 2) AS amount,
               CASE WHEN {signed} < 0 THEN 'out' ELSE 'in' END AS direction
        FROM read_csv('{path}', skip={meta["header_row"]}, header=true, all_varchar=true,
                      null_padding=true, ignore_errors=true)
        WHERE try_strptime(trim({_q(m.date_column)}), '{date_fmt}') IS NOT NULL
          AND coalesce({signed}, 0) <> 0"""


def rebuild(session_id: str) -> dict:
    """Recreate `transactions` from every confirmed file. Runs on each confirm; files are small."""
    meta = _files_meta(session_id)
    confirmed = {k: v for k, v in meta.items() if v["status"] == "confirmed"}
    path = db_path(session_id)
    tmp = path.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    with duckdb.connect(str(tmp)) as con:
        parts = []
        for file_id, f in confirmed.items():
            m = ColumnMapping.model_validate(f["mapping"])
            label, kind = m.account_name.replace("'", "''"), m.account_type
            parts.append(f"SELECT '{label}' AS account, '{kind}' AS account_type, * FROM ({_mapped_sql(session_id, file_id, m)})")
        if not parts:
            return {"files": list_files(session_id), "transactions": 0}
        con.execute("CREATE TABLE staged AS " + " UNION ALL ".join(parts))
        con.execute("ALTER TABLE staged ADD COLUMN id INTEGER")
        con.execute("UPDATE staged SET id = rowid + 1")

        # Label each distinct description once (one model call per batch, not per transaction).
        rows = con.execute("""
            SELECT description, any_value(account_type), mode(direction), median(amount)
            FROM staged GROUP BY description""").fetchall()
        groups: dict[str, list] = {}
        for desc, acct_type, direction, amount in rows:
            groups.setdefault(description_key(desc) or desc, []).append((desc, acct_type, direction, amount))
        reps = [{"id": i, "description": g[0][0], "account_type": g[0][1], "direction": g[0][2], "amount": g[0][3]}
                for i, g in enumerate(groups.values())]
        labels = categorize(reps)
        con.execute("CREATE TABLE labels (description VARCHAR, merchant VARCHAR, category VARCHAR, label_source VARCHAR)")
        con.executemany("INSERT INTO labels VALUES (?, ?, ?, ?)", [
            (desc, labels[i]["merchant"], labels[i]["category"], labels[i]["source"])
            for i, g in enumerate(groups.values()) for desc, *_ in g])

        con.execute("""
            CREATE TABLE transactions AS
            SELECT s.id, s.date, s.account, s.account_type, s.description, l.merchant, l.category,
                   s.amount, s.direction,
                   s.direction = 'out' AND l.category NOT IN ('Transfer', 'Income') AS is_spending,
                   s.direction = 'in' AND l.category = 'Income' AS is_income,
                   s.direction = 'in' AND l.category NOT IN ('Transfer', 'Income') AS is_refund,
                   l.label_source
            FROM staged s JOIN labels l USING (description)
            ORDER BY s.date, s.id""")
        con.execute("DROP TABLE staged")
        con.execute("DROP TABLE labels")
        n =con.execute("SELECT count(*) FROM transactions").fetchone()[0]
    shutil.move(str(tmp), str(path))  # swap in the new database in one step
    return {"files": list_files(session_id), "transactions": n}


def summary(session_id: str) -> dict | None:
    """Numbers for the top of the page. None until the user has confirmed a file."""
    path = db_path(session_id)
    if not path.exists():
        return None
    with duckdb.connect(str(path), read_only=True) as con:
        last = con.execute("SELECT max(date_trunc('month', date)) FROM transactions WHERE is_spending").fetchone()[0]
        if last is None:
            return None
        spent = con.execute("SELECT round(sum(amount), 2) FROM transactions WHERE is_spending AND date_trunc('month', date) = ?", [last]).fetchone()[0]
        top = con.execute("""SELECT category FROM transactions WHERE is_spending AND date_trunc('month', date) = ?
                             GROUP BY 1 ORDER BY sum(amount) DESC LIMIT 1""", [last]).fetchone()[0]
        start, end, n = con.execute("SELECT min(date), max(date), count(*) FROM transactions").fetchone()
        # For the overview card: spending per month (trend line), and per category this month vs the month before.
        monthly = con.execute("""SELECT strftime(date_trunc('month', date), '%Y-%m'), round(sum(amount), 2) FROM transactions
                                 WHERE is_spending GROUP BY 1 ORDER BY 1""").fetchall()
        prev = con.execute("SELECT max(date_trunc('month', date)) FROM transactions WHERE is_spending AND date_trunc('month', date) < ?",
                           [last]).fetchone()[0]
        cats = con.execute("""SELECT category,
                                     round(sum(amount) FILTER (WHERE date_trunc('month', date) = ?), 2) AS now,
                                     round(sum(amount) FILTER (WHERE date_trunc('month', date) = ?), 2) AS before
                              FROM transactions WHERE is_spending GROUP BY 1 HAVING now > 0 ORDER BY now DESC""",
                           [last, prev]).fetchall()
        income = con.execute("SELECT round(sum(amount), 2) FROM transactions WHERE is_income AND date_trunc('month', date) = ?",
                             [last]).fetchone()[0]
    prev_spent = next((s for m, s in monthly if prev and m == prev.strftime("%Y-%m")), None)
    return {"month": last.strftime("%B %Y"), "spent_last_month": spent, "top_category": top,
            "date_range": [str(start), str(end)], "transactions": n,
            "prev_month": prev.strftime("%B") if prev else None, "prev_spent": prev_spent,
            "income_last_month": income or 0, "monthly": [{"month": m, "spent": s} for m, s in monthly],
            "categories": [{"category": c, "amount": a, "before": b or 0} for c, a, b in cats]}
