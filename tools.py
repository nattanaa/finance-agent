"""What the agent's tools actually do, as plain functions (easy to test without a model).

agent.py wraps these as tools. Every function opens the user's database read-only, with
no file or network access, so the security boundary is the connection, not the prompt.
"""

import json
import re
from pathlib import Path

import duckdb

from sandbox import run_code

MAX_ROWS = 100          # rows returned to the model
MAX_CHART_ROWS = 300    # rows drawn in a chart
MAX_SANDBOX_ROWS = 500  # rows handed to the sandbox per table

ALLOWED_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
FORBIDDEN = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|DETACH|COPY|EXPORT|IMPORT|INSTALL|LOAD|PRAGMA|SET|CALL)\b"
                       r"|read_csv|read_parquet|read_json|read_text|read_blob|glob\(", re.IGNORECASE)


def check_sql(query: str) -> str | None:
    """None if the query is a single read-only SELECT, else a message the model can act on."""
    q = query.strip().rstrip(";")
    if ";" in q:
        return "Send one statement at a time, without ';' in the middle."
    if not ALLOWED_START.match(q):
        return "Only SELECT (or WITH ... SELECT) queries are allowed on your data."
    if m := FORBIDDEN.search(q):
        return f"'{m.group(0)}' is not allowed. Query the transactions table only."
    return None


def connect(db_path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=True,
                          config={"enable_external_access": False, "lock_configuration": True})


def query(db_path: Path, sql: str, limit: int = MAX_ROWS) -> dict:
    """Run a checked SELECT. Errors come back as {"error": ...} for the model to fix."""
    if problem := check_sql(sql):
        return {"error": problem}
    try:
        with connect(db_path) as con:
            cur = con.execute(sql.strip().rstrip(";"))
            rows = cur.fetchmany(limit + 1)
            columns = [c[0] for c in cur.description or []]
    except duckdb.Error as e:
        return {"error": str(e).split("\n")[0][:300]}
    return {"columns": columns, "rows": [list(r) for r in rows[:limit]], "truncated": len(rows) > limit}


def schema_summary(db_path: Path) -> dict:
    """What the agent needs to know before writing SQL. Goes into the instructions."""
    with connect(db_path) as con:
        columns = con.execute("SELECT column_name, data_type FROM information_schema.columns "
                              "WHERE table_name = 'transactions' ORDER BY ordinal_position").fetchall()
        start, end, n = con.execute("SELECT min(date), max(date), count(*) FROM transactions").fetchone()
        accounts = con.execute("SELECT account, account_type, count(*) FROM transactions GROUP BY ALL ORDER BY 1").fetchall()
        categories = [r[0] for r in con.execute("SELECT DISTINCT category FROM transactions ORDER BY 1").fetchall()]
    return {"columns": columns, "start": str(start), "end": str(end), "rows": n,
            "accounts": [{"account": a, "type": t, "rows": c} for a, t, c in accounts], "categories": categories}


# --- Charts --------------------------------------------------------------------------

def chart_spec(rows: list[dict], chart_type: str, x: str, y: str, title: str, color: str | None = None) -> dict:
    """A Vega-Lite spec the page draws with vega-embed."""
    x_type = "temporal" if x.lower() in ("date", "day", "week") else "ordinal" if x.lower() in ("month", "year") else "nominal"
    if chart_type == "pie":
        return {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "title": title,
                "data": {"values": rows}, "mark": {"type": "arc", "innerRadius": 50},
                "encoding": {"theta": {"field": y, "type": "quantitative"},
                             "color": {"field": x, "type": "nominal"},
                             "tooltip": [{"field": x}, {"field": y, "format": "$,.2f"}]}}
    enc = {"x": {"field": x, "type": x_type, "sort": "-y" if chart_type == "bar" and x_type == "nominal" else None,
                 "axis": {"labelAngle": -40, "labelLimit": 110} if x_type == "nominal" else {}},
           "y": {"field": y, "type": "quantitative", "axis": {"format": "$,.0f"}},
           "tooltip": [{"field": x}, {"field": y, "format": "$,.2f"}]}
    if color:
        enc["color"] = {"field": color, "type": "nominal"}
        enc["tooltip"].append({"field": color})
        if chart_type == "bar":
            # Side by side, not stacked: "now vs. after the cut" must not add up into one taller bar.
            enc["xOffset"] = {"field": color}
            enc["x"]["sort"] = None
    mark = {"type": chart_type, "tooltip": True} | ({"point": True} if chart_type == "line" else {})
    # Fit the chat column: no horizontal scrolling, labels angled instead of cut off.
    return {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "title": title, "width": "container",
            "height": 220, "autosize": {"type": "fit", "contains": "padding"},
            "data": {"values": rows}, "mark": mark, "encoding": enc}


def make_chart(db_path: Path, sql: str, chart_type: str, x: str, y: str, title: str, color: str | None = None) -> tuple[dict, dict | None]:
    """Returns (result for the model, spec for the page or None)."""
    res = query(db_path, sql, limit=MAX_CHART_ROWS)
    if "error" in res:
        return res, None
    missing = [c for c in (x, y, color) if c and c not in res["columns"]]
    if missing:
        return {"error": f"Columns {missing} are not in the query result {res['columns']}. Alias them in the SQL."}, None
    if not res["rows"]:
        return {"error": "The query returned no rows, so there is nothing to chart."}, None
    rows = [dict(zip(res["columns"], r)) for r in res["rows"]]
    rows = json.loads(json.dumps(rows, default=str))  # dates and decimals -> JSON
    spec = chart_spec(rows, chart_type, x, y, title, color)
    return {"ok": True, "rows_charted": len(rows), "first_rows": rows[:5]}, spec


# --- Subscription Hunter ----------------------------------------------------------------

SUBSCRIPTION_SQL = """
WITH charges AS (
    SELECT merchant, category, account, date, amount,
           date - lag(date) OVER (PARTITION BY merchant ORDER BY date) AS gap
    FROM transactions
    WHERE is_spending AND category NOT IN ('Rent', 'Utilities', 'Transfer', 'Income')
),
stats AS (
    SELECT merchant, any_value(category) AS category, any_value(account) AS account,
           count(*) AS charges, min(date) AS first_charge, max(date) AS last_charge,
           median(gap) AS median_gap, min(gap) AS min_gap, max(gap) AS max_gap,
           min(amount) AS min_amount, max(amount) AS max_amount,
           arg_max(amount, date) AS current_price,
           list(amount ORDER BY date) AS amounts, list(date ORDER BY date) AS dates
    FROM charges GROUP BY merchant
)
SELECT * FROM stats
WHERE (charges >= 3 OR category = 'Subscriptions')   -- two look-alike purchases are not a subscription
  AND min_gap >= 25 AND max_gap <= 36       -- every gap is about a month, not just the median
  AND max_amount <= min_amount * 1.35       -- same price, give or take a price change
ORDER BY current_price DESC
"""


def find_subscriptions(db_path: Path) -> dict:
    """Monthly recurring charges, with price changes, new ones and cancelled ones flagged."""
    with connect(db_path) as con:
        data_start, data_end = con.execute("SELECT min(date), max(date) FROM transactions").fetchone()
        rows = con.execute(SUBSCRIPTION_SQL).fetchall()
        cols = [c[0] for c in con.description]
    subs = []
    for r in rows:
        s = dict(zip(cols, r))
        changes = [{"date": str(d), "from": a, "to": b}
                   for a, b, d in zip(s["amounts"], s["amounts"][1:], s["dates"][1:]) if abs(a - b) > 0.005]
        active = (data_end - s["last_charge"]).days <= 35
        subs.append({
            "merchant": s["merchant"], "category": s["category"], "account": s["account"],
            "monthly_price": round(s["current_price"], 2), "charges": s["charges"],
            "first_charge": str(s["first_charge"]), "last_charge": str(s["last_charge"]),
            "active": active,
            "price_changes": changes,
            "new": (s["first_charge"] - data_start).days > 45,
        })
    active = [s for s in subs if s["active"]]
    return {
        "data_through": str(data_end),
        "active": active,
        "cancelled": [s for s in subs if not s["active"]],
        "active_monthly_total": round(sum(s["monthly_price"] for s in active), 2),
        "active_yearly_total": round(12 * sum(s["monthly_price"] for s in active), 2),
        "note": "Monthly charges only; yearly plans need 12+ months of data to spot.",
    }


# --- What-if (sandbox) --------------------------------------------------------------------

def run_python(db_path: Path, code: str, tables: list[dict]) -> tuple[dict, dict | None]:
    """tables: [{"name", "sql"}]. Each query result becomes a pandas DataFrame named `name`.

    Returns (result for the model, chart spec or None). If the code's `result` has a
    "chart" entry {"type", "x", "y", "data", "title", "color"?}, it is drawn.
    """
    data = {}
    for t in tables:
        name = t.get("name", "")
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,30}", name or ""):
            return {"error": f"Table name '{name}' must be a short lowercase Python name like 'monthly'."}, None
        res = query(db_path, t.get("sql", ""), limit=MAX_SANDBOX_ROWS)
        if "error" in res:
            return {"error": f"SQL for '{name}' failed: {res['error']}"}, None
        data[name] = json.loads(json.dumps([dict(zip(res["columns"], r)) for r in res["rows"]], default=str))
    out = run_code(code, data)
    if not out.get("ok"):
        return {"error": out.get("error"), "hint": "Fix the code and call run_python again."}, None
    result = out.get("result")
    spec = None
    if isinstance(result, dict) and isinstance(result.get("chart"), dict):
        c = result.pop("chart")
        try:
            spec = chart_spec(c["data"], c.get("type", "line"), c["x"], c["y"], c.get("title", "What if"), c.get("color"))
        except (KeyError, TypeError):
            result["chart_error"] = "chart needs data, x and y"
    return {"ok": True, "result": result}, spec
