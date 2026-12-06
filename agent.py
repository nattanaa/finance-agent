"""The Money Lens agent: OpenAI Agents SDK + Gemini, with four tools.

    run_sql             Text2SQL on the user's own read-only DuckDB
    make_chart          SQL -> Vega-Lite chart drawn on the page
    find_subscriptions  recurring-charge detector (deterministic SQL)
    run_python          what-if math: model-written pandas in the sandbox

The instructions are built per run (dynamic instructions): the user's columns, accounts,
categories and dates go at the end, after the fixed rules, so the fixed part can be cached.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from agents import (
    Agent,
    GuardrailFunctionOutput,
    ModelSettings,
    RunContextWrapper,
    RunHooks,
    ToolGuardrailFunctionOutput,
    function_tool,
    input_guardrail,
    set_tracing_disabled,
    tool_input_guardrail,
)
from agents.extensions.models.litellm_model import LitellmModel
from pydantic import BaseModel

import tools
from llm import MODEL

set_tracing_disabled(True)  # traces would upload to OpenAI, which needs an OpenAI key


@dataclass
class UserContext:
    """Per-request state the tools read. The model never sees or fills these values."""
    session_id: str
    db_path: Path
    cards: list[dict] = field(default_factory=list)  # charts and results for the page to draw


# --- Guardrails -----------------------------------------------------------------------

@tool_input_guardrail
def read_only_sql(data) -> ToolGuardrailFunctionOutput:
    """Reject anything but one SELECT before it reaches the database."""
    args = json.loads(data.context.tool_arguments or "{}")
    queries = [args.get("query") or args.get("sql") or ""] + [t.get("sql", "") for t in args.get("tables") or []]
    for q in filter(None, queries):
        if problem := tools.check_sql(q):
            return ToolGuardrailFunctionOutput.reject_content(f"Rejected: {problem}")
    return ToolGuardrailFunctionOutput.allow()


_ASSET = r"(stocks?|shares|equit(y|ies)|crypto(currency)?|bitcoin|btc|ethereum|eth|etfs?|index funds?|options|bonds?|nvidia|nvda|tesla|tsla|apple stock|s&p ?500)"
ADVICE = re.compile(
    # "should I / is it a good time to / would it be smart to ... buy|sell|invest ... <asset>"
    rf"\b(should i|what should i|recommend|which|is (it|now|this) (a )?(good|bad|smart|right)|would (it|buying|selling|investing)|worth)\b.{{0,60}}\b(buy|sell|invest\w*|{_ASSET})\b"
    # "<asset> ... a good investment / worth buying / smart"
    rf"|\b{_ASSET}\b.{{0,40}}\b(good|smart|worth|wise)\b"
    rf"|\b(buy|sell|invest\w*) (in |into )?(some |more )?{_ASSET}\b"
    rf"|\b(stock|crypto) (tips?|picks?)\b", re.IGNORECASE)


def latest_user_text(user_input) -> str:
    """The newest user message only. With a session, the input also holds the whole history,
    and one old investment question must not block every later turn."""
    if isinstance(user_input, str):
        return user_input
    for item in reversed(user_input or []):
        if isinstance(item, dict) and item.get("role") == "user":
            content = item.get("content")
            if isinstance(content, str):
                return content
            return " ".join(p.get("text", "") for p in content or [] if isinstance(p, dict))
    return ""


@input_guardrail
async def no_investment_advice(ctx, agent, user_input) -> GuardrailFunctionOutput:
    """Money Lens explains your spending; it doesn't pick investments. Cheap regex, no model call."""
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=bool(ADVICE.search(latest_user_text(user_input))))


ADVICE_REPLY = ("I can't recommend investments or say what to buy or sell. I can show how much you could free up "
                "for savings, for example by cutting a category or a subscription. Want me to look?")


# --- Tools ------------------------------------------------------------------------------

@function_tool(tool_input_guardrails=[read_only_sql])
def run_sql(ctx: RunContextWrapper[UserContext], query: str) -> str:
    """Run one read-only DuckDB SELECT on the `transactions` table and return up to 100 rows.

    Args:
        query: A single SELECT (or WITH ... SELECT). Use is_spending for spending totals.
    """
    return json.dumps(tools.query(ctx.context.db_path, query), default=str)


@function_tool(tool_input_guardrails=[read_only_sql])
def make_chart(ctx: RunContextWrapper[UserContext], sql: str, chart_type: Literal["bar", "line", "pie"],
               x: str, y: str, title: str, color: str | None = None) -> str:
    """Draw a chart for the user from a SELECT. The chart appears under your answer.

    Use bar for categories or merchants, line for change over time, pie only for shares of a total.

    Args:
        sql: A SELECT whose columns include x, y (and color, if given). Alias them, e.g. "category", "total".
        chart_type: bar, line or pie.
        x: Column for the x axis (or the slices of a pie). Use a 'month' column formatted 'YYYY-MM' for time.
        y: Numeric column (a dollar amount).
        title: Short chart title in sentence case.
        color: Optional column to split bars or lines into series.
    """
    result, spec = tools.make_chart(ctx.context.db_path, sql, chart_type, x, y, title, color)
    if spec:
        ctx.context.cards.append({"type": "chart", "spec": spec})
    return json.dumps(result, default=str)


@function_tool
def find_subscriptions(ctx: RunContextWrapper[UserContext]) -> str:
    """Find monthly subscriptions: active ones with their price, price increases, new ones, and cancelled ones.

    Use this for any question about subscriptions or recurring charges. It already excludes rent and utilities.
    """
    result = tools.find_subscriptions(ctx.context.db_path)
    ctx.context.cards.append({"type": "subscriptions", "data": result})
    return json.dumps(result, default=str)


class TableQuery(BaseModel):
    name: str
    sql: str


@function_tool(tool_input_guardrails=[read_only_sql])
def run_python(ctx: RunContextWrapper[UserContext], code: str, tables: list[TableQuery]) -> str:
    """Run pandas code in a locked sandbox for what-if questions, projections and savings math.

    Each table's SELECT result is loaded as a pandas DataFrame with that name. The code must assign a
    JSON-friendly dict to `result`. To draw a chart, put it in result["chart"] =
    {"type": "line" or "bar", "x": col, "y": col, "color": optional col, "title": str, "data": list of row dicts}.
    Allowed imports: pandas (as pd), numpy (as np), math, json, datetime, statistics. No files, no network.

    Args:
        code: Python code. pd and np are already imported. Assign `result`.
        tables: Inputs, e.g. [{"name": "monthly", "sql": "SELECT strftime(date, '%Y-%m') AS month, category, sum(amount) AS total FROM transactions WHERE is_spending GROUP BY ALL"}].
    """
    result, spec = tools.run_python(ctx.context.db_path, code, [t.model_dump() for t in tables])
    ctx.context.cards.append({"type": "code", "code": code, "result": result})
    if spec:
        ctx.context.cards.append({"type": "chart", "spec": spec})
    return json.dumps(result, default=str)


# --- Instructions -------------------------------------------------------------------------

STATIC_INSTRUCTIONS = """\
You are Money Lens, a personal finance analyst. You answer questions about the user's own bank and card
transactions, which are in one DuckDB table, `transactions` (one row per transaction).

How to answer:
- Every number you state must come from a tool result in this turn. Never add, subtract or multiply numbers
  yourself, not even to total a list you just fetched: get totals with SQL SUM (or run_python for what-if math).
  An automatic checker compares every $ amount in your answer with the tool results.
- Spending means `is_spending` rows. That already excludes card payments and transfers between the user's own
  accounts, income and refunds. Never sum all money out: card payments would be counted twice.
- `amount` is always positive; `direction` is 'out' or 'in'. Income is `is_income`; refunds are `is_refund`.
- Filter categories with the exact values listed below. Merchant names are cleaned; match them with ILIKE.
- Months: strftime(date, '%Y-%m') AS month. "Last month" or "this month" means the latest month in the data.
- When a chart would help (comparisons, trends), call make_chart. One chart per answer is usually enough.
- For subscriptions or recurring charges, call find_subscriptions instead of writing SQL.
- For what-if questions ("what if I cut...", "how much would I save..."), get the inputs with SQL inside
  run_python and do the math there.
- Answer in plain English, short, with dollar amounts like $1,234.56. Don't show SQL unless asked.
- You explain spending. You don't give investment, tax or legal advice.
- Stay on the user's own money. If a message has nothing to do with their transactions (small talk, general
  knowledge, essays, code, other topics), reply in one or two friendly sentences that you can only help with
  their spending, and suggest one question they could ask about their data. Don't call tools for it.

Example queries:
-- Spending by category in one month
SELECT category, round(sum(amount), 2) AS total FROM transactions
WHERE is_spending AND strftime(date, '%Y-%m') = '2026-10' GROUP BY category ORDER BY total DESC;
-- Monthly spending trend
SELECT strftime(date, '%Y-%m') AS month, round(sum(amount), 2) AS total FROM transactions
WHERE is_spending GROUP BY month ORDER BY month;
-- Top merchants in a category
SELECT merchant, count(*) AS visits, round(sum(amount), 2) AS total FROM transactions
WHERE is_spending AND category = 'Coffee' GROUP BY merchant ORDER BY total DESC LIMIT 10;
"""


def build_instructions(ctx: RunContextWrapper[UserContext], agent: Agent) -> str:
    """Fixed rules first (cacheable), then this user's data (changes only when they upload)."""
    s = tools.schema_summary(ctx.context.db_path)
    cols = ", ".join(f"{name} {dtype}" for name, dtype in s["columns"])
    accounts = "; ".join(f"{a['account']} ({a['type']}, {a['rows']} rows)" for a in s["accounts"])
    return STATIC_INSTRUCTIONS + f"""
The user's data:
- Columns: {cols}
- Accounts: {accounts}
- Dates: {s['start']} to {s['end']} ({s['rows']} transactions). Latest month: {s['end'][:7]}.
- Categories (exact values): {', '.join(s['categories'])}
- Today's date: {date.today().isoformat()}
"""


agent = Agent[UserContext](
    name="Money Lens",
    instructions=build_instructions,
    model=LitellmModel(model=MODEL, api_key="unused"),  # Vertex AI uses the service account / gcloud credentials
    model_settings=ModelSettings(extra_args={"vertex_location": "global"}),
    tools=[run_sql, make_chart, find_subscriptions, run_python],
    input_guardrails=[no_investment_advice],
)


class RecordToolCalls(RunHooks):
    """Records each tool call for the page. Make a new one per request."""

    def __init__(self):
        self.tool_calls = []

    async def on_tool_end(self, context, agent, tool, result):
        args = getattr(context, "tool_arguments", None)
        self.tool_calls.append({"name": tool.name, "args": json.loads(args) if args else {},
                                "result": str(result)[:4000], "full_result": str(result)})
