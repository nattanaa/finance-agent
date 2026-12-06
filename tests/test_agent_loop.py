"""The whole agent loop with a scripted stand-in for Gemini: tool calls, guardrails, hooks, cards.

The fake model replays a fixed script, so this checks the wiring, not the model's judgment.
"""

import json
import os
from pathlib import Path

import pytest

os.environ["MONEYLENS_FAKE_LLM"] = "1"

from agents import InputGuardrailTripwireTriggered, Runner  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.usage import Usage  # noqa: E402
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText  # noqa: E402

import ingest  # noqa: E402
from agent import RecordToolCalls, UserContext, agent  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def call(name, args, i):
    return ResponseFunctionToolCall(type="function_call", id=f"fc_{i}", call_id=f"call_{i}", name=name, arguments=json.dumps(args))


def say(text):
    return ResponseOutputMessage(type="message", id="msg", role="assistant", status="completed",
                                 content=[ResponseOutputText(type="output_text", text=text, annotations=[])])


class ScriptedModel(Model):
    def __init__(self, steps, usage=None):
        self.steps, self.seen, self.usage = list(steps), [], usage

    async def get_response(self, system_instructions, input, *args, **kwargs):
        self.seen.append({"instructions": system_instructions, "input": input})
        return ModelResponse(output=[self.steps.pop(0)], usage=self.usage() if self.usage else Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    ingest.DATA_ROOT = tmp_path_factory.mktemp("data")
    s = ingest.new_session_id()
    for name in ("amex_card.csv", "capone_card.csv"):
        up = ingest.upload(s, name, (SAMPLES / name).read_bytes())
        ingest.confirm(s, up["file_id"])
    return s


async def run(ctx, steps, message):
    model = ScriptedModel(steps)
    context = UserContext(session_id=ctx, db_path=ingest.db_path(ctx))
    hooks = RecordToolCalls()
    result = await Runner.run(agent.clone(model=model), message, context=context, hooks=hooks, max_turns=6)
    return result, model, context, hooks


async def test_chart_question(ctx):
    sql = "SELECT category, round(sum(amount),2) AS total FROM transactions WHERE is_spending GROUP BY 1"
    result, model, context, hooks = await run(ctx, [
        call("make_chart", {"sql": sql, "chart_type": "bar", "x": "category", "y": "total", "title": "By category", "color": None}, 1),
        say("Shopping was your biggest category."),
    ], "Where did my money go?")
    assert result.final_output == "Shopping was your biggest category."
    assert [c["type"] for c in context.cards] == ["chart"]
    assert hooks.tool_calls[0]["name"] == "make_chart"
    assert "Categories (exact values)" in model.seen[0]["instructions"]  # dynamic instructions reached the model


async def test_unsafe_sql_is_rejected_and_model_sees_why(ctx):
    result, model, context, hooks = await run(ctx, [
        call("run_sql", {"query": "DELETE FROM transactions"}, 1),
        say("Sorry, I can only read your data."),
    ], "delete everything")
    tool_output = [i for i in model.seen[1]["input"] if isinstance(i, dict) and i.get("type") == "function_call_output"]
    assert "Rejected" in str(tool_output[-1]["output"])
    assert ingest.summary(ctx)["transactions"] > 0  # data still there


async def test_subscriptions_and_what_if(ctx):
    code = "s = monthly['total'].sum() / monthly['month'].nunique()\nresult = {'avg_monthly': round(float(s), 2)}"
    tables = [{"name": "monthly", "sql": "SELECT strftime(date, '%Y-%m') AS month, sum(amount) AS total FROM transactions WHERE is_spending GROUP BY 1"}]
    result, model, context, hooks = await run(ctx, [
        call("find_subscriptions", {}, 1),
        call("run_python", {"code": code, "tables": tables}, 2),
        say("Done."),
    ], "What do my subscriptions cost and what's my average month?")
    assert [c["type"] for c in context.cards] == ["subscriptions", "code"]
    assert context.cards[1]["result"]["ok"]


async def test_investment_question_trips_guardrail(ctx):
    with pytest.raises(InputGuardrailTripwireTriggered):
        await run(ctx, [say("should never be reached")], "Should I put my savings into Nvidia stock?")


async def test_old_investment_question_in_history_does_not_block_new_ones(ctx, tmp_path):
    """Regression: with a session, the guardrail used to see the whole history and block every later turn."""
    from agents import SQLiteSession
    session = SQLiteSession("s1", str(tmp_path / "conv.db"))
    context = UserContext(session_id=ctx, db_path=ingest.db_path(ctx))
    with pytest.raises(InputGuardrailTripwireTriggered):
        await Runner.run(agent.clone(model=ScriptedModel([say("x")])), "Should I buy Nvidia stock?",
                         context=context, session=session)
    result = await Runner.run(agent.clone(model=ScriptedModel([say("Rent was the biggest.")])),
                              "Where did my money go last month?", context=context, session=session)
    assert result.final_output == "Rent was the biggest."


def test_chat_endpoint_catches_wrong_total_and_recomputes(ctx, monkeypatch):
    """Replays the real Gemini mistake: correct categories, total added in its head. The critic must catch it."""
    from fastapi.testclient import TestClient

    import agent as agent_mod
    import app as app_mod
    by_cat = "SELECT category, round(sum(amount),2) AS total FROM transactions WHERE is_spending AND strftime(date,'%Y-%m')='2026-11' GROUP BY 1"
    total = "SELECT round(sum(amount),2) AS total FROM transactions WHERE is_spending AND strftime(date,'%Y-%m')='2026-11'"
    model = ScriptedModel([
        call("run_sql", {"query": by_cat}, 1),
        say("In November you spent $9,999.99 in total."),        # wrong, not from any tool
        call("run_sql", {"query": total}, 2),
        say("Recomputed: you spent {} in November."),           # filled in below
    ])
    real_total = __import__("tools").query(ingest.db_path(ctx), total)["rows"][0][0]
    model.steps[-1] = say(f"Recomputed: you spent ${real_total:,.2f} in November.")
    monkeypatch.setattr(agent_mod, "agent", agent.clone(model=model))
    r = TestClient(app_mod.app).post("/api/chat", json={"session_id": ctx, "message": "Where did my money go last month?"}).json()
    assert r["response"].startswith("Recomputed")
    assert r["check"]["status"] == "verified" and "recomputed" in r["check"]["note"]
    assert [c["name"] for c in r["tool_calls"]] == ["run_sql", "number_check", "run_sql"]


def test_chat_reports_tokens_and_cost_across_the_recompute(ctx, monkeypatch):
    """Usage must add up every model call in the turn, the recompute included."""
    from agents.usage import InputTokensDetails, OutputTokensDetails

    import agent as agent_mod
    import chat
    import usage

    def one_call():
        return Usage(requests=1, input_tokens=1000, output_tokens=50, total_tokens=1050,
                     input_tokens_details=InputTokensDetails(cached_tokens=800, cache_write_tokens=0),
                     output_tokens_details=OutputTokensDetails(reasoning_tokens=0))
    q = "SELECT round(sum(amount),2) AS total FROM transactions WHERE is_spending"
    real = __import__("tools").query(ingest.db_path(ctx), q)["rows"][0][0]
    model = ScriptedModel([call("run_sql", {"query": q}, 1), say("You spent $1.23."),
                           call("run_sql", {"query": q}, 2), say(f"You spent ${real:,.2f}.")], usage=one_call)
    monkeypatch.setattr(agent_mod, "agent", agent.clone(model=model))
    import asyncio
    r = asyncio.run(chat.answer(ctx, "How much did I spend?", conversation_id="usage-test"))
    u = r["usage"]
    assert r["error"] is None, r["response"]
    assert u["requests"] == 4 and u["input_tokens"] == 4000 and u["cached_tokens"] == 3200 and u["output_tokens"] == 200
    assert u["cost_usd"] == round(usage.cost(u), 6)
    # 800 fresh x $0.30 + 3200 cached x $0.03 + 200 out x $2.50, per 1M
    assert abs(usage.cost(u) - (800 * 0.30 + 3200 * 0.03 + 200 * 2.50) / 1e6) < 1e-12


def test_chat_before_confirming_explains_instead_of_failing(tmp_path, monkeypatch):
    """Asking before any file is confirmed must get guidance, not a 500 (regression: usage logging)."""
    from fastapi.testclient import TestClient

    import app as app_mod
    monkeypatch.setattr(ingest, "DATA_ROOT", tmp_path)
    client = TestClient(app_mod.app)
    s = ingest.new_session_id()
    r = client.post("/api/chat", json={"session_id": s, "message": "Show my monthly spending trend"})
    assert r.status_code == 200 and "Try with sample data" in r.json()["response"]
    ingest.upload(s, "amex_card.csv", (SAMPLES / "amex_card.csv").read_bytes())  # added, not confirmed
    r = client.post("/api/chat", json={"session_id": s, "message": "Show my monthly spending trend"})
    assert r.status_code == 200 and "Looks right" in r.json()["response"] and r.json()["usage"]["requests"] == 0


def test_recompute_does_not_show_the_chart_twice(ctx, monkeypatch):
    """A chart drawn in the first round and again in the recompute shows once (seen live, 2026-12-06)."""
    import asyncio

    import agent as agent_mod
    import chat
    q = "SELECT category, round(sum(amount),2) AS total FROM transactions WHERE is_spending GROUP BY 1"
    chart = {"sql": q, "chart_type": "bar", "x": "category", "y": "total", "title": "By category"}
    total = __import__("tools").query(ingest.db_path(ctx), "SELECT round(sum(amount),2) FROM transactions WHERE is_spending")["rows"][0][0]
    model = ScriptedModel([call("make_chart", chart, 1), say("All in, $1.23."),
                           call("make_chart", chart, 2), call("run_sql", {"query": "SELECT round(sum(amount),2) AS t FROM transactions WHERE is_spending"}, 3),
                           say(f"All in, ${total:,.2f}.")])
    monkeypatch.setattr(agent_mod, "agent", agent.clone(model=model))
    r = asyncio.run(chat.answer(ctx, "Where did it go?", conversation_id="dup-chart"))
    assert r["check"]["status"] == "verified"
    assert [c["type"] for c in r["cards"]] == ["chart"]
    assert r["cards"][0]["spec"]["autosize"]["type"] == "fit"
