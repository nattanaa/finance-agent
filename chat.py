"""One chat turn: agent run, number check, one retry. Shared by the web app and the evals,
so the evals measure exactly what users get."""

import json

from agents import InputGuardrailTripwireTriggered, MaxTurnsExceeded, Runner, SQLiteSession

import agent as agent_mod
import ingest
import usage
import verify


async def answer(session_id: str, message: str, conversation_id: str | None = None) -> dict:
    """session_id picks the user's data; conversation_id picks the chat history (defaults to the same)."""
    db = ingest.db_path(session_id)
    if not db.exists():
        pending = [f["filename"] for f in ingest.list_files(session_id) if f["status"] != "confirmed"]
        text = (f"Your {'file is' if len(pending) == 1 else 'files are'} added but not confirmed yet. Check how "
                f"{'it was' if len(pending) == 1 else 'each one was'} read on the left and click **Looks right**, then ask again."
                if pending else "Add a bank or card CSV first (or click **Try with sample data**), then ask me anything about it.")
        return {"response": text, "tool_calls": [], "cards": [], "check": None, "error": "no_data",
                "usage": usage.with_cost(usage.empty())}
    context = agent_mod.UserContext(session_id=session_id, db_path=db)
    session = SQLiteSession(conversation_id or session_id, str(ingest.DATA_ROOT / "conversations.db"))
    hooks = agent_mod.RecordToolCalls()
    agent = agent_mod.agent
    check, error = None, None
    tokens = usage.empty()  # every model call in this turn, including the recompute
    try:
        result = await Runner.run(agent, message[:2000], context=context, session=session, hooks=hooks, max_turns=10)
        response = result.final_output
        usage.add(tokens, usage.from_agents(result.context_wrapper.usage))
        # Critic: every $ amount must come from a tool result. One retry if not.
        bad = verify.ungrounded(response, verify.results_text(hooks.tool_calls))
        retried = False
        if bad and hooks.tool_calls:
            retried = True
            hooks.tool_calls.append({"name": "number_check", "args": {"not_found": bad},
                                     "result": "Asked the agent to recompute these with a tool."})
            # The recomputed answer brings its own charts; the first round's would show twice.
            first_cards, context.cards[:] = list(context.cards), []
            result = await Runner.run(agent, verify.correction_prompt(bad), context=context, session=session,
                                      hooks=hooks, max_turns=6)
            response = result.final_output
            usage.add(tokens, usage.from_agents(result.context_wrapper.usage))
            if not context.cards:  # the retry only fixed the wording: keep the first round's cards
                context.cards[:] = first_cards
            bad = verify.ungrounded(response, verify.results_text(hooks.tool_calls))
        if hooks.tool_calls:  # answers with no numbers from data (greetings) aren't checked
            check = verify.check_payload(bad, retried)
    except InputGuardrailTripwireTriggered:
        response = agent_mod.ADVICE_REPLY
        # Keep the history coherent: the refused question gets its answer in the session too.
        await session.add_items([{"role": "assistant", "content": agent_mod.ADVICE_REPLY}])
    except MaxTurnsExceeded:
        response, error = "That took too many steps. Try a narrower question, like one month or one category.", "max_turns"
    except Exception as e:  # auth, quota, a model hiccup: show it in the chat, not as a 500
        response = f"Something went wrong talking to the model ({type(e).__name__}: {str(e)[:200]}). Try again."
        error = type(e).__name__
    calls = [{k: v for k, v in c.items() if k != "full_result"} for c in hooks.tool_calls]
    cards, seen = [], set()
    for c in context.cards:  # the same chart drawn twice in one answer: show it once
        key = json.dumps(c, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            cards.append(c)
    return {"response": response, "tool_calls": calls, "cards": cards, "check": check, "error": error,
            "usage": usage.with_cost(tokens)}
