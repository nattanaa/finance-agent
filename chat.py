"""One chat turn: agent run, number check, one retry. Shared by the web app and the evals,
so the evals measure exactly what users get."""

from agents import InputGuardrailTripwireTriggered, MaxTurnsExceeded, Runner, SQLiteSession

import agent as agent_mod
import ingest
import usage
import verify


async def answer(session_id: str, message: str, conversation_id: str | None = None) -> dict:
    """session_id picks the user's data; conversation_id picks the chat history (defaults to the same)."""
    db = ingest.db_path(session_id)
    if not db.exists():
        return {"response": "Add a file and confirm how it was read, then ask me anything about it.",
                "tool_calls": [], "cards": [], "check": None}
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
            result = await Runner.run(agent, verify.correction_prompt(bad), context=context, session=session,
                                      hooks=hooks, max_turns=6)
            response = result.final_output
            usage.add(tokens, usage.from_agents(result.context_wrapper.usage))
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
    return {"response": response, "tool_calls": calls, "cards": context.cards, "check": check, "error": error,
            "usage": usage.with_cost(tokens)}
