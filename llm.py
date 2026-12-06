"""One place to call the model for structured output (JSON that matches a Pydantic schema).

Set MONEYLENS_FAKE_LLM=1 to skip the model: callers then use their rule-based
fallback. That keeps tests and offline runs working without GCP credentials, and
the rule-based answers double as a baseline to compare the model against.
"""

import json
import os
import sys

from pydantic import BaseModel, ValidationError

import usage

MODEL = os.environ.get("MONEYLENS_MODEL", "vertex_ai/gemini-3.5-flash-lite")


class LLMUnavailable(Exception):
    """The model was skipped (fake mode) or failed twice. Callers fall back to rules."""


def fake_mode() -> bool:
    return os.environ.get("MONEYLENS_FAKE_LLM") == "1"


def llm_json(prompt: str, schema: type[BaseModel]) -> BaseModel:
    """Ask the model for JSON matching `schema`. One retry with the validation error.

    Raises LLMUnavailable in fake mode or after two bad answers.
    """
    if fake_mode():
        raise LLMUnavailable("fake mode")
    import litellm  # imported lazily so tests in fake mode don't need GCP

    messages = [{
        "role": "user",
        "content": prompt + "\n\nReply with only a JSON object matching this JSON schema:\n"
        + json.dumps(schema.model_json_schema()),
    }]
    last_error = None
    for _ in range(2):
        try:
            response = litellm.completion(
                model=MODEL,
                vertex_location="global",
                messages=messages,
                response_format={"type": "json_object"},
            )
            usage.record_llm(usage.from_litellm(response))  # counted even if the JSON turns out bad
            text = response.choices[0].message.content
            return schema.model_validate_json(text)
        except ValidationError as e:
            last_error = e
            # Show the model its mistake once; that usually fixes it.
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That JSON did not match the schema: {e}. Try again."},
            ]
        except Exception as e:  # auth, network, quota: let the caller fall back
            last_error = e
            break
    reason = f"{type(last_error).__name__}: {str(last_error)[:200]}"
    print(f"[llm] model call failed, falling back to rules: {reason}", file=sys.stderr, flush=True)  # shows in Cloud Run logs
    raise LLMUnavailable(reason)
