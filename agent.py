"""The tool-calling agent loop, written for Gemini.

Unlike the original ai.py, this keeps looping while the model asks for tools
(up to MAX_STEPS), so multi-step questions ("how many stops did the winner
make?") work. It also records every tool call and token count for evaluation.
"""
import json
import time

from google.genai import types

import llm_client
from tools import gemini_tools, run_tool

MAX_STEPS = 8
_TOOLS = None


def _tools():
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = gemini_tools()
    return _TOOLS


def _json_safe(obj):
    return json.loads(json.dumps(obj, default=str))


def _text_of(content):
    if not content or not content.parts:
        return ""
    return "".join(p.text for p in content.parts if p.text and not p.thought).strip()


def run_agent(question, system_prompt, history=None, model=None, max_steps=MAX_STEPS):
    """Answer one question. Returns a dict with the answer and a full trace.

    history: optional list of types.Content from earlier turns (used by the CLI).
    The list is extended in place so the CLI keeps context between questions.
    """
    model = model or llm_client.MODEL
    contents = history if history is not None else []
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))
    config = llm_client.build_config(system_prompt, _tools(), model)

    trace = {
        "answer": "",
        "tool_calls": [],  # [{name, args, result}]
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
        "latency_s": 0.0,
        "error": None,
    }
    start = time.time()

    try:
        for _ in range(max_steps):
            response = llm_client.generate(contents, config, model=model)
            trace["llm_calls"] += 1

            usage = response.usage_metadata
            if usage:
                trace["input_tokens"] += usage.prompt_token_count or 0
                trace["output_tokens"] += usage.candidates_token_count or 0
                trace["thinking_tokens"] += usage.thoughts_token_count or 0
                trace["total_tokens"] += usage.total_token_count or 0

            if not response.candidates or response.candidates[0].content is None:
                reason = response.candidates[0].finish_reason if response.candidates else "no candidates"
                trace["error"] = f"Empty response ({reason})"
                break

            model_content = response.candidates[0].content
            # keep the model's turn exactly as returned (Gemini 3 needs its thought signatures)
            contents.append(model_content)

            calls = [p.function_call for p in model_content.parts or [] if p.function_call]
            if not calls:
                trace["answer"] = _text_of(model_content)
                break

            result_parts = []
            for fc in calls:
                args = dict(fc.args or {})
                result = _json_safe(run_tool(fc.name, args))
                trace["tool_calls"].append({"name": fc.name, "args": args, "result": result})
                result_parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=fc.id, name=fc.name, response={"result": result}
                        )
                    )
                )
            contents.append(types.Content(role="user", parts=result_parts))
        else:
            trace["error"] = f"Stopped after {max_steps} steps without a final answer"
    except llm_client.DailyQuotaExceeded:
        raise
    except Exception as e:  # keep the evaluation running; the error is logged
        trace["error"] = f"{type(e).__name__}: {e}"

    trace["latency_s"] = round(time.time() - start, 2)
    return trace
