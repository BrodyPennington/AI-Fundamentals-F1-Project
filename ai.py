"""Interactive chat used by main.py (now backed by Gemini via agent.py).

Set PROMPT_STRATEGY=baseline|cot|expert to try each strategy by hand.
"""
import os

from agent import run_agent
from prompts import STRATEGIES

STRATEGY = os.getenv("PROMPT_STRATEGY", "baseline")
conversation_history = []


def chat(user_message):
    trace = run_agent(user_message, STRATEGIES[STRATEGY], history=conversation_history)
    if trace["error"]:
        return f"Error: {trace['error']}"
    tools_used = ", ".join(c["name"] for c in trace["tool_calls"]) or "none"
    return f"{trace['answer']}\n\n[tools: {tools_used} | tokens: {trace['total_tokens']}]"
