"""Gemini client (replaces anthropic_client.py).

Settings come from environment variables (or a .env file):
  GEMINI_API_KEY    required - create one free at https://aistudio.google.com/apikey
  GEMINI_MODEL      default gemini-2.5-flash
  GEMINI_RPM        requests per minute to stay under (default 8; check your
                    real limit in AI Studio -> Usage & limits)
  GEMINI_TEMPERATURE  default 0 for reproducible runs
  GEMINI_THINKING   'off' (default) or 'on'. 'off' disables the model's hidden
                    reasoning where the model allows it, so the prompting
                    strategy is the only thing changing between conditions.
"""
import os
import re
import time

from google import genai
from google.genai import errors, types

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
RPM = float(os.getenv("GEMINI_RPM", "8"))
TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0"))
THINKING = os.getenv("GEMINI_THINKING", "off").lower()

_client = None
_last_call = 0.0


class DailyQuotaExceeded(RuntimeError):
    """Free-tier requests-per-day limit hit. Resume tomorrow or switch model."""


def get_client():
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "Set GEMINI_API_KEY (get a free key at https://aistudio.google.com/apikey)."
            )
        _client = genai.Client(api_key=key)
    return _client


def _thinking_config(model):
    if THINKING == "on":
        return None  # model default
    if model.startswith("gemini-2.5-flash"):
        return types.ThinkingConfig(thinking_budget=0)
    if model.startswith("gemini-2.5-pro"):
        return types.ThinkingConfig(thinking_budget=128)  # Pro can't fully disable thinking
    if model.startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level="low")  # lowest level that works for all Gemini 3 models
    return None


def build_config(system_prompt, tools, model=MODEL):
    return types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=tools,
        temperature=TEMPERATURE,
        thinking_config=_thinking_config(model),
        # we run the tool loop ourselves so every call can be logged
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _throttle():
    global _last_call
    min_gap = 60.0 / RPM if RPM > 0 else 0
    wait = _last_call + min_gap - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()


def _retry_delay(err, attempt):
    m = re.search(r"retry(?:Delay)?['\"]?\s*[:in]*\s*['\"]?(\d+(?:\.\d+)?)s", str(err), re.I)
    if m:
        return float(m.group(1)) + 1
    return min(60, 5 * 2**attempt)


def generate(contents, config, model=MODEL, max_retries=6):
    """One generate_content call with throttling and retries on 429/5xx."""
    client = get_client()
    for attempt in range(max_retries):
        _throttle()
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            code = getattr(e, "code", None)
            text = str(e)
            if code == 429 and "PerDay" in text:
                raise DailyQuotaExceeded(text) from e
            if code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                delay = _retry_delay(e, attempt)
                print(f"  [gemini {code}] retrying in {delay:.0f}s...")
                time.sleep(delay)
                continue
            raise
