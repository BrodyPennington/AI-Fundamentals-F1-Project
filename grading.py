"""Scoring for one agent run against one benchmark row.

Metrics
  correct         final answer matches ground truth (type-aware, see grade_answer)
  tool_correct    every required tool group was called (see tools_ok)
  numbers_total / numbers_unsupported
                  numbers in the response that can't be traced to any tool output
                  (or the question). "Unsupported" = the hallucination proxy.
"""
import json
import re

import numpy as np

FINAL_RE = re.compile(r"FINAL ANSWER\s*[:\-]\s*(.+)", re.I)
# a lap time like 1:32.608 - may be followed by a full stop at the end of a sentence
LAPTIME_RE = re.compile(r"(?<![\d.])(\d{1,2}):(\d{2}(?:\.\d+)?)(?!\d|\.\d)")
NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?![\d])")


# ---------------------------------------------------------------- parsing

def final_answer(text):
    """The text after the last 'FINAL ANSWER:' (falls back to the last line)."""
    if not text:
        return ""
    matches = FINAL_RE.findall(text)
    if matches:
        return matches[-1].strip().strip("*").strip()
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1].strip() if lines else ""


def extract_numbers(text):
    """All numbers in text, as (value, decimals). Lap times m:ss.sss -> seconds."""
    if not text:
        return []
    out = []
    for m in LAPTIME_RE.finditer(text):
        sec = m.group(2)
        out.append((int(m.group(1)) * 60 + float(sec), len(sec.split(".")[1]) if "." in sec else 0))
    text = LAPTIME_RE.sub(" ", text)
    for m in NUMBER_RE.finditer(text):
        s = m.group(0).replace(",", "")
        out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
    return out


# ---------------------------------------------------------------- accuracy

def _alias_hit(text, aliases):
    for a in aliases:
        a = a.strip()
        if a and re.search(rf"(?<![A-Za-z]){re.escape(a)}(?![A-Za-z])", text, re.I):
            return True
    return False


def grade_answer(response_text, row):
    """True/False for whether the final answer is right."""
    ans = final_answer(response_text)
    if not ans:
        return False
    kind = row["answer_type"]
    truth = str(row["answer"])

    if kind in ("driver", "team", "text"):
        aliases = [truth] + [a for a in str(row.get("aliases") or "").split("|") if a]
        return _alias_hit(ans, aliases)

    if kind == "yesno":
        first = re.findall(r"[A-Za-z]+", ans)
        return bool(first) and first[0].lower() == truth.lower()

    nums = extract_numbers(ans)
    if not nums:
        return False
    value = nums[0][0]
    if kind == "integer":
        return abs(value - float(truth)) < 1e-9
    tol = float(row.get("tolerance") or 0)
    return abs(value - float(truth)) <= tol + 1e-9


# ---------------------------------------------------------------- tool use

def tools_ok(called, expected):
    """expected: 'a;b|c' means tool a AND (b OR c) must all have been called."""
    if not expected:
        return True
    called = set(called)
    for group in str(expected).split(";"):
        options = {g.strip() for g in group.split("|") if g.strip()}
        if options and not (options & called):
            return False
    return True


# ---------------------------------------------------------------- hallucination proxy

YEAR_MIN, YEAR_MAX = 1950, 2030
ENUM_RE = re.compile(r"(?im)^\s*(?:#+\s*)?(?:\*\*)?(?:step\s+\d+|\d+[.)])(?=\s|\*|:)|\bstep\s+\d+\b")


def strip_enumeration(text):
    """Remove list/step numbering ("1.", "2)", "Step 3") so CoT isn't penalised for it."""
    return ENUM_RE.sub(" ", text or "")


def _supported(value, decimals, pool, pool_sorted):
    tol = 0.5 * 10 ** (-decimals) + 1e-6  # anything that rounds to the stated value
    if pool.size and np.min(np.abs(pool - value)) <= tol:
        return True
    # differences between two tool numbers (e.g. "0.412 s faster")
    if decimals > 0 and 0 < pool_sorted.size <= 5000:
        targets = pool_sorted + abs(value)
        idx = np.clip(np.searchsorted(pool_sorted, targets), 1, pool_sorted.size - 1)
        diff = np.minimum(np.abs(pool_sorted[idx] - targets), np.abs(pool_sorted[idx - 1] - targets))
        if np.min(diff) <= tol:
            return True
    # unit conversions the model commonly does: s -> ms, fraction -> percent
    for scale in (1000.0, 100.0):
        if pool.size and np.min(np.abs(pool * scale - value)) <= tol * 1.0001:
            return True
    return False


def unsupported_numbers(response_text, tool_calls, question):
    """Returns (total_numbers_checked, unsupported_list)."""
    tool_text = " ".join(json.dumps(c.get("result"), default=str) for c in tool_calls)
    tool_text += " " + " ".join(json.dumps(c.get("args"), default=str) for c in tool_calls)
    pool_vals = [v for v, _ in extract_numbers(tool_text)]
    pool = np.array(pool_vals, dtype=float)
    pool_sorted = np.unique(pool)
    q_vals = {round(v, 6) for v, _ in extract_numbers(question)}

    checked, bad = 0, []
    for value, decimals in extract_numbers(strip_enumeration(response_text)):
        if decimals == 0 and YEAR_MIN <= value <= YEAR_MAX:
            continue  # years
        if round(value, 6) in q_vals:
            continue  # restating the question
        checked += 1
        if not _supported(value, decimals, pool, pool_sorted):
            bad.append(value)
    return checked, bad


def score(trace, row):
    called = [c["name"] for c in trace["tool_calls"]]
    total, bad = unsupported_numbers(trace["answer"], trace["tool_calls"], row["question"])
    return {
        "final_answer": final_answer(trace["answer"]),
        "correct": bool(trace["error"] is None and grade_answer(trace["answer"], row)),
        "tool_correct": tools_ok(called, row.get("expected_tools")),
        "any_tool_called": len(called) > 0,
        "tools_called": "|".join(called),
        "numbers_total": total,
        "numbers_unsupported": len(bad),
        "unsupported_values": "|".join(f"{v:g}" for v in bad),
        "hallucinated": len(bad) > 0,
    }
