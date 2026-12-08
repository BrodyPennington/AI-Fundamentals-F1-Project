"""Re-grade finished runs with the current grading.py, without calling Gemini again.

    python rescore.py        # rewrites results/runs.jsonl scores and results/results.csv
    python analyze.py        # then rebuild the charts

The agent's replies and tool calls are already logged in results/runs.jsonl.
This re-runs each logged tool call (answered from .jolpica_cache/, so almost
no network) to get the tool outputs back, then scores every run again.
A copy of the old log is kept as results/runs.jsonl.bak.
"""
import json
import os
import shutil

import pandas as pd

from evaluate import to_csv
from grading import score
from tools import run_tool

OUT = "results"
JSONL = os.path.join(OUT, "runs.jsonl")


def main():
    bench = pd.read_csv("benchmark.csv", dtype=str).fillna("")
    rows = {r["id"]: r for _, r in bench.iterrows()}
    shutil.copy(JSONL, JSONL + ".bak")

    records, changed = [], 0
    with open(JSONL) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            calls = [{"name": c["name"], "args": c["args"],
                      "result": json.loads(json.dumps(run_tool(c["name"], c["args"]), default=str))}
                     for c in rec.get("tool_trace", [])]
            trace = {"answer": rec.get("response") or "", "tool_calls": calls, "error": rec.get("error")}
            new = score(trace, rows[rec["id"]])
            if any(rec.get(k) != v for k, v in new.items()):
                changed += 1
            rec.update(new)
            records.append(rec)

    with open(JSONL, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, default=str) + "\n")
    to_csv(JSONL, os.path.join(OUT, "results.csv"))
    print(f"Re-scored {len(records)} runs ({changed} changed). Now run: python analyze.py")


if __name__ == "__main__":
    main()
