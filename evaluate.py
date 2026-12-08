"""Run every benchmark question under every prompting strategy and log results.

    python evaluate.py                       # all questions x all strategies
    python evaluate.py --limit 3             # quick smoke test
    python evaluate.py --strategies cot      # one strategy only
    python evaluate.py --repeats 3           # repeat each run (variance estimate)

Results are appended to results/runs.jsonl as each run finishes, so the script
can be stopped and restarted at any time (finished runs are skipped). This
matters on the free tier: if the daily request quota runs out, the script
saves progress and exits; run it again after the quota resets (midnight
Pacific) or with a different GEMINI_MODEL.

At the end it writes results/results.csv (one row per run) for analyze.py.
"""
import argparse
import json
import os
import random

import pandas as pd

import llm_client
from agent import run_agent
from grading import score
from prompts import STRATEGIES


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[(r["id"], r["strategy"], r.get("repeat", 0), r["model"])] = r
    return done


def to_csv(jsonl_path, csv_path):
    rows = list(load_done(jsonl_path).values())
    if not rows:
        return None
    flat = [{k: v for k, v in r.items() if k not in ("tool_trace",)} for r in rows]
    df = pd.DataFrame(flat).sort_values(["model", "id", "strategy", "repeat"])
    df.to_csv(csv_path, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--retry-errors", action="store_true", help="re-run runs that ended in an error")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jsonl = os.path.join(args.out, "runs.jsonl")
    bench = pd.read_csv(args.benchmark, dtype=str).fillna("")
    if args.limit:
        bench = bench.head(args.limit)

    done = load_done(jsonl)
    model = llm_client.MODEL

    jobs = []
    for rep in range(args.repeats):
        for _, row in bench.iterrows():
            order = list(args.strategies)
            random.Random(f"{row['id']}-{rep}").shuffle(order)  # avoid order effects, reproducibly
            for strat in order:
                prev = done.get((row["id"], strat, rep, model))
                if prev and not (args.retry_errors and prev.get("error")):
                    continue
                jobs.append((rep, row, strat))

    print(f"Model {model} | {len(bench)} questions x {len(args.strategies)} strategies x "
          f"{args.repeats} repeat(s) | {len(jobs)} runs to do")

    try:
        for n, (rep, row, strat) in enumerate(jobs, 1):
            trace = run_agent(row["question"], STRATEGIES[strat], model=model)
            s = score(trace, row)
            record = {
                "id": row["id"], "category": row["category"], "strategy": strat,
                "repeat": rep, "model": model,
                "question": row["question"], "truth": row["answer"],
                **s,
                "llm_calls": trace["llm_calls"], "n_tool_calls": len(trace["tool_calls"]),
                "input_tokens": trace["input_tokens"], "output_tokens": trace["output_tokens"],
                "thinking_tokens": trace["thinking_tokens"], "total_tokens": trace["total_tokens"],
                "latency_s": trace["latency_s"], "error": trace["error"],
                "response": trace["answer"],
                "tool_trace": [{"name": c["name"], "args": c["args"]} for c in trace["tool_calls"]],
            }
            with open(jsonl, "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
            mark = "OK " if s["correct"] else ("ERR" if trace["error"] else "X  ")
            print(f"[{n}/{len(jobs)}] {mark} {row['id']} {strat:8s} -> {s['final_answer'][:50]!r} "
                  f"(truth {row['answer']}) tools={s['tools_called'] or '-'} tok={trace['total_tokens']}"
                  + (f" error={trace['error'][:80]}" if trace["error"] else ""))
    except llm_client.DailyQuotaExceeded as e:
        print("\nDaily free-tier quota reached. Progress is saved; run this again after the "
              "quota resets (midnight Pacific) or set GEMINI_MODEL to another free model.\n"
              f"Details: {str(e)[:300]}")
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; run again to continue.")

    df = to_csv(jsonl, os.path.join(args.out, "results.csv"))
    if df is not None:
        print(f"\nWrote {len(df)} runs to {args.out}/results.csv")
        print(df.groupby(["model", "strategy"])[["correct", "tool_correct", "hallucinated", "total_tokens"]]
                .mean().round(3).to_string())


if __name__ == "__main__":
    main()
