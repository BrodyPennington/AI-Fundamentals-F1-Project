# Prompting Strategies for an F1 Strategy Agent

Benchmarks a Gemini tool-calling agent on 34 Formula 1 questions under three
system prompts (Baseline, Chain-of-Thought, Expert persona) and measures
accuracy, correct tool use, unsupported ("hallucinated") numbers and token cost.

F1 data comes from the free **Jolpica API** (api.jolpi.ca, the successor to
Ergast). It needs no account or key.

## Setup

```bash
pip install -r requirements.txt
cp env.example .env        # then paste your free key from https://aistudio.google.com/apikey
```

## Run it (in this order)

| Step | Command | What it does |
|---|---|---|
| 1 | `python main.py` | Sanity check: chat with the agent. Try "Who won the 2024 Bahrain GP?" |
| 2 | `python build_benchmark.py` | Downloads the race data (a few minutes the first time, then cached in `.jolpica_cache/`) and writes `benchmark.csv` with computed answers. **Spot-check 3-4 answers by hand.** |
| 3 | `python evaluate.py --limit 2` | Smoke test: 2 questions x 3 strategies |
| 4 | `python evaluate.py` | Full run: 34 x 3 = 102 agent runs. Resumable: stop/restart any time |
| 5 | `python analyze.py` | Tables + charts in `results/` |

Try a strategy by hand: `PROMPT_STRATEGY=cot python main.py`
(PowerShell: `$env:PROMPT_STRATEGY="cot"; python main.py`).

## Free-tier quota planning

**Gemini:** each agent run makes 2-3 model requests, so the full experiment is
about **210-310 requests**. Free-tier limits are per model and change often;
check yours in AI Studio -> *Usage & limits*. If the daily quota runs out,
`evaluate.py` saves progress and exits. Then wait for the midnight-Pacific
reset, or switch to another free model (`GEMINI_MODEL=gemini-2.5-flash-lite`).
Set `GEMINI_RPM` at or below your per-minute limit.

**Jolpica:** about 4 requests/second and 500/hour. The tools wait between requests
and cache every response on disk, so after `build_benchmark.py` has run once,
the evaluation hardly touches the API. Lap times for one race take 10-15
requests (they come 100 records per page).

## Data notes (worth a sentence in the presentation)

- **No tire compounds.** Jolpica has lap times and pit stops but not compounds, so a
  **stint** is the run of laps between pit stops, and degradation is fitted per stint.
- **Only race laps.** There's no lap-by-lap qualifying or practice data. Qualifying
  uses the official Q1/Q2/Q3 times; a driver's "best qualifying lap" is the fastest of those three.
- **Clean laps** (used for pace, degradation and t-tests) exclude lap 1, pit in- and
  out-laps, and laps slower than 107% of the race's fastest lap (safety car / VSC).
- **Degradation slope** includes fuel burn (the car gets about 0.03-0.06 s/lap faster as fuel burns off), so
  slopes can be small or negative. It's consistent across strategies, which is what matters here.
- **Pit stop duration** is total time in the pit lane, not stationary time.
- Race names can be a GP name ("Italian"), a circuit or city ("Monza"), a country
  ("Spain") or a round number. Ambiguous names such as "Italy", which has two races, return an error asking to be more specific.

## Pit strategy simulator (`simulate_pit_strategy`)

1. **Fits a model to the race's real laps:** `lap_time = driver_offset + fuel x lap + degradation x tire_age`,
   least squares over every driver's clean laps.
2. **Measures pit loss:** median over all stops of (in-lap + out-lap - 2 x that driver's median clean lap).
3. **Searches every plan** with 1 to `max_stops` stops (each stint at least `min_stint_laps`), scoring
   time lost = degradation x tire age summed over laps + pit loss x stops.
4. **Returns** the best pit laps per stop count, the gap to the best plan, a recommendation, and what the
   top 5 actually did. That makes "did the teams get it right?" an easy slide.

What-if overrides: `pit_loss_s`, `deg_s_per_lap`. Example prompts:
- `Plan the optimal pit strategy for the 2024 Hungarian Grand Prix and compare it to what the top 5 actually did.`
- `For the 2024 Bahrain GP, at what tire degradation rate does a two-stop become faster than a one-stop?`

Limits: one degradation rate for all tires (no compounds), linear wear (no "cliff"), and no traffic or safety cars.

## Files

| File | Role |
|---|---|
| `formulaData.py` | F1 tools on Jolpica: results, qualifying, laps, pit stops, stints, degradation, t-tests, standings, strategy simulator |
| `tools.py` | Tool schemas -> Gemini format, safe tool executor |
| `llm_client.py` | Gemini client: throttling, retries, quota detection |
| `agent.py` | Multi-step tool loop with full trace (tools, tokens, latency) |
| `ai.py`, `main.py` | Interactive CLI |
| `prompts.py` | The three strategies; shared tool context + answer format |
| `build_benchmark.py` | 34 questions in 8 categories; answers computed from data |
| `grading.py` | Accuracy, tool correctness, unsupported-number detection |
| `evaluate.py` | Runs everything, logs `results/runs.jsonl` + `results.csv` |
| `analyze.py` | Summary, per-category, McNemar tests, failures, charts |

## Changes from the original FastF1/Claude version

- **Gemini instead of Claude**, with a multi-step tool loop. The old `chat()` allowed one
  round of tools, then read `content[0]["text"]`. That crashed if the model wanted a second tool.
- **Jolpica instead of FastF1.** FastF1 3.9+ requires a paid F1TV login.
  The lap tools no longer take a `session_type` (only race laps exist).
- **New tools:** `get_stint_summary`, `get_pit_stops`, and `simulate_pit_strategy` (the pit strategy simulator from the proposal).
- `compare_drivers` now pairs laps by lap number. The old version paired them by row, which drifted when a lap was missing.

## Method notes

- **Same everything except the prompt.** All three prompts share the tool
  description and the required `FINAL ANSWER:` line. Temperature is 0, and Gemini's
  built-in "thinking" is turned off so it doesn't silently do its own CoT in every condition.
- **Ground truth** comes from the same data functions the tools use, so the
  benchmark tests whether the agent *picks the right tool and reads it correctly*.
- **Hallucination proxy.** A number in the response counts as unsupported if it can't
  be matched (at the precision written) to any tool output. A match can be direct, a difference of two
  tool numbers, or an s->ms or %-scale conversion. Years, step numbering and
  numbers from the question are ignored. Other derived numbers (averages the model computes
  itself, for example) are still flagged, so treat the result as an upper bound.
- **Statistics.** With n = 34 per arm, use the 95% Wilson intervals and the paired
  exact McNemar test in `mcnemar.csv` before calling a difference real. Gaps of about 10 percentage points
  are usually not significant at this size. `--repeats 3` helps if quota allows.
