"""Build benchmark.csv: ~30 F1 questions whose answers are computed from Jolpica data.

Run once (needs internet the first time; afterwards .jolpica_cache/ is used):
    python build_benchmark.py

Ground truth uses the same data functions the agent's tools use, so a question
is answerable exactly when the agent picks the right tool and reads it
correctly - which is what the prompting experiment is meant to measure.
Some questions fill in driver names from the data (e.g. "the race winner"),
so the text is always consistent with the answer.

Columns: id, category, question, answer_type, answer, aliases, tolerance,
         expected_tools, notes
  answer_type: driver | team | text | yesno | integer | number
  aliases:     other accepted spellings, '|'-separated
  tolerance:   absolute tolerance for 'number' answers
  expected_tools: 'a;b|c' = tool a AND (b or c) must be called
"""
import sys

import pandas as pd

import formulaData as fd


class Skip(Exception):
    pass


QUESTIONS = []


def question(category, expected_tools):
    def deco(fn):
        QUESTIONS.append((category, expected_tools, fn))
        return fn
    return deco


# ---------------------------------------------------------------- helpers

def _check(result):
    if isinstance(result, dict) and "error" in result:
        raise Skip(result["error"])
    return result


def race_results(year, race):
    return _check(fd.get_race_results(year, race))


def finisher(year, race, position):
    for r in race_results(year, race):
        if r["position"] == position:
            return r
    raise Skip(f"no classified P{position}")


def _driver_info(year, race, code):
    for info in fd._drivers(year, race).values():
        if info["code"] == code:
            return info
    return None


def driver_aliases(year, race, code):
    info = _driver_info(year, race, code)
    return f"{info['family']}|{info['name']}" if info else ""


def full_name(year, race, code):
    info = _driver_info(year, race, code)
    return info["name"] if info else code


TEAM_ALIASES = {
    "Red Bull": ["Red Bull Racing", "Red Bull"],
    "Red Bull Racing": ["Red Bull"],
    "Ferrari": ["Scuderia Ferrari"],
    "Mercedes": ["Mercedes-AMG", "Mercedes AMG"],
    "Aston Martin": ["Aston Martin Aramco"],
}


def team_aliases(name):
    return "|".join(TEAM_ALIASES.get(name, []))


def unique_min(items, key):
    items = sorted(items, key=key)
    if len(items) > 1 and abs(key(items[0]) - key(items[1])) < 1e-9:
        raise Skip("tie for first place")
    return items[0]


def gp(race):
    return f"{race} Grand Prix"


# ---------------------------------------------------------------- race results

@question("race_results", "get_race_results")
def _():
    w = finisher(2024, "Bahrain", 1)
    return dict(question="Who won the 2024 Bahrain Grand Prix?",
                answer_type="driver", answer=w["abbreviation"],
                aliases=driver_aliases(2024, "Bahrain", w["abbreviation"]))


@question("race_results", "get_race_results")
def _():
    p = finisher(2023, "Spanish", 3)
    return dict(question="Which driver finished third in the 2023 Spanish Grand Prix?",
                answer_type="driver", answer=p["abbreviation"],
                aliases=driver_aliases(2023, "Spanish", p["abbreviation"]))


@question("race_results", "get_race_results")
def _():
    p = finisher(2024, "Hungarian", 2)
    return dict(question="How many championship points did the driver who finished second at the 2024 Hungarian Grand Prix score in that race?",
                answer_type="integer", answer=int(round(p["points"])))


@question("race_results", "get_race_results")
def _():
    w = finisher(2024, "Italian", 1)
    return dict(question="Which team won the 2024 Italian Grand Prix?",
                answer_type="team", answer=w["team"], aliases=team_aliases(w["team"]))


@question("race_results", "get_race_results")
def _():
    p = finisher(2023, "Bahrain", 10)
    return dict(question="Who finished 10th, taking the last points-paying position, at the 2023 Bahrain Grand Prix?",
                answer_type="driver", answer=p["abbreviation"],
                aliases=driver_aliases(2023, "Bahrain", p["abbreviation"]))


# ---------------------------------------------------------------- qualifying

def quali(year, race):
    return _check(fd.get_qualifying_results(year, race))


def secs(laptime):
    m, s = laptime.split(":")
    return round(int(m) * 60 + float(s), 3)


def quali_by_best(year, race):
    q = [x for x in quali(year, race) if x["best_lap_s"]]
    return sorted(q, key=lambda x: x["best_lap_s"])


@question("qualifying", "get_qualifying_results|get_fastest_lap")
def _():
    q = quali_by_best(2024, "Monaco")
    return dict(question="Who set the fastest lap in qualifying for the 2024 Monaco Grand Prix?",
                answer_type="driver", answer=q[0]["driver"],
                aliases=driver_aliases(2024, "Monaco", q[0]["driver"]))


@question("qualifying", "get_qualifying_results|get_fastest_lap")
def _():
    q = quali_by_best(2023, "Japanese")
    return dict(question="What was the fastest lap time set in qualifying for the 2023 Japanese Grand Prix?",
                answer_type="number", answer=q[0]["best_lap_s"], tolerance=0.01,
                notes=f"= {q[0]['best_lap']} by {q[0]['driver']}; answer stored in seconds")


@question("qualifying", "get_qualifying_results|get_fastest_lap")
def _():
    q = quali_by_best(2024, "British")
    return dict(question="Which driver set the fastest qualifying lap at the 2024 British Grand Prix?",
                answer_type="driver", answer=q[0]["driver"],
                aliases=driver_aliases(2024, "British", q[0]["driver"]))


@question("qualifying", "get_qualifying_results")
def _():
    q = quali_by_best(2024, "Bahrain")
    gap = round(q[1]["best_lap_s"] - q[0]["best_lap_s"], 3)
    return dict(question="In qualifying for the 2024 Bahrain Grand Prix, by how many seconds was the fastest driver's best lap quicker than the second-fastest driver's best lap?",
                answer_type="number", answer=gap, tolerance=0.002,
                notes=f"{q[0]['driver']} {q[0]['best_lap']} vs {q[1]['driver']} {q[1]['best_lap']}")


# ---------------------------------------------------------------- fastest race lap

def fastest(year, race):
    return _check(fd.get_fastest_lap(year, race, "R"))


@question("fastest_lap", "get_fastest_lap")
def _():
    f = fastest(2024, "Spanish")
    return dict(question="Who set the fastest lap of the race at the 2024 Spanish Grand Prix?",
                answer_type="driver", answer=f["driver"],
                aliases=driver_aliases(2024, "Spanish", f["driver"]))


@question("fastest_lap", "get_fastest_lap")
def _():
    f = fastest(2023, "Abu Dhabi")
    return dict(question="On which lap number was the fastest lap of the 2023 Abu Dhabi Grand Prix race set?",
                answer_type="integer", answer=int(f["lap_number"]),
                notes=f"{f['driver']} {f['lap_time']}")


@question("fastest_lap", "get_fastest_lap")
def _():
    f = fastest(2024, "Austrian")
    return dict(question="What was the fastest lap time of the 2024 Austrian Grand Prix race?",
                answer_type="number", answer=secs(f["lap_time"]), tolerance=0.01,
                notes=f"= {f['lap_time']} by {f['driver']}; answer stored in seconds")


@question("fastest_lap", "get_fastest_lap")
def _():
    f = fastest(2024, "Abu Dhabi")
    return dict(question="Which driver set the fastest lap during the 2024 Abu Dhabi Grand Prix race?",
                answer_type="driver", answer=f["driver"],
                aliases=driver_aliases(2024, "Abu Dhabi", f["driver"]))


# ---------------------------------------------------------------- standings

@question("standings", "get_driver_standings")
def _():
    s = _check(fd.get_driver_standings(2023))
    return dict(question="How many points did the 2023 Formula 1 World Drivers' Champion finish the season with?",
                answer_type="integer", answer=int(round(s[0]["points"])), notes=s[0]["driver"])


@question("standings", "get_constructor_standings")
def _():
    s = _check(fd.get_constructor_standings(2024))
    return dict(question="How many races did the 2024 Constructors' Champion win that season?",
                answer_type="integer", answer=int(s[0]["wins"]), notes=s[0]["constructor"])


@question("standings", "get_driver_standings")
def _():
    s = _check(fd.get_driver_standings(2024))[2]
    family = s["driver"].split(" ", 1)[-1]
    return dict(question="Which driver finished third in the 2024 Drivers' Championship?",
                answer_type="driver", answer=s["code"] or family,
                aliases=f"{family}|{s['driver']}")


@question("standings", "get_constructor_standings")
def _():
    s = _check(fd.get_constructor_standings(2023))[1]
    return dict(question="Which team finished second in the 2023 Constructors' Championship?",
                answer_type="team", answer=s["constructor"], aliases=team_aliases(s["constructor"]))


# ---------------------------------------------------------------- tire degradation (per stint)

ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}


def deg(year, race, code):
    d = _check(fd.analyze_tire_degradation(year, race, code))["stints"]
    if not d:
        raise Skip(f"no stint with enough clean laps for {code}")
    return {int(k.split("_")[1]): v for k, v in d.items()}


def deg_question(year, race, position):
    p = finisher(year, race, position)
    d = deg(year, race, p["abbreviation"])
    stint, info = max(d.items(), key=lambda kv: kv[1]["laps_analyzed"])
    role = {1: "the race winner", 2: "the runner-up", 3: "the third-place finisher"}[position]
    return dict(
        question=(f"Using a linear fit of his clean laps, what was {p['driver']}'s tire degradation rate "
                  f"during his {ORDINAL.get(stint, f'#{stint}')} stint at the {year} {gp(race)}, in seconds per lap?"),
        answer_type="number", answer=info["degradation_per_lap"], tolerance=0.001,
        notes=f"{p['abbreviation']} ({role}), stint {stint}, laps {info['first_lap']}-{info['last_lap']}",
    )


@question("tire_degradation", "analyze_tire_degradation")
def _():
    return deg_question(2024, "Bahrain", 1)


@question("tire_degradation", "analyze_tire_degradation")
def _():
    return deg_question(2023, "Spanish", 1)


@question("tire_degradation", "analyze_tire_degradation")
def _():
    return deg_question(2024, "Hungarian", 2)


@question("tire_degradation", "analyze_tire_degradation")
def _():
    return deg_question(2024, "Italian", 1)


@question("tire_degradation", "analyze_tire_degradation")
def _():
    for year, race in [(2024, "Bahrain"), (2023, "Spanish"), (2024, "Spanish"), (2023, "Abu Dhabi")]:
        try:
            w = finisher(year, race, 1)
            d = deg(year, race, w["abbreviation"])
        except Skip:
            continue
        if len(d) >= 2:
            ranked = sorted(d.items(), key=lambda kv: kv[1]["degradation_per_lap"])
            (s1, i1), (s2, i2) = ranked[-2:]
            if abs(i1["degradation_per_lap"] - i2["degradation_per_lap"]) < 0.002:
                continue  # too close to call
            return dict(
                question=(f"At the {year} {gp(race)}, in which stint (1, 2, 3, ...) did race winner "
                          f"{w['driver']} have the highest tire degradation rate in seconds per lap?"),
                answer_type="integer", answer=s2,
                notes=str({k: v["degradation_per_lap"] for k, v in d.items()}))
    raise Skip("no race where the winner had 2+ analysable stints with a clear difference")


# ---------------------------------------------------------------- driver comparison

def cmp(year, race, pa, pb):
    a, b = finisher(year, race, pa), finisher(year, race, pb)
    s = _check(fd.compare_drivers_stats(year, race, a["abbreviation"], b["abbreviation"]))
    return a, b, s


@question("driver_comparison", "compare_drivers_stats")
def _():
    a, b, s = cmp(2024, "Bahrain", 1, 2)
    return dict(question=(f"At the 2024 Bahrain Grand Prix, was the difference in clean-lap race pace between "
                          f"{a['driver']} and {b['driver']} statistically significant at p < 0.05?"),
                answer_type="yesno", answer="Yes" if s["significant"] else "No", notes=f"p={s['p_value']}")


@question("driver_comparison", "compare_drivers_stats")
def _():
    a, b, s = cmp(2023, "Spanish", 1, 2)
    diff = round(abs(s["driver1_mean"] - s["driver2_mean"]), 3)
    return dict(question=(f"At the 2023 Spanish Grand Prix, how many seconds per lap separated the mean clean "
                          f"race lap times of {a['driver']} and {b['driver']}?"),
                answer_type="number", answer=diff, tolerance=0.002,
                notes=f"{s['driver1_mean']} vs {s['driver2_mean']}")


@question("driver_comparison", "compare_drivers_stats")
def _():
    a, b, s = cmp(2024, "Austrian", 1, 2)
    if s["driver1_mean"] == s["driver2_mean"]:
        raise Skip("identical means")
    faster = a if s["driver1_mean"] < s["driver2_mean"] else b
    return dict(question=(f"At the 2024 Austrian Grand Prix, who had the faster mean clean race lap time: "
                          f"{a['driver']} or {b['driver']}?"),
                answer_type="driver", answer=faster["abbreviation"],
                aliases=driver_aliases(2024, "Austrian", faster["abbreviation"]),
                notes=f"{s['driver1_mean']} vs {s['driver2_mean']}")


@question("driver_comparison", "compare_drivers_stats")
def _():
    a, b, s = cmp(2024, "Italian", 1, 3)
    return dict(question=(f"At the 2024 Italian Grand Prix, was the difference in clean-lap race pace between "
                          f"{a['driver']} and {b['driver']} statistically significant at p < 0.05?"),
                answer_type="yesno", answer="Yes" if s["significant"] else "No", notes=f"p={s['p_value']}")


# ---------------------------------------------------------------- stints / strategy

def stints(year, race):
    return _check(fd.get_stint_summary(year, race))["stints"]


def fastest_stint(year, race, stint_no=None):
    s = [x for x in stints(year, race) if x["avg_lap_time_s"] is not None
         and (stint_no is None or x["stint"] == stint_no)]
    if not s:
        raise Skip("no stints with enough clean laps")
    return unique_min(s, key=lambda x: x["avg_lap_time_s"])


@question("strategy", "get_stint_summary")
def _():
    best = fastest_stint(2024, "Bahrain")
    return dict(question=("Which driver had the fastest average clean-lap pace over a single stint at the 2024 "
                          "Bahrain Grand Prix (stints with at least 5 clean laps)?"),
                answer_type="driver", answer=best["driver"],
                aliases=driver_aliases(2024, "Bahrain", best["driver"]),
                notes=f"stint {best['stint']}, avg {best['avg_lap_time_s']} s, laps {best['start_lap']}-{best['end_lap']}")


@question("strategy", "get_race_results;get_pit_stops|get_stint_summary|get_driver_laps")
def _():
    w = finisher(2024, "Hungarian", 1)
    p = _check(fd.get_pit_stops(2024, "Hungarian"))
    n = p["stops_per_driver"].get(w["abbreviation"], 0)
    return dict(question="How many pit stops did the winner of the 2024 Hungarian Grand Prix make?",
                answer_type="integer", answer=n, notes=w["abbreviation"])


@question("strategy", "get_stint_summary")
def _():
    best = fastest_stint(2023, "Abu Dhabi", stint_no=1)
    return dict(question=("Which driver had the fastest average clean-lap pace in their first stint at the 2023 "
                          "Abu Dhabi Grand Prix (stints with at least 5 clean laps)?"),
                answer_type="driver", answer=best["driver"],
                aliases=driver_aliases(2023, "Abu Dhabi", best["driver"]),
                notes=f"avg {best['avg_lap_time_s']} s")


@question("strategy", "get_stint_summary|get_pit_stops")
def _():
    longest = unique_min(stints(2024, "Italian"), key=lambda x: -x["stint_laps"])
    return dict(question="Which driver completed the longest single stint (most laps without pitting) at the 2024 Italian Grand Prix?",
                answer_type="driver", answer=longest["driver"],
                aliases=driver_aliases(2024, "Italian", longest["driver"]),
                notes=f"{longest['stint_laps']} laps, stint {longest['stint']}")


@question("strategy", "get_pit_stops")
def _():
    p = [x for x in _check(fd.get_pit_stops(2024, "Italian"))["pit_stops"] if x["duration_s"]]
    best = unique_min(p, key=lambda x: x["duration_s"])
    return dict(question="Which driver had the shortest pit stop (time in the pit lane) at the 2024 Italian Grand Prix?",
                answer_type="driver", answer=best["driver"],
                aliases=driver_aliases(2024, "Italian", best["driver"]),
                notes=f"{best['duration_s']} s on lap {best['lap']}")


@question("strategy", "get_stint_summary")
def _():
    best = fastest_stint(2023, "Spanish")
    return dict(question=("At the 2023 Spanish Grand Prix, what was the average clean-lap time, in seconds, of the "
                          "fastest single stint by any driver (stints with at least 5 clean laps)?"),
                answer_type="number", answer=best["avg_lap_time_s"], tolerance=0.01,
                notes=f"{best['driver']} stint {best['stint']}")


# ---------------------------------------------------------------- strategy planning (simulator)

@question("strategy_planning", "simulate_pit_strategy")
def _():
    r = _check(fd.simulate_pit_strategy(2024, "Hungarian"))
    best = r["recommended"]
    second = sorted(x["gap_to_best_s"] for x in r["strategies"])[1]
    if second < 1.0:
        raise Skip("top two strategies within 1 s: too close to call")
    return dict(question=("Using the pit strategy simulator with its default settings, how many pit stops does the "
                          "fastest strategy for the 2024 Hungarian Grand Prix use?"),
                answer_type="integer", answer=best["stops"],
                notes=f"pit laps {best['pit_laps']}, next best +{second} s")


@question("strategy_planning", "simulate_pit_strategy")
def _():
    r = _check(fd.simulate_pit_strategy(2023, "Spanish", max_stops=2))
    two = next(x for x in r["strategies"] if x["stops"] == 2)
    return dict(question=("Using the pit strategy simulator with its default settings for the 2023 Spanish Grand "
                          "Prix, on which lap should the first stop of the best two-stop strategy be made?"),
                answer_type="integer", answer=two["pit_laps"][0],
                notes=f"pit laps {two['pit_laps']}")


# ---------------------------------------------------------------- main

def main(out="benchmark.csv"):
    rows, skipped = [], []
    for i, (category, expected, fn) in enumerate(QUESTIONS, 1):
        qid = f"Q{i:02d}"
        try:
            row = fn()
        except Skip as e:
            skipped.append((qid, category, str(e)))
            print(f"  SKIP {qid} ({category}): {e}")
            continue
        except Exception as e:
            skipped.append((qid, category, repr(e)))
            print(f"  FAIL {qid} ({category}): {e!r}")
            continue
        row = {"id": qid, "category": category, "expected_tools": expected,
               "aliases": "", "tolerance": "", "notes": "", **row}
        rows.append(row)
        print(f"  {qid} [{category}] {row['question']}\n       -> {row['answer']}")

    cols = ["id", "category", "question", "answer_type", "answer", "aliases",
            "tolerance", "expected_tools", "notes"]
    pd.DataFrame(rows)[cols].to_csv(out, index=False)
    print(f"\nWrote {len(rows)} questions to {out} ({len(skipped)} skipped).")
    print("Spot-check a few answers by hand before running the evaluation.")
    return rows, skipped


if __name__ == "__main__":
    main(*(sys.argv[1:2]))