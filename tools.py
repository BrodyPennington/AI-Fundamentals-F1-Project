"""Tool schemas (same JSON-schema format as before) + the name -> function map.

Gemini accepts these JSON schemas directly via `parameters_json_schema`.
Data now comes from Jolpica, which only has race laps, so the lap tools no
longer take a session_type, and stints are split at pit stops (no compounds).
"""
from google.genai import types

import formulaData as fd

_YEAR = {"type": "integer", "description": "The season year, e.g. 2024"}
_RACE = {"type": "string", "description": "The name of the Grand Prix, e.g. 'Monaco'"}
_DRIVER = {"type": "string", "description": "Driver's three letter abbreviation, e.g. 'VER', 'HAM', 'LEC'"}

def _obj(props, required):
    return {"type": "object", "properties": props, "required": required}


_YR = {"year": _YEAR, "race": _RACE}
_TWO = {**_YR, "driver1": _DRIVER, "driver2": _DRIVER}

TOOL_SCHEMAS = [
    {
        "name": "get_qualifying_results",
        "description": "Get the qualifying results for a Formula 1 race: official position, Q1/Q2/Q3 times and each driver's best qualifying lap.",
        "input_schema": _obj(_YR, ["year", "race"]),
    },
    {
        "name": "get_race_results",
        "description": "Get the final race results for a Formula 1 Grand Prix: finishing positions, drivers, teams, grid position, laps completed, status and points scored.",
        "input_schema": _obj(_YR, ["year", "race"]),
    },
    {
        "name": "get_driver_laps",
        "description": "Get every race lap time for one driver, with position, stint number (stints are split at pit stops) and whether the lap is a clean lap.",
        "input_schema": _obj({**_YR, "driver": _DRIVER}, ["year", "race", "driver"]),
    },
    {
        "name": "compare_drivers",
        "description": "Compare two drivers' race lap times lap by lap, with the time difference on each lap (negative = driver1 faster).",
        "input_schema": _obj(_TWO, ["year", "race", "driver1", "driver2"]),
    },
    {
        "name": "get_fastest_lap",
        "description": "Get the single fastest lap of a race ('R') or qualifying ('Q'): which driver set it, the lap time and, for races, the lap number.",
        "input_schema": _obj({**_YR, "session_type": {"type": "string", "description": "'R' for race or 'Q' for qualifying"}},
                             ["year", "race", "session_type"]),
    },
    {
        "name": "get_driver_standings",
        "description": "Get the Formula 1 drivers championship standings for a full season, showing points and wins.",
        "input_schema": _obj({"year": _YEAR}, ["year"]),
    },
    {
        "name": "get_constructor_standings",
        "description": "Get the Formula 1 constructors championship standings for a full season, showing points and wins per team.",
        "input_schema": _obj({"year": _YEAR}, ["year"]),
    },
    {
        "name": "compare_drivers_stats",
        "description": "Statistically compare two drivers' clean race lap times using a t-test. Returns mean, std deviation, p-value (significant if p < 0.05) and a per-stint breakdown.",
        "input_schema": _obj(_TWO, ["year", "race", "driver1", "driver2"]),
    },
    {
        "name": "plot_driver_comparison",
        "description": "Generate and save a box plot comparing two drivers' clean race lap times, stint by stint.",
        "input_schema": _obj(_TWO, ["year", "race", "driver1", "driver2"]),
    },
    {
        "name": "analyze_tire_degradation",
        "description": "Analyze how a driver's clean lap times change over each stint (stints are split at pit stops) using linear regression. Returns the degradation rate in seconds per lap for each stint.",
        "input_schema": _obj({**_YR, "driver": _DRIVER}, ["year", "race", "driver"]),
    },
    {
        "name": "get_stint_summary",
        "description": (
            "Get every driver's race stints (split at pit stops): start/end lap, stint length, number of clean laps "
            "and average clean-lap time in seconds, plus pit stops per driver. Stints with fewer than 5 clean laps "
            "have no average."
        ),
        "input_schema": _obj(_YR, ["year", "race"]),
    },
    {
        "name": "get_pit_stops",
        "description": "Get every pit stop in a race: driver, stop number, lap and pit-lane duration in seconds, plus the number of stops per driver.",
        "input_schema": _obj(_YR, ["year", "race"]),
    },
    {
        "name": "simulate_pit_strategy",
        "description": (
            "Pit strategy simulator. Fits a model to a race's real lap data (pit-lane time loss, tire "
            "degradation per lap of tire age, fuel effect), then searches every 1- to max_stops-stop plan and "
            "returns the best pit laps for each, the time lost vs the best plan, a recommended strategy, and "
            "what the top 5 finishers actually did. Use it to plan or evaluate a strategy. Optional overrides "
            "allow what-if scenarios (e.g. higher degradation or a slower pit lane)."
        ),
        "input_schema": _obj({
            **_YR,
            "max_stops": {"type": "integer", "description": "Most stops to consider, 1-4 (default 3)"},
            "pit_loss_s": {"type": "number", "description": "Optional what-if: seconds lost per pit stop"},
            "deg_s_per_lap": {"type": "number", "description": "Optional what-if: seconds lost per lap of tire age"},
            "min_stint_laps": {"type": "integer", "description": "Shortest allowed stint (default 8)"},
        }, ["year", "race"]),
    },
]

FUNCTION_MAP = {
    "get_qualifying_results": fd.get_qualifying_results,
    "get_race_results": fd.get_race_results,
    "get_driver_laps": fd.get_driver_laps,
    "compare_drivers": fd.compare_drivers,
    "get_fastest_lap": fd.get_fastest_lap,
    "get_driver_standings": fd.get_driver_standings,
    "get_constructor_standings": fd.get_constructor_standings,
    "compare_drivers_stats": fd.compare_drivers_stats,
    "plot_driver_comparison": fd.plot_driver_comparison,
    "analyze_tire_degradation": fd.analyze_tire_degradation,
    "get_stint_summary": fd.get_stint_summary,
    "get_pit_stops": fd.get_pit_stops,
    "simulate_pit_strategy": fd.simulate_pit_strategy,
}


def gemini_tools():
    """Convert the schemas above into a Gemini Tool object."""
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters_json_schema=t["input_schema"],
                )
                for t in TOOL_SCHEMAS
            ]
        )
    ]


def run_tool(name, args):
    """Execute a tool call safely. Always returns something JSON-serialisable."""
    if name not in FUNCTION_MAP:
        return {"error": f"Unknown tool '{name}'"}
    args = dict(args or {})
    if "year" in args:
        try:
            args["year"] = int(args["year"])  # models sometimes send 2024.0
        except (TypeError, ValueError):
            pass
    try:
        return FUNCTION_MAP[name](**args)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{name} failed: {e}"}