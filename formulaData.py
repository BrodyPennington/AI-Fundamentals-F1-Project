"""
F1 data tools, backed by the free Jolpica API (https://api.jolpi.ca, the
successor to Ergast). No account or key needed.

Jolpica has race results, qualifying, lap-by-lap race times, pit stops and
standings - but NO tire compounds. So:
  * a "stint" is the run of laps between pit stops (stint 1 = start to first stop)
  * tire degradation is fitted per stint instead of per compound
  * only race laps exist (no lap-by-lap qualifying or practice data)

"Clean laps" (used for pace, degradation and t-tests) exclude:
  lap 1, pit in-laps, pit out-laps, and any lap slower than 107% of the race's
  fastest lap (this removes safety-car and VSC laps).

Every response is cached on disk in .jolpica_cache/, so each race is only
downloaded once. Jolpica allows ~4 requests/second and ~500/hour.
"""
import datetime as _dt
import difflib
import hashlib
import json
import os
import re
import time

import matplotlib
matplotlib.use("Agg")  # no GUI windows during batch evaluation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats

try:  # load the Gemini settings etc. from .env
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

BASE_URL = "https://api.jolpi.ca/ergast/f1"
CACHE_DIR = os.getenv("JOLPICA_CACHE_DIR", ".jolpica_cache")
MIN_GAP_S = 0.3          # stay under Jolpica's burst limit
CLEAN_LAP_FACTOR = 1.07  # laps slower than 107% of the fastest race lap are not "clean"
MIN_STINT_CLEAN_LAPS = 5

_last_request = 0.0
_memo = {}


class DataError(Exception):
    pass


def _err(e):
    return {"error": str(e)}


# ----------------------------------------------------------------------------
# HTTP + cache
# ----------------------------------------------------------------------------

def _http_get(url, params):
    """Single GET with polite throttling and retry on 429/5xx. Returns JSON."""
    global _last_request
    for attempt in range(5):
        wait = _last_request + MIN_GAP_S - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()
        try:
            r = requests.get(url, params=params, timeout=30)
        except requests.RequestException as e:
            if attempt == 4:
                raise DataError(f"Network error contacting Jolpica: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(int(r.headers.get("Retry-After", 0)) or 5 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise DataError(f"Jolpica returned HTTP {r.status_code} for {url}")
        return r.json()
    raise DataError("Jolpica rate limit: too many retries, try again in a minute")


def _is_empty(data):
    mr = data.get("MRData", {})
    for table, key in (("RaceTable", "Races"), ("StandingsTable", "StandingsLists")):
        if table in mr:
            return not mr[table].get(key)
    return False


def _get(path, params=None, cacheable=True):
    params = dict(params or {})
    url = f"{BASE_URL}/{path}.json"
    key = url + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    if key in _memo:
        return _memo[key]
    fname = os.path.join(CACHE_DIR, hashlib.md5(key.encode()).hexdigest() + ".json")
    if cacheable and os.path.exists(fname):
        with open(fname) as f:
            data = json.load(f)
    else:
        data = _http_get(url, params)
        if cacheable and not _is_empty(data):  # never cache "no data yet"
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(fname, "w") as f:
                json.dump(data, f)
    _memo[key] = data
    return data


def _get_all(path, list_key):
    """Fetch every page of a paginated race endpoint and merge Races[0][list_key]."""
    items, offset, race = [], 0, None
    while True:
        data = _get(path, {"limit": 100, "offset": offset})
        mr = data["MRData"]
        races = mr["RaceTable"]["Races"]
        if races:
            race = race or races[0]
            items.extend(races[0].get(list_key, []))
        total, limit = int(mr.get("total", 0)), int(mr.get("limit", 100))
        offset += limit
        if offset >= total or not races:
            break
    return race, items


def _season_done(year):
    return int(year) < _dt.date.today().year


# ----------------------------------------------------------------------------
# Race / driver lookup
# ----------------------------------------------------------------------------

def _norm(s):
    s = str(s).lower().replace("grand prix", "").replace(" gp", "")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _resolve_race(year, race):
    """Turn 'Bahrain', 'Italian', 'Monza', 'Abu Dhabi GP' or a round number into a race dict."""
    year = int(year)
    races = _get(f"{year}/races", {"limit": 100}, cacheable=_season_done(year))["MRData"]["RaceTable"]["Races"]
    if not races:
        raise DataError(f"No races found for {year}")
    if str(race).strip().isdigit():
        for r in races:
            if r["round"] == str(race).strip():
                return r
    q = _norm(race)
    if not q:
        raise DataError("Race name is empty")

    def fields(r):
        loc = r["Circuit"]["Location"]
        return {
            "name": _norm(r["raceName"]),
            "place": f"{_norm(r['Circuit']['circuitName'])} {_norm(r['Circuit']['circuitId'])} {_norm(loc['locality'])}",
            "country": _norm(loc["country"]),
        }

    for level in ("name", "place", "country"):
        hits = [r for r in races if re.search(rf"\b{re.escape(q)}\b", fields(r)[level])]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            names = ", ".join(r["raceName"] for r in hits)
            raise DataError(f"'{race}' matches several {year} races ({names}); be more specific")

    names = {r["raceName"]: r for r in races}
    close = difflib.get_close_matches(f"{q} grand prix", [_norm(n) + " grand prix" for n in names], n=1, cutoff=0.75)
    if close:
        for n, r in names.items():
            if _norm(n) + " grand prix" == close[0]:
                return r
    raise DataError(f"No {year} race matches '{race}'. Races that season: "
                    + ", ".join(r["raceName"] for r in races))


def _race_path(year, race):
    r = _resolve_race(year, race)
    return f"{int(year)}/{r['round']}", r


def _results(year, race):
    path, info = _race_path(year, race)
    r, items = _get_all(f"{path}/results", "Results")
    if not items:
        raise DataError(f"No results yet for the {year} {info['raceName']}")
    return info, items


def _drivers(year, race):
    """driverId -> {code, name, family}"""
    _, results = _results(year, race)
    out = {}
    for x in results:
        d = x["Driver"]
        out[d["driverId"]] = {
            "code": d.get("code") or d["familyName"][:3].upper(),
            "name": f"{d['givenName']} {d['familyName']}",
            "family": d["familyName"],
        }
    return out


def _driver_id(year, race, driver):
    """Accept 'VER', 'Verstappen', 'Max Verstappen' or 'max_verstappen'."""
    d = str(driver).strip().lower()
    for did, info in _drivers(year, race).items():
        if d in (did.lower(), info["code"].lower(), info["family"].lower(), info["name"].lower()):
            return did
    raise DataError(f"Driver '{driver}' did not take part in the {year} {race} race")


# ----------------------------------------------------------------------------
# Lap / pit data -> pandas
# ----------------------------------------------------------------------------

def _to_seconds(t):
    if t is None or t == "":
        return np.nan
    t = str(t)
    if ":" in t:
        parts = t.split(":")
        secs = 0.0
        for p in parts:
            secs = secs * 60 + float(p)
        return secs
    return float(t)


def format_seconds(s):
    if s is None or pd.isna(s):
        return None
    m = int(s // 60)
    return f"{m}:{s - 60 * m:06.3f}"


def _pit_df(year, race):
    path, _ = _race_path(year, race)
    _, stops = _get_all(f"{path}/pitstops", "PitStops")
    drivers = _drivers(year, race)
    rows = [{
        "driver_id": s["driverId"],
        "driver": drivers.get(s["driverId"], {}).get("code", s["driverId"]),
        "stop": int(s["stop"]),
        "lap": int(s["lap"]),
        "duration_s": _to_seconds(s.get("duration")),
    } for s in stops]
    return pd.DataFrame(rows, columns=["driver_id", "driver", "stop", "lap", "duration_s"])


def _laps_df(year, race):
    """All race laps with stint number and clean-lap flag (memoised per race)."""
    key = ("laps", int(year), _resolve_race(year, race)["round"])
    if key in _memo:
        return _memo[key]
    path, info = _race_path(year, race)
    _, laps = _get_all(f"{path}/laps", "Laps")
    if not laps:
        raise DataError(f"No lap times available for the {year} {info['raceName']}")
    drivers = _drivers(year, race)
    rows = []
    for lap in laps:
        for t in lap["Timings"]:
            rows.append({
                "driver_id": t["driverId"],
                "driver": drivers.get(t["driverId"], {}).get("code", t["driverId"]),
                "lap": int(lap["number"]),
                "position": int(t["position"]),
                "time_s": _to_seconds(t["time"]),
            })
    df = pd.DataFrame(rows).drop_duplicates(["driver_id", "lap"]).sort_values(["driver", "lap"])

    pits = _pit_df(year, race)
    in_laps = set(zip(pits.driver_id, pits.lap))
    out_laps = set(zip(pits.driver_id, pits.lap + 1))
    df["stint"] = [
        1 + int(((pits.driver_id == d) & (pits.lap < l)).sum()) for d, l in zip(df.driver_id, df.lap)
    ]
    fastest = df.time_s.min()
    df["pit_lap"] = [(d, l) in in_laps or (d, l) in out_laps for d, l in zip(df.driver_id, df.lap)]
    df["clean"] = (df.lap > 1) & ~df.pit_lap & (df.time_s <= fastest * CLEAN_LAP_FACTOR)
    df = df.reset_index(drop=True)
    _memo[key] = df
    return df


# ----------------------------------------------------------------------------
# Tools: results
# ----------------------------------------------------------------------------

def get_race_results(year, race):
    try:
        info, results = _results(year, race)
    except DataError as e:
        return _err(e)
    return [
        {
            "position": int(r["positionText"]) if r["positionText"].isdigit() else r["positionText"],
            "driver": f"{r['Driver']['givenName']} {r['Driver']['familyName']}",
            "abbreviation": r["Driver"].get("code"),
            "team": r["Constructor"]["name"],
            "grid": int(r["grid"]),
            "laps": int(r["laps"]),
            "status": r["status"],
            "points": float(r["points"]),
            "race_time": (r.get("Time") or {}).get("time"),
        }
        for r in results
    ]


def _quali(year, race):
    path, info = _race_path(year, race)
    _, q = _get_all(f"{path}/qualifying", "QualifyingResults")
    if not q:
        raise DataError(f"No qualifying results for the {year} {info['raceName']}")
    out = []
    for r in q:
        times = {s: r.get(s) or None for s in ("Q1", "Q2", "Q3")}
        secs = [_to_seconds(t) for t in times.values() if t]
        best = min(secs) if secs else None
        out.append({
            "position": int(r["position"]),
            "driver": r["Driver"].get("code"),
            "name": f"{r['Driver']['givenName']} {r['Driver']['familyName']}",
            "team": r["Constructor"]["name"],
            **times,
            "best_lap": format_seconds(best),
            "best_lap_s": round(best, 3) if best else None,
        })
    return out


def get_qualifying_results(year, race):
    try:
        return _quali(year, race)
    except DataError as e:
        return _err(e)


def get_fastest_lap(year, race, session_type="R"):
    st = str(session_type).upper()
    try:
        if st in ("Q", "QUALIFYING"):
            q = [x for x in _quali(year, race) if x["best_lap_s"]]
            best = min(q, key=lambda x: x["best_lap_s"])
            return {"session": "qualifying", "driver": best["driver"], "lap_time": best["best_lap"]}
        if st not in ("R", "RACE"):
            return _err("Only 'R' (race) and 'Q' (qualifying) are available from this data source")
        info, results = _results(year, race)
    except DataError as e:
        return _err(e)
    fl = [r for r in results if r.get("FastestLap", {}).get("rank") == "1"]
    if not fl:  # older/odd data: fall back to lap times
        try:
            laps = _laps_df(year, race)
        except DataError as e:
            return _err(e)
        row = laps.loc[laps.time_s.idxmin()]
        return {"session": "race", "driver": row.driver, "lap_time": format_seconds(row.time_s),
                "lap_number": int(row.lap)}
    r = fl[0]
    return {"session": "race", "driver": r["Driver"].get("code"),
            "lap_time": r["FastestLap"]["Time"]["time"], "lap_number": int(r["FastestLap"]["lap"])}


# ----------------------------------------------------------------------------
# Tools: laps and comparisons
# ----------------------------------------------------------------------------

def get_driver_laps(year, race, driver):
    try:
        did = _driver_id(year, race, driver)
        laps = _laps_df(year, race)
    except DataError as e:
        return _err(e)
    d = laps[laps.driver_id == did]
    return [
        {"lap_number": int(r.lap), "lap_time": format_seconds(r.time_s), "position": int(r.position),
         "stint": int(r.stint), "clean": bool(r.clean)}
        for r in d.itertuples()
    ]


def compare_drivers(year, race, driver1, driver2):
    try:
        a, b = _driver_id(year, race, driver1), _driver_id(year, race, driver2)
        laps = _laps_df(year, race)
    except DataError as e:
        return _err(e)
    t1 = laps[laps.driver_id == a].set_index("lap").time_s
    t2 = laps[laps.driver_id == b].set_index("lap").time_s
    out = []
    for lap in sorted(set(t1.index) & set(t2.index)):
        out.append({
            "lap_number": int(lap),
            "driver1_time": format_seconds(t1[lap]),
            "driver2_time": format_seconds(t2[lap]),
            "difference_s": round(float(t1[lap] - t2[lap]), 3),  # negative = driver1 faster
        })
    return out


def compare_drivers_stats(year, race, driver1, driver2):
    try:
        a, b = _driver_id(year, race, driver1), _driver_id(year, race, driver2)
        laps = _laps_df(year, race)
    except DataError as e:
        return _err(e)
    l1 = laps[(laps.driver_id == a) & laps.clean]
    l2 = laps[(laps.driver_id == b) & laps.clean]
    if len(l1) < 2 or len(l2) < 2:
        return _err("Not enough clean laps for one of the drivers to run a t-test.")
    t_stat, p = stats.ttest_ind(l1.time_s, l2.time_s)

    def by_stint(l):
        return {
            f"stint_{int(s)}": {"mean": round(float(g.time_s.mean()), 3),
                                "std": round(float(g.time_s.std()), 3) if len(g) > 1 else None,
                                "laps": int(len(g))}
            for s, g in l.groupby("stint")
        }

    return {
        "driver1": laps[laps.driver_id == a].driver.iloc[0],
        "driver2": laps[laps.driver_id == b].driver.iloc[0],
        "driver1_mean": round(float(l1.time_s.mean()), 3),
        "driver2_mean": round(float(l2.time_s.mean()), 3),
        "driver1_std": round(float(l1.time_s.std()), 3),
        "driver2_std": round(float(l2.time_s.std()), 3),
        "driver1_laps": int(len(l1)),
        "driver2_laps": int(len(l2)),
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p), 4),
        "significant": bool(p < 0.05),
        "driver1_by_stint": by_stint(l1),
        "driver2_by_stint": by_stint(l2),
    }


def plot_driver_comparison(year, race, driver1, driver2):
    try:
        a, b = _driver_id(year, race, driver1), _driver_id(year, race, driver2)
        laps = _laps_df(year, race)
    except DataError as e:
        return _err(e)
    l1 = laps[(laps.driver_id == a) & laps.clean]
    l2 = laps[(laps.driver_id == b) & laps.clean]
    stints = sorted(set(l1.stint) | set(l2.stint))
    c1, c2 = "#257de0", "#f47230"

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(stints))
    w = 0.35
    for i, s in enumerate(stints):
        for data, pos, color in ((l1[l1.stint == s].time_s, x[i] - w / 2, c1), (l2[l2.stint == s].time_s, x[i] + w / 2, c2)):
            if len(data):
                ax.boxplot(data, positions=[pos], widths=w * 0.8, patch_artist=True,
                           boxprops=dict(facecolor=color, alpha=0.7),
                           medianprops=dict(color="white", linewidth=2))
    ax.set_xticks(x, [f"Stint {s}" for s in stints])
    ax.set_ylabel("Clean lap time (s)")
    n1, n2 = laps[laps.driver_id == a].driver.iloc[0], laps[laps.driver_id == b].driver.iloc[0]
    ax.set_title(f"{n1} vs {n2} — {race} {year}, clean laps by stint", loc="left", fontweight="bold")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c1), plt.Rectangle((0, 0), 1, 1, color=c2)],
              labels=[n1, n2], frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    filename = f"{n1}_vs_{n2}_{race}_{year}.png".replace(" ", "_")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    return {"saved_to": filename, "stints_compared": [int(s) for s in stints]}


def analyze_tire_degradation(year, race, driver):
    """Linear fit of clean lap time vs lap number, separately for each stint."""
    try:
        did = _driver_id(year, race, driver)
        laps = _laps_df(year, race)
    except DataError as e:
        return _err(e)
    d = laps[(laps.driver_id == did) & laps.clean]
    out = {}
    for s, g in d.groupby("stint"):
        if len(g) < MIN_STINT_CLEAN_LAPS:
            continue
        slope, _ = np.polyfit(g.lap, g.time_s, 1)
        out[f"stint_{int(s)}"] = {
            "degradation_per_lap": round(float(slope), 4),  # seconds lost per lap (fuel burn pulls this down)
            "laps_analyzed": int(len(g)),
            "first_lap": int(g.lap.min()),
            "last_lap": int(g.lap.max()),
            "mean_lap_time": round(float(g.time_s.mean()), 3),
        }
    return {
        "driver": laps[laps.driver_id == did].driver.iloc[0],
        "note": "Stints are split at pit stops; tire compounds are not available from this data source.",
        "stints": out,
    }


# ----------------------------------------------------------------------------
# Tools: strategy
# ----------------------------------------------------------------------------

def get_pit_stops(year, race):
    try:
        pits = _pit_df(year, race)
    except DataError as e:
        return _err(e)
    if pits.empty:
        return _err("No pit stop data for this race")
    return {
        "pit_stops": [
            {"driver": r.driver, "stop": int(r.stop), "lap": int(r.lap),
             "duration_s": None if pd.isna(r.duration_s) else round(float(r.duration_s), 3)}
            for r in pits.sort_values(["lap", "driver"]).itertuples()
        ],
        "stops_per_driver": {k: int(v) for k, v in pits.groupby("driver").stop.max().items()},
        "note": "duration_s is total time in the pit lane, not stationary time",
    }


def get_stint_summary(year, race):
    try:
        laps = _laps_df(year, race)
        drivers = _drivers(year, race)
    except DataError as e:
        return _err(e)
    stints = []
    for (did, s), g in laps.groupby(["driver_id", "stint"]):
        clean = g[g.clean]
        enough = len(clean) >= MIN_STINT_CLEAN_LAPS
        stints.append({
            "driver": g.driver.iloc[0],
            "stint": int(s),
            "start_lap": int(g.lap.min()),
            "end_lap": int(g.lap.max()),
            "stint_laps": int(len(g)),
            "clean_laps": int(len(clean)),
            "avg_lap_time_s": round(float(clean.time_s.mean()), 3) if enough else None,
        })
    pit_stops = {}
    for s in stints:
        pit_stops[s["driver"]] = max(pit_stops.get(s["driver"], 0), s["stint"] - 1)
    # drivers with no laps (DNS) are simply absent
    return {
        "race": f"{race} {year}",
        "note": (f"Stints are split at pit stops. avg_lap_time_s uses clean laps only and is null "
                 f"when a stint has fewer than {MIN_STINT_CLEAN_LAPS}. Tire compounds are not available."),
        "stints": sorted(stints, key=lambda x: (x["driver"], x["stint"])),
        "pit_stops_per_driver": pit_stops,
    }


# ----------------------------------------------------------------------------
# Tool: pit strategy simulator
# ----------------------------------------------------------------------------

DEFAULT_PIT_LOSS_S = 22.0
MIN_DEG_S_PER_LAP = 0.005


def _race_model(year, race):
    """Fit pit loss, tire degradation and fuel effect from a race's real laps.

    lap_time = driver_offset + fuel_effect * lap_number + degradation * tire_age
    fitted on clean laps of every driver (least squares with one offset per driver).
    Pit loss = median over stops of (in-lap + out-lap - 2 x that driver's median clean lap).
    """
    laps = _laps_df(year, race)
    pits = _pit_df(year, race)

    # tire age: laps since the start of the stint (0 on the first lap of a stint)
    starts = {}
    for did, g in laps.groupby("driver_id"):
        p = sorted(pits[pits.driver_id == did].lap)
        starts[did] = [1] + [x + 1 for x in p]
    laps = laps.copy()
    laps["age"] = [l - starts[d][s - 1] for d, l, s in zip(laps.driver_id, laps.lap, laps.stint)]

    clean = laps[laps.clean]
    drivers = sorted(clean.driver_id.unique())
    X = np.zeros((len(clean), len(drivers) + 2))
    for j, d in enumerate(drivers):
        X[:, j] = (clean.driver_id == d).values
    X[:, -2] = clean.lap.values
    X[:, -1] = clean.age.values
    coef, *_ = np.linalg.lstsq(X, clean.time_s.values, rcond=None)
    fuel, deg = float(coef[-2]), float(coef[-1])

    notes = []
    if deg < MIN_DEG_S_PER_LAP:
        notes.append(f"Fitted degradation was {deg:.4f} s/lap; clamped to {MIN_DEG_S_PER_LAP}.")
        deg = MIN_DEG_S_PER_LAP

    med = clean.groupby("driver_id").time_s.median()
    losses = []
    t = laps.set_index(["driver_id", "lap"]).time_s
    for r in pits.itertuples():
        try:
            loss = t[(r.driver_id, r.lap)] + t[(r.driver_id, r.lap + 1)] - 2 * med[r.driver_id]
        except KeyError:
            continue
        if 5 < loss < 60:
            losses.append(loss)
    if losses:
        pit_loss = float(np.median(losses))
    else:
        pit_loss = DEFAULT_PIT_LOSS_S
        notes.append(f"Could not measure pit loss; using default {DEFAULT_PIT_LOSS_S} s.")

    _, results = _results(year, race)
    n_laps = max(int(r["laps"]) for r in results)
    return {"laps": n_laps, "pit_loss_s": pit_loss, "deg_s_per_lap": deg,
            "fuel_effect_s_per_lap": fuel, "clean_laps_used": int(len(clean)), "notes": notes}


def _best_plan(n_laps, stops, deg, pit_loss, min_stint):
    """Exhaustive search over pit laps for a given number of stops.

    Time relative to a no-wear, no-stop race: deg * sum(tire_age) + stops * pit_loss.
    (Fuel effect is identical for every plan, so it cancels out.)
    """
    def wear(length):
        return deg * length * (length - 1) / 2

    best = None

    def rec(prefix, start, left):
        nonlocal best
        if left == 0:
            stints = [b - a for a, b in zip([0] + prefix, prefix + [n_laps])]
            if min(stints) < min_stint:
                return
            cost = sum(wear(s) for s in stints) + stops * pit_loss
            if best is None or cost < best[0]:
                best = (cost, list(prefix), stints)
            return
        for lap in range(start, n_laps - min_stint * left + 1):
            rec(prefix + [lap], lap + min_stint, left - 1)

    rec([], min_stint, stops)
    return best


def simulate_pit_strategy(year, race, max_stops=3, pit_loss_s=None, deg_s_per_lap=None, min_stint_laps=8):
    """Recommend a pit strategy for a race, using a model fitted on that race's real data."""
    try:
        m = _race_model(year, race)
        _, results = _results(year, race)
        pits = _pit_df(year, race)
    except DataError as e:
        return _err(e)

    pit_loss = float(pit_loss_s) if pit_loss_s is not None else m["pit_loss_s"]
    deg = float(deg_s_per_lap) if deg_s_per_lap is not None else m["deg_s_per_lap"]
    max_stops = max(1, min(int(max_stops), 4))
    min_stint = max(1, int(min_stint_laps))

    plans = []
    for stops in range(1, max_stops + 1):
        best = _best_plan(m["laps"], stops, deg, pit_loss, min_stint)
        if best:
            plans.append({"stops": stops, "pit_laps": best[1], "stint_lengths": best[2],
                          "total_time_lost_s": round(best[0], 1)})
    if not plans:
        return _err("No valid strategy: min_stint_laps is too long for this race distance")
    fastest = min(p["total_time_lost_s"] for p in plans)
    for p in plans:
        p["gap_to_best_s"] = round(p["total_time_lost_s"] - fastest, 1)
    best = min(plans, key=lambda p: p["total_time_lost_s"])

    actual = []
    for r in results[:5]:
        did = r["Driver"]["driverId"]
        p = pits[pits.driver_id == did].sort_values("lap")
        actual.append({"position": int(r["position"]), "driver": r["Driver"].get("code"),
                       "stops": int(len(p)), "pit_laps": [int(x) for x in p.lap]})

    return {
        "race": f"{race} {year}",
        "race_laps": m["laps"],
        "model": {
            "pit_loss_s": round(pit_loss, 2),
            "deg_s_per_lap": round(deg, 4),
            "fuel_effect_s_per_lap": round(m["fuel_effect_s_per_lap"], 4),
            "fitted_from_clean_laps": m["clean_laps_used"],
            "overrides": {k: v for k, v in (("pit_loss_s", pit_loss_s), ("deg_s_per_lap", deg_s_per_lap)) if v is not None},
            "notes": m["notes"] + [
                "Time lost = tire wear (degradation x tire age, summed over laps) + pit loss per stop.",
                "Tire compounds are not modelled; traffic and safety cars are ignored.",
            ],
        },
        "strategies": plans,
        "recommended": best,
        "actual_top5": actual,
    }


# ----------------------------------------------------------------------------
# Tools: championships
# ----------------------------------------------------------------------------

def get_driver_standings(year):
    try:
        data = _get(f"{int(year)}/driverStandings", cacheable=_season_done(year))
        standings = data["MRData"]["StandingsTable"]["StandingsLists"][0]["DriverStandings"]
    except (DataError, IndexError, KeyError) as e:
        return _err(f"Could not load driver standings for {year}: {e}")
    return [
        {
            "position": int(s["position"]) if s.get("position") else s.get("positionText"),
            "driver": f"{s['Driver']['givenName']} {s['Driver']['familyName']}",
            "code": s["Driver"].get("code"),
            "team": s["Constructors"][-1]["name"] if s.get("Constructors") else None,
            "points": float(s["points"]),
            "wins": int(s["wins"]),
        }
        for s in standings
    ]


def get_constructor_standings(year):
    try:
        data = _get(f"{int(year)}/constructorStandings", cacheable=_season_done(year))
        standings = data["MRData"]["StandingsTable"]["StandingsLists"][0]["ConstructorStandings"]
    except (DataError, IndexError, KeyError) as e:
        return _err(f"Could not load constructor standings for {year}: {e}")
    return [
        {
            "position": int(s["position"]) if s.get("position") else s.get("positionText"),
            "constructor": s["Constructor"]["name"],
            "points": float(s["points"]),
            "wins": int(s["wins"]),
        }
        for s in standings
    ]