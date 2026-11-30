"""Shared definitions for the attendance study. Every function here has a
twin in R/functions.R, pinned to the same fixtures in tests/python and
tests/R.

Games
-----
The game list comes from the LeagueGameLog team-game logs that
playoff-series-study harvested (two rows per game). The NBA log file is
named for the season's END year (nba_2026_rs.csv holds 2025-26); the WNBA
file for its one calendar year. This study names a season by its START
year, taken from the game ID: characters 4 and 5 are the year's last two
digits (0022500147 is 2025-26, 1022400001 is WNBA 2024). The first
character is the league: 0 NBA, 1 WNBA (decision 10 in docs/design.md).

The home team is the team on the " vs. " row of the log. A game with no
" vs. " row (both rows "@") is a neutral-site game in the log: the NBA Cup
semifinals and the games played abroad. Its home and road teams stay
missing here and come from the V3 record instead.

Summaries
---------
One BoxScoreSummaryV3 response per game, cached as returned
(data/raw/summary/<league>/<season>/<gameId>.json.gz). A game the API has
no record of comes back with HTTP 200 and a null gameId (three NBA games of
November 19, 2025); its status is "no_record". A record
whose attendance is 0 or null has attendance missing: the feed writes 0
when no count was kept (WNBA 1997, 2002, and 2003).
"""
from __future__ import annotations

import gzip
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy import special

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ROOT.parent
GAMELOGS = FAMILY / "playoff-series-study" / "data" / "raw" / "gamelogs"
SUMMARY = ROOT / "data" / "raw" / "summary"
DATA = ROOT / "data"
OUT = ROOT / "output"
LEAGUES = ("nba", "wnba")
# Seasons by start year that the logs cover.
SEASONS = {"nba": range(1946, 2026), "wnba": range(1997, 2027)}


def league_from_game_id(game_id: str) -> str:
    """'nba' for a game ID that starts with 0, 'wnba' for one that starts with 1."""
    return {"0": "nba", "1": "wnba"}[game_id[0]]


def season_from_game_id(game_id: str) -> int:
    """Season start year from characters 4 and 5; 46 to 99 are the 1900s."""
    yy = int(game_id[3:5])
    return 1900 + yy if yy >= 46 else 2000 + yy


def log_path(league: str, season: int) -> Path:
    """The playoff-series-study log file that holds this season's regular season."""
    year = season + 1 if league == "nba" else season
    return GAMELOGS / f"{league}_{year}_rs.csv"


def read_log(league: str, season: int) -> pl.DataFrame:
    return pl.read_csv(log_path(league, season), infer_schema_length=0).select(
        "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL"
    )


def games_from_logs(logs: pl.DataFrame) -> pl.DataFrame:
    """One row per game from team-game log rows (all text columns).

    Columns: gameId, league, season, gameDate, homeTeamId, roadTeamId,
    logNeutral. A neutral game (no " vs. " row) has both team IDs missing.
    """
    rows = logs.with_columns(pl.col("MATCHUP").str.contains(" vs. ", literal=True).alias("is_home"))
    home = rows.filter(pl.col("is_home")).select("GAME_ID", pl.col("TEAM_ID").cast(pl.Int64).alias("homeTeamId"))
    road = rows.filter(~pl.col("is_home") & pl.col("GAME_ID").is_in(home["GAME_ID"].implode())).select(
        "GAME_ID", pl.col("TEAM_ID").cast(pl.Int64).alias("roadTeamId")
    )
    games = rows.group_by("GAME_ID").agg(pl.col("GAME_DATE").first().alias("gameDate"))
    ids = games["GAME_ID"].to_list()
    return (
        games.with_columns(
            pl.Series("league", [league_from_game_id(g) for g in ids]),
            pl.Series("season", [season_from_game_id(g) for g in ids], dtype=pl.Int64),
        )
        .join(home, on="GAME_ID", how="left")
        .join(road, on="GAME_ID", how="left")
        .with_columns(pl.col("homeTeamId").is_null().alias("logNeutral"))
        .rename({"GAME_ID": "gameId"})
        .select("gameId", "league", "season", "gameDate", "homeTeamId", "roadTeamId", "logNeutral")
        .sort("gameId")
    )


def log_problems(logs: pl.DataFrame) -> list[str]:
    """Gate on the raw log rows: two rows per game, at most one home row,
    and the season from the game ID equal to the file's SEASON_ID."""
    bad = []
    per = logs.group_by("GAME_ID").agg(
        pl.len().alias("n"),
        pl.col("MATCHUP").str.contains(" vs. ", literal=True).sum().alias("home"),
        pl.col("SEASON_ID").first(),
    )
    for r in per.iter_rows(named=True):
        if r["n"] != 2:
            bad.append(f"{r['GAME_ID']}: {r['n']} log rows")
        if r["home"] > 1:
            bad.append(f"{r['GAME_ID']}: {r['home']} home rows")
        if season_from_game_id(r["GAME_ID"]) != int(r["SEASON_ID"][1:]):
            bad.append(f"{r['GAME_ID']}: SEASON_ID {r['SEASON_ID']}")
    return bad


REPEAT_MIN = 3   # games that make a repeated value (step 3 and the capacity rule)


def repeat_values(attendance: list[int | None], min_count: int = REPEAT_MIN) -> list[tuple[int, int]]:
    """(value, count) for every attendance value seen min_count or more
    times, most common first, ties to the higher value."""
    counts: dict[int, int] = {}
    for a in attendance:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    return sorted(((v, n) for v, n in counts.items() if n >= min_count), key=lambda x: (-x[1], -x[0]))


def repeat_value(attendance: list[int | None], min_count: int = REPEAT_MIN) -> int | None:
    """The most common attendance value that occurs min_count or more times
    (ties go to the higher value); None when no value repeats that often.
    The step 3 diagnostic groups by team-season; the capacity rule uses
    repeat_values on one arena block."""
    r = repeat_values(attendance, min_count)
    return r[0][0] if r else None


# The capacity rule (step 4, decision 13 in docs/design.md). One estimate per
# arena block: one team's home games in one season at one arenaId.
BLOCK_MIN = 8        # a smaller block is "secondary" (off-site or a second arena)
GUARD = 0.95         # a repeat value must reach GUARD times the block's p90
FLAG_MIN = 5         # flagged sellouts needed for the flag tier
SEAT_CHANGE = 0.02   # two repeat values further apart than this: review
OVER = 0.05          # a game more than this above capacity: review
COVID_SEASONS = {"nba": (2020,), "wnba": (2020, 2021)}  # no capacity estimate


def p90(values: list[int]) -> int:
    """Nearest-rank 90th percentile: the sorted value at 0-based index
    floor(0.9 * (n - 1) + 0.5). Written out so R gives the same value."""
    s = sorted(values)
    return s[math.floor(0.9 * (len(s) - 1) + 0.5)]


def block_capacity(attendance: list[int], sellout: list[int | None]) -> dict:
    """The capacity estimate for one arena block (attendance all present).

    tier "secondary": under BLOCK_MIN games, no capacity.
    tier "repeat": the most common value seen REPEAT_MIN or more times, if
        it is at least GUARD times the block's p90.
    tier "flag": else, with FLAG_MIN or more games flagged sellout = 1, the
        median attendance of those games.
    tier "bound": else the block's maximum, a bound, not an estimate.
    overGames: games more than OVER above capacity. twoValues: the top two
    repeat values differ by more than SEAT_CHANGE (repeat tier only).
    """
    n = len(attendance)
    reps = repeat_values(attendance)
    flagged = [a for a, s in zip(attendance, sellout) if s == 1]
    out = {
        "games": n, "maxAttendance": max(attendance), "p90": p90(attendance),
        "repeatValue": reps[0][0] if reps else None, "repeatCount": reps[0][1] if reps else None,
        "secondRepeat": reps[1][0] if len(reps) > 1 else None,
        "flagGames": len(flagged), "flagMedian": float(statistics.median(flagged)) if flagged else None,
        "tier": None, "capacity": None, "overGames": None, "twoValues": False,
    }
    if n < BLOCK_MIN:
        out["tier"] = "secondary"
        return out
    if reps and reps[0][0] >= GUARD * out["p90"]:
        out["tier"], out["capacity"] = "repeat", float(reps[0][0])
        if len(reps) > 1 and abs(reps[1][0] - reps[0][0]) / reps[0][0] > SEAT_CHANGE:
            out["twoValues"] = True
    elif len(flagged) >= FLAG_MIN:
        out["tier"], out["capacity"] = "flag", out["flagMedian"]
    else:
        out["tier"], out["capacity"] = "bound", float(out["maxAttendance"])
    out["overGames"] = sum(a > out["capacity"] * (1 + OVER) for a in attendance)
    return out


CAPACITY_COLS = [
    "league", "season", "homeTeamId", "arenaId", "arenaName", "games", "maxAttendance", "p90",
    "repeatValue", "repeatCount", "secondRepeat", "flagGames", "flagMedian", "tier", "capacity",
    "overGames", "prevCapacity", "review",
]


def capacities(games: pl.DataFrame) -> pl.DataFrame:
    """One row per arena block, from the game table: games with status ok,
    not neutral, attendance present, outside COVID_SEASONS.

    prevCapacity: the capacity of the same team and arenaId in the nearest
    earlier season with a repeat or flag estimate (when this block has one).
    review lists, joined by "; ": "over capacity" (overGames > 0), "two
    sellout values", "capacity change" (more than SEAT_CHANGE from
    prevCapacity).
    """
    covid = pl.lit(False)
    for lg, seasons in COVID_SEASONS.items():
        covid = covid | ((pl.col("league") == lg) & pl.col("season").is_in(list(seasons)))
    g = games.filter((pl.col("status") == "ok") & ~pl.col("neutral") & pl.col("attendance").is_not_null() & ~covid)
    rows = []
    for key, d in g.sort("gameId").group_by(["league", "season", "homeTeamId", "arenaId"], maintain_order=True):
        b = block_capacity(d["attendance"].to_list(), d["sellout"].to_list())
        rows.append({"league": key[0], "season": key[1], "homeTeamId": key[2], "arenaId": key[3],
                     "arenaName": d["arenaName"][0], **b})
    est = {"repeat", "flag"}
    prev: dict[tuple, float] = {}
    # A missing arenaId (V3 arena "tbd": the Tokyo openers of 1992, 1994, and
    # 1996) is its own block, sorted last as R's arrange() does.
    def order(r):
        return (r["league"], r["homeTeamId"], r["arenaId"] is None, r["arenaId"] or 0, r["season"])

    for r in sorted(rows, key=order):
        k = (r["league"], r["homeTeamId"], r["arenaId"])
        r["prevCapacity"] = prev.get(k) if r["tier"] in est else None
        if r["tier"] in est:
            prev[k] = r["capacity"]
        reasons = []
        if r["overGames"]:
            reasons.append("over capacity")
        if r["twoValues"]:
            reasons.append("two sellout values")
        if r["prevCapacity"] is not None and abs(r["capacity"] - r["prevCapacity"]) / r["prevCapacity"] > SEAT_CHANGE:
            reasons.append("capacity change")
        r["review"] = "; ".join(reasons)
    schema = {
        "league": pl.Utf8, "season": pl.Int64, "homeTeamId": pl.Int64, "arenaId": pl.Int64, "arenaName": pl.Utf8,
        "games": pl.Int64, "maxAttendance": pl.Int64, "p90": pl.Int64, "repeatValue": pl.Int64,
        "repeatCount": pl.Int64, "secondRepeat": pl.Int64, "flagGames": pl.Int64, "flagMedian": pl.Float64,
        "tier": pl.Utf8, "capacity": pl.Float64, "overGames": pl.Int64, "prevCapacity": pl.Float64,
        "review": pl.Utf8,
    }
    return (
        pl.DataFrame([{c: r[c] for c in CAPACITY_COLS} for r in rows], schema=schema)
        .sort("league", "season", "homeTeamId", "arenaId")
    )


WIKI_FAIL = 0.05


def capacity_wikipedia(cap: pl.DataFrame, wiki: pl.DataFrame) -> pl.DataFrame:
    """Every non-secondary arena block whose V3 arena name is in the
    Wikipedia table, with diff = (capacity - wikiCapacity) / wikiCapacity
    and fail = |diff| > WIKI_FAIL. A bound block compares its maximum."""
    w = wiki.select("league", pl.col("v3Arena").alias("arenaName"), "wikiCapacity")
    return (
        cap.filter(pl.col("tier") != "secondary")
        .join(w, on=["league", "arenaName"], how="inner")
        .select("league", "season", "homeTeamId", "arenaName", "tier", "capacity", "wikiCapacity")
        .with_columns(((pl.col("capacity") - pl.col("wikiCapacity")) / pl.col("wikiCapacity")).alias("diff"))
        .with_columns((pl.col("diff").abs() > WIKI_FAIL).alias("fail"))
        .sort("league", "season", "homeTeamId", "arenaName")
    )


def coverage(games: pl.DataFrame) -> pl.DataFrame:
    """Per league-season, over games that are not neutral: games, harvested
    (status not missing), no_record, filled (attendance present),
    filled_share = filled / games, sellout_flags (sellout == 1)."""
    g = games.filter(~pl.col("neutral"))
    return (
        g.group_by("league", "season")
        .agg(
            pl.len().alias("games"),
            (pl.col("status") != "missing").sum().alias("harvested"),
            (pl.col("status") == "no_record").sum().alias("no_record"),
            pl.col("attendance").is_not_null().sum().alias("filled"),
            (pl.col("sellout") == 1).sum().alias("sellout_flags"),
        )
        .with_columns((pl.col("filled") / pl.col("games")).alias("filled_share"))
        .sort("league", "season")
    )


def sellout_agreement(games: pl.DataFrame) -> pl.DataFrame:
    """Per league-season, over non-neutral games with attendance and a
    sellout flag in team-seasons that have a repeat value: games, both
    (flag 1 and at or above the repeat), flag_only, repeat_only, neither,
    agreement = (both + neither) / games."""
    g = games.filter(~pl.col("neutral") & pl.col("attendance").is_not_null() & pl.col("sellout").is_not_null())
    reps = g.group_by("league", "season", "homeTeamId").agg(
        pl.col("attendance").map_batches(
            lambda s: pl.Series([repeat_value(s.to_list())], dtype=pl.Int64), returns_scalar=True
        ).alias("repeat")
    )
    g = g.join(reps, on=["league", "season", "homeTeamId"]).filter(pl.col("repeat").is_not_null())
    at = pl.col("attendance") >= pl.col("repeat")
    flag = pl.col("sellout") == 1
    return (
        g.group_by("league", "season")
        .agg(
            pl.len().alias("games"),
            (flag & at).sum().alias("both"),
            (flag & ~at).sum().alias("flag_only"),
            (~flag & at).sum().alias("repeat_only"),
            (~flag & ~at).sum().alias("neither"),
        )
        .with_columns(((pl.col("both") + pl.col("neither")) / pl.col("games")).alias("agreement"))
        .sort("league", "season")
    )


# The win-attendance model (part 1, decision 14 in docs/design.md).
PRIOR_MIN = 5          # games the home team must have played before this one
SHARE_TEAMS_MIN = 5    # teams with a capacity estimate for a league-season to enter model 1
WIN_STEP = 0.1         # effects are reported per +10 points of win percentage
Z95 = 1.959963984540054
WIN_BINS = [(0.0, 0.3, "under .300"), (0.3, 0.4, ".300 to .399"), (0.4, 0.5, ".400 to .499"),
            (0.5, 0.6, ".500 to .599"), (0.6, 0.7, ".600 to .699"), (0.7, 1.01, ".700 and up")]
# NBA eras for the stability check (decision 15): the sellout flag starts in
# 2009-10, and the seasons before it split near their middle.
NBA_ERAS = [(1983, 1994), (1995, 2008), (2009, 2025)]


def win_records(logs: pl.DataFrame) -> pl.DataFrame:
    """Per team-game from log rows (text columns, any number of seasons):
    gameId, teamId, league, season, priorGames and priorWins (this team's
    games and wins before this game, ordered by date, then game ID), and
    seasonGames and seasonWins (the team's full season). Rows with no W or
    L leave first: the Boston game of April 16, 2013 (canceled) and the
    Aces forfeit at Washington of August 3, 2018 have none, so the game
    counts for neither team and leaves the model."""
    r = logs.filter(pl.col("WL").is_in(["W", "L"])).select(
        pl.col("GAME_ID").alias("gameId"), pl.col("TEAM_ID").cast(pl.Int64).alias("teamId"),
        pl.col("GAME_DATE").alias("gameDate"), (pl.col("WL") == "W").cast(pl.Int64).alias("win"),
    ).with_columns(
        pl.col("gameId").map_elements(league_from_game_id, return_dtype=pl.Utf8).alias("league"),
        pl.col("gameId").map_elements(season_from_game_id, return_dtype=pl.Int64).alias("season"),
    ).sort("league", "season", "teamId", "gameDate", "gameId")
    by = ["league", "season", "teamId"]
    return r.with_columns(
        (pl.col("win").cum_count().over(by) - 1).cast(pl.Int64).alias("priorGames"),
        (pl.col("win").cum_sum().over(by) - pl.col("win")).cast(pl.Int64).alias("priorWins"),
        pl.len().over(by).cast(pl.Int64).alias("seasonGames"),
        pl.col("win").sum().over(by).cast(pl.Int64).alias("seasonWins"),
    ).select("gameId", "teamId", "league", "season", "priorGames", "priorWins", "seasonGames", "seasonWins")


MODEL_COLS = ["gameId", "league", "season", "homeTeamId", "gameDate", "attendance", "tier", "capacity",
              "share", "censored", "winPctToDate", "lastWinPct", "fri", "sat", "sun", "sellout",
              "priorGames", "seasonGames"]


def model_frame(games: pl.DataFrame, cap: pl.DataFrame, records: pl.DataFrame) -> pl.DataFrame:
    """One row per home game for the models: status ok, not neutral,
    attendance present, not COVID, in a non-secondary arena block, with
    PRIOR_MIN or more prior games and a previous season. share and
    censored are missing in bound blocks."""
    covid = pl.lit(False)
    for lg, seasons in COVID_SEASONS.items():
        covid = covid | ((pl.col("league") == lg) & pl.col("season").is_in(list(seasons)))
    g = games.filter((pl.col("status") == "ok") & ~pl.col("neutral") & pl.col("attendance").is_not_null() & ~covid)
    blocks = cap.filter(pl.col("tier") != "secondary").select("league", "season", "homeTeamId", "arenaId", "tier", "capacity")
    rec = records.select("gameId", pl.col("teamId").alias("homeTeamId"), "priorGames", "priorWins", "seasonGames")
    last = (records.group_by("league", "season", "teamId").agg(pl.col("seasonWins").first(), pl.col("seasonGames").first())
            .select("league", (pl.col("season") + 1).alias("season"), pl.col("teamId").alias("homeTeamId"),
                    (pl.col("seasonWins") / pl.col("seasonGames")).alias("lastWinPct")))
    est = pl.col("tier").is_in(["repeat", "flag"])
    share = pl.col("attendance") / pl.col("capacity")
    dow = pl.col("gameDate").str.to_date().dt.weekday()
    return (
        g.join(blocks, on=["league", "season", "homeTeamId", "arenaId"])
        .join(rec, on=["gameId", "homeTeamId"])
        .join(last, on=["league", "season", "homeTeamId"], how="left")
        .filter((pl.col("priorGames") >= PRIOR_MIN) & pl.col("lastWinPct").is_not_null())
        .with_columns(
            pl.when(est).then(share).alias("share"),
            pl.when(est).then(share >= 1).alias("censored"),
            (pl.col("priorWins") / pl.col("priorGames")).alias("winPctToDate"),
            (dow == 5).cast(pl.Int64).alias("fri"), (dow == 6).cast(pl.Int64).alias("sat"),
            (dow == 7).cast(pl.Int64).alias("sun"),
        )
        .select(MODEL_COLS)
        .sort("gameId")
    )


def design_matrix(frame: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Intercept, winPctToDate, lastWinPct, fri, sat, sun, then season and
    team dummies (the smallest of each is the base level)."""
    cols = [np.ones(frame.height)] + [frame[c].cast(pl.Float64).to_numpy() for c in
                                      ("winPctToDate", "lastWinPct", "fri", "sat", "sun")]
    names = ["intercept", "winPctToDate", "lastWinPct", "fri", "sat", "sun"]
    for var, prefix in (("season", "season_"), ("homeTeamId", "team_")):
        v = frame[var].to_numpy()
        for lev in sorted(set(v.tolist()))[1:]:
            cols.append((v == lev).astype(float))
            names.append(f"{prefix}{lev}")
    return np.column_stack(cols), names


# Decision 21: thirds of the home team's season.
PHASES = ["early", "middle", "late"]


def phase_index(prior_games, season_games) -> np.ndarray:
    """0 early (fewer than a third of the team's season games before this
    one), 1 middle (fewer than two thirds), 2 late. Integer arithmetic, so
    an exact third goes to the later phase."""
    p = np.asarray(prior_games, dtype=np.int64)
    s = np.asarray(season_games, dtype=np.int64)
    return (3 * p >= s).astype(np.int64) + (3 * p >= 2 * s).astype(np.int64)


def phase_design(frame: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """The design_matrix columns with winPctToDate and lastWinPct each
    replaced by one column per phase (term_early, term_middle, term_late),
    then phase_middle and phase_late main effects, then the rest."""
    X, names = design_matrix(frame)
    ph = phase_index(frame["priorGames"].to_numpy(), frame["seasonGames"].to_numpy())
    cols, out = [X[:, 0]], ["intercept"]
    for term in ("winPctToDate", "lastWinPct"):
        x = X[:, names.index(term)]
        for k, lab in enumerate(PHASES):
            cols.append(x * (ph == k))
            out.append(f"{term}_{lab}")
    for k, lab in enumerate(PHASES[1:], start=1):
        cols.append((ph == k).astype(float))
        out.append(f"phase_{lab}")
    for j, n in enumerate(names):
        if n not in ("intercept", "winPctToDate", "lastWinPct"):
            cols.append(X[:, j])
            out.append(n)
    return np.column_stack(cols), out


def log_outcome(frame: pl.DataFrame, max_censored: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model 3 (decision 20): log attendance with a per-game censoring
    point. A game in a repeat or flag block at or above capacity is
    censored at log capacity; a game in a bound block is uncensored (its
    capacity is unknown), unless max_censored, which censors a bound game
    at its block maximum (the bound tier's capacity column) at that value.
    Returns y (censored rows hold their censoring point), cens, and c."""
    att = frame["attendance"].cast(pl.Float64).to_numpy()
    cap = frame["capacity"].cast(pl.Float64).to_numpy()
    tier = frame["tier"].to_numpy()
    est = np.isin(tier, ["repeat", "flag"])
    cens = est & (att >= cap)
    if max_censored:
        cens = cens | ((tier == "bound") & (att >= cap))
    c = np.log(cap)
    y = np.where(cens, c, np.log(att))
    return y, cens, c


def flag_outcome(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The flag sensitivity of model 1 (decision 20, review AT-4b): share of
    capacity, censored when share >= 1 or the sellout flag is 1. A flagged
    game below capacity is a lower bound at its own share, so the censoring
    point is min(share, 1). Repeat and flag blocks only (share present)."""
    share = frame["share"].to_numpy().astype(float)
    flag = (frame["sellout"].fill_null(0) == 1).to_numpy()
    cens = (share >= 1) | flag
    c = np.minimum(share, 1.0)
    return c.copy(), cens, c


def _require_finite(y: np.ndarray, X: np.ndarray) -> None:
    """A missing or infinite value turns a fit into NaN with no error
    (found November 11, 2026), so stop at once instead."""
    if not (np.isfinite(y).all() and np.isfinite(X).all()):
        raise ValueError("model input has a missing or infinite value")


def cluster_cov(bread: np.ndarray, scores: np.ndarray, cluster: list[str]) -> np.ndarray:
    """bread @ meat @ bread * G / (G - 1), with meat the sum over clusters of
    the outer product of each cluster's summed score rows."""
    labels = sorted(set(cluster))
    idx = {c: i for i, c in enumerate(labels)}
    sums = np.zeros((len(labels), scores.shape[1]))
    np.add.at(sums, np.array([idx[c] for c in cluster]), scores)
    g = len(labels)
    return bread @ (sums.T @ sums) @ bread * g / (g - 1)


def ols_fit(y: np.ndarray, X: np.ndarray, cluster: list[str]) -> dict:
    """OLS coefficients b and their cluster-robust covariance."""
    _require_finite(y, X)
    xtx_inv = np.linalg.inv(X.T @ X)
    b = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ b
    return {"b": b, "cov": cluster_cov(xtx_inv, X * e[:, None], cluster), "n": len(y)}


def _tobit_parts(theta: np.ndarray, y: np.ndarray, cens: np.ndarray, X: np.ndarray, c: float):
    """Log-likelihood, per-row scores, and Hessian of the right-censored
    Tobit in the Olsen parameters theta = (g, t): y* = X g / t + e / t.
    c is the censoring point, one value or one per row (a per-row c is how
    tobit_fit takes an offset: y - o censored at c - o)."""
    g, t = theta[:-1], theta[-1]
    cc = np.broadcast_to(np.asarray(c, dtype=float), y.shape)[cens]
    xg = X @ g
    ll = 0.0
    scores = np.zeros((len(y), len(theta)))
    hess = np.zeros((len(theta), len(theta)))
    u = ~cens
    z = t * y[u] - xg[u]
    Xu = X[u]
    ll += np.sum(np.log(t) - 0.5 * np.log(2 * np.pi) - 0.5 * z ** 2)
    scores[u, :-1] = Xu * z[:, None]
    scores[u, -1] = 1 / t - z * y[u]
    hess[:-1, :-1] -= Xu.T @ Xu
    hess[:-1, -1] += Xu.T @ y[u]
    hess[-1, -1] -= np.sum(1 / t ** 2 + y[u] ** 2)
    a = xg[cens] - t * cc
    lam = np.exp(log_ndtr_pdf(a) - special.log_ndtr(a))
    w = lam * (a + lam)
    Xc = X[cens]
    ll += np.sum(special.log_ndtr(a))
    scores[cens, :-1] = Xc * lam[:, None]
    scores[cens, -1] = -lam * cc
    hess[:-1, :-1] -= (Xc * w[:, None]).T @ Xc
    hess[:-1, -1] += Xc.T @ (cc * w)
    hess[-1, -1] -= np.sum(cc ** 2 * w)
    hess[-1, :-1] = hess[:-1, -1]
    return ll, scores, hess


def log_ndtr_pdf(a: np.ndarray) -> np.ndarray:
    """log of the standard normal density."""
    return -0.5 * np.log(2 * np.pi) - 0.5 * a ** 2


def tobit_fit(y: np.ndarray, cens: np.ndarray, X: np.ndarray, cluster: list[str], c=1.0) -> dict:
    """Right-censored (at c) Tobit by Newton steps on the Olsen
    parameters, from the OLS start. Returns b, s, the cluster-robust
    covariance of (b, s) by the delta method, the log-likelihood, and the
    number of iterations."""
    _require_finite(y, X)
    b0 = np.linalg.solve(X.T @ X, X.T @ y)
    s0 = np.sqrt(np.mean((y - X @ b0) ** 2))
    theta = np.append(b0 / s0, 1 / s0)
    for it in range(1, 201):
        ll, scores, hess = _tobit_parts(theta, y, cens, X, c)
        step = -np.linalg.solve(hess, scores.sum(axis=0))
        theta = theta + step
        if np.max(np.abs(step)) < 1e-10 * (1 + np.max(np.abs(theta))):
            break
    else:
        raise RuntimeError("tobit_fit did not converge in 200 Newton steps")
    ll, scores, hess = _tobit_parts(theta, y, cens, X, c)
    g, t = theta[:-1], theta[-1]
    cov_theta = cluster_cov(np.linalg.inv(-hess), scores, cluster)
    J = np.zeros((len(theta), len(theta)))
    J[:-1, :-1] = np.eye(len(g)) / t
    J[:-1, -1] = -g / t ** 2
    J[-1, -1] = -1 / t ** 2
    return {"b": g / t, "s": 1 / t, "cov": J @ cov_theta @ J.T, "ll": ll, "iterations": it, "n": len(y),
            "censored": int(cens.sum())}


def _tobit_het_parts(b: np.ndarray, g: np.ndarray, y: np.ndarray, cens: np.ndarray, c, X: np.ndarray,
                     Z: np.ndarray):
    """Log-likelihood, per-row scores, and Hessian in (b, g) of the
    right-censored Tobit with sigma_i = exp(Z_i g): y* = X b + sigma_i e.
    c is one censoring point or one per row."""
    mu, s = X @ b, np.exp(Z @ g)
    cc = np.broadcast_to(np.asarray(c, dtype=float), y.shape)
    p, q = X.shape[1], Z.shape[1]
    scores = np.zeros((len(y), p + q))
    hess = np.zeros((p + q, p + q))
    u = ~cens
    z = (y[u] - mu[u]) / s[u]
    Xu, Zu, su = X[u], Z[u], s[u]
    ll = float(np.sum(-np.log(su) - 0.5 * np.log(2 * np.pi) - 0.5 * z ** 2))
    scores[u, :p] = Xu * (z / su)[:, None]
    scores[u, p:] = Zu * (z ** 2 - 1)[:, None]
    hess[:p, :p] -= (Xu / su[:, None] ** 2).T @ Xu
    hess[:p, p:] -= 2 * (Xu * (z / su)[:, None]).T @ Zu
    hess[p:, p:] -= 2 * (Zu * (z ** 2)[:, None]).T @ Zu
    a = (mu[cens] - cc[cens]) / s[cens]
    lam = np.exp(log_ndtr_pdf(a) - special.log_ndtr(a))
    w = lam * (a + lam)
    Xc, Zc, sc = X[cens], Z[cens], s[cens]
    ll += float(np.sum(special.log_ndtr(a)))
    scores[cens, :p] = Xc * (lam / sc)[:, None]
    scores[cens, p:] = Zc * (-lam * a)[:, None]
    hess[:p, :p] -= (Xc * (w / sc ** 2)[:, None]).T @ Xc
    hess[:p, p:] += (Xc * ((w * a - lam) / sc)[:, None]).T @ Zc
    hess[p:, p:] -= (Zc * (w * a ** 2 - lam * a)[:, None]).T @ Zc
    hess[p:, :p] = hess[:p, p:].T
    return ll, scores, hess


def tobit_het_fit(y: np.ndarray, cens: np.ndarray, X: np.ndarray, Z: np.ndarray, cluster: list[str], c=1.0) -> dict:
    """Right-censored (at c, one value or one per row) Tobit with a sigma
    equation, log sigma_i = Z_i g; the first column of Z is the intercept.
    Newton steps on (b, g) from the tobit_fit solution, halved while the
    log-likelihood falls. Returns b, g, the cluster-robust covariance of
    (b, g), the log-likelihood, and the number of iterations."""
    _require_finite(y, X)
    _require_finite(y, Z)
    start = tobit_fit(y, cens, X, cluster, c)
    b = start["b"]
    g = np.zeros(Z.shape[1])
    g[0] = math.log(start["s"])
    p = X.shape[1]
    ll, scores, hess = _tobit_het_parts(b, g, y, cens, c, X, Z)
    for it in range(1, 201):
        step = -np.linalg.solve(hess, scores.sum(axis=0))
        k = 1.0
        while True:
            nb, ng = b + k * step[:p], g + k * step[p:]
            nll, nscores, nhess = _tobit_het_parts(nb, ng, y, cens, c, X, Z)
            if nll >= ll - 1e-12 * abs(ll) or k < 1e-8:
                break
            k /= 2
        b, g, ll, scores, hess = nb, ng, nll, nscores, nhess
        theta = np.concatenate([b, g])
        if np.max(np.abs(k * step)) < 1e-10 * (1 + np.max(np.abs(theta))):
            break
    else:
        raise RuntimeError("tobit_het_fit did not converge in 200 Newton steps")
    cov = cluster_cov(np.linalg.inv(-hess), scores, cluster)
    return {"b": b, "g": g, "cov": cov, "ll": ll, "iterations": it, "n": len(y), "censored": int(cens.sum())}


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson score 95% interval for k successes in n trials."""
    p = k / n
    den = 1 + Z95 ** 2 / n
    mid = (p + Z95 ** 2 / (2 * n)) / den
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def era_of(season: int) -> str:
    """The NBA_ERAS label ("1983-1994") holding this season start year."""
    for lo, hi in NBA_ERAS:
        if lo <= season <= hi:
            return f"{lo}-{hi}"
    raise ValueError(f"season {season} is outside NBA_ERAS")


def diff_interval(est1: float, se1: float, est2: float, se2: float) -> tuple[float, float, float, float]:
    """est2 - est1 with se sqrt(se1^2 + se2^2) and a 95% normal interval.
    Valid for fits on disjoint, independent clusters (separate eras)."""
    d, se = est2 - est1, math.sqrt(se1 ** 2 + se2 ** 2)
    return d, se, d - Z95 * se, d + Z95 * se


def summary_path(game_id: str) -> Path:
    return SUMMARY / league_from_game_id(game_id) / str(season_from_game_id(game_id)) / f"{game_id}.json.gz"


def read_summary(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def parse_summary(response: dict) -> dict:
    """The fields this study uses from one V3 response.

    status is "ok" or "no_record" (null gameId). attendance is missing when
    the feed gives 0 or null. sellout is the feed's 0 or 1 flag, missing when
    absent. v3HomeTeamId and v3RoadTeamId are missing when 0 or null.
    """
    s = response.get("boxScoreSummary") or {}
    arena = s.get("arena") or {}
    if not s.get("gameId"):
        return {
            "status": "no_record", "v3HomeTeamId": None, "v3RoadTeamId": None, "isNeutral": None,
            "attendance": None, "sellout": None, "arenaId": None, "arenaName": None, "gameTimeUTC": None,
        }
    att = s.get("attendance")
    sell = s.get("sellout")
    return {
        "status": "ok",
        "v3HomeTeamId": s.get("homeTeamId") or None,
        "v3RoadTeamId": s.get("awayTeamId") or None,
        "isNeutral": None if s.get("isNeutral") is None else bool(s["isNeutral"]),
        "attendance": int(att) if att else None,
        "sellout": None if sell is None or sell == "" else int(sell),
        "arenaId": arena.get("arenaId") or None,
        "arenaName": arena.get("arenaName") or None,
        "gameTimeUTC": s.get("gameTimeUTC"),
    }


# The road draw (part 2, decision 16 in docs/design.md).
ROAD_COLS = ["gameId", "league", "season", "homeTeamId", "roadTeamId", "gameDate", "arenaId", "attendance", "tier",
             "capacity", "share", "censored", "secondArena", "winPctToDate", "roadPriorGames",
             "roadWinPctToDate", "roadLastWinPct", "fri", "sat", "sun"]
PROFILE_CRIT = Z95 ** 2   # chi-square(1) 95% point for the profile-likelihood bound


def road_frame(games: pl.DataFrame, cap: pl.DataFrame, records: pl.DataFrame) -> pl.DataFrame:
    """One row per home game for the road draw: status ok, not neutral,
    attendance present, not COVID, the home team with PRIOR_MIN or more
    prior games. Every arena block enters, a secondary one too
    (secondArena 1, decision 16); share and censored only in repeat and
    flag blocks. The road team's record before the game and last season
    (missing for an expansion team) come with it; no previous season is
    needed for the home team."""
    covid = pl.lit(False)
    for lg, seasons in COVID_SEASONS.items():
        covid = covid | ((pl.col("league") == lg) & pl.col("season").is_in(list(seasons)))
    g = games.filter((pl.col("status") == "ok") & ~pl.col("neutral") & pl.col("attendance").is_not_null() & ~covid)
    blocks = cap.select("league", "season", "homeTeamId", "arenaId", "tier", "capacity")
    home = records.select("gameId", pl.col("teamId").alias("homeTeamId"), "priorGames", "priorWins")
    road = records.select("gameId", pl.col("teamId").alias("roadTeamId"), pl.col("priorGames").alias("roadPriorGames"),
                          pl.col("priorWins").alias("roadPriorWins"))
    last = (records.group_by("league", "season", "teamId").agg(pl.col("seasonWins").first(), pl.col("seasonGames").first())
            .select("league", (pl.col("season") + 1).alias("season"), pl.col("teamId").alias("roadTeamId"),
                    (pl.col("seasonWins") / pl.col("seasonGames")).alias("roadLastWinPct")))
    est = pl.col("tier").is_in(["repeat", "flag"])
    share = pl.col("attendance") / pl.col("capacity")
    dow = pl.col("gameDate").str.to_date().dt.weekday()
    return (
        g.join(blocks, on=["league", "season", "homeTeamId", "arenaId"], how="left", nulls_equal=True)
        .join(home, on=["gameId", "homeTeamId"])
        .join(road, on=["gameId", "roadTeamId"])
        .join(last, on=["league", "season", "roadTeamId"], how="left")
        .filter(pl.col("priorGames") >= PRIOR_MIN)
        .with_columns(
            pl.when(est).then(share).alias("share"),
            pl.when(est).then(share >= 1).alias("censored"),
            (pl.col("tier") == "secondary").cast(pl.Int64).alias("secondArena"),
            (pl.col("priorWins") / pl.col("priorGames")).alias("winPctToDate"),
            pl.when(pl.col("roadPriorGames") > 0).then(pl.col("roadPriorWins") / pl.col("roadPriorGames"))
            .alias("roadWinPctToDate"),
            (dow == 5).cast(pl.Int64).alias("fri"), (dow == 6).cast(pl.Int64).alias("sat"),
            (dow == 7).cast(pl.Int64).alias("sun"),
        )
        .select(ROAD_COLS)
        .sort("gameId")
    )


def venue_moves(frame: pl.DataFrame, cap: pl.DataFrame, venues: pl.DataFrame) -> pl.DataFrame:
    """Adds demandMove and otherVenue (0/1) to a road frame (decision 16,
    revised November 13, 2026). A game at a second venue (secondArena 1)
    is a demand move when the home team's main block that season (its
    largest non-secondary block, ties to the smaller arenaId) has a repeat
    or flag estimate and the venue's capacity is larger than it. Venue
    capacity: the median NBA repeat or flag estimate for the arenaId when
    there is one, else the venues table (arenaId, capacity; from
    Wikipedia). Every other second-venue game is otherVenue."""
    main = (cap.filter(pl.col("tier") != "secondary").sort(["games", "arenaId"], descending=[True, False])
            .group_by("league", "season", "homeTeamId", maintain_order=True).first()
            .select("league", "season", "homeTeamId",
                    pl.when(pl.col("tier").is_in(["repeat", "flag"])).then(pl.col("capacity")).alias("mainEst")))
    nba = (cap.filter((pl.col("league") == "nba") & pl.col("tier").is_in(["repeat", "flag"]))
           .group_by("arenaId").agg(pl.col("capacity").median().alias("nbaCap")))
    vc = (venues.select("arenaId", pl.col("capacity").cast(pl.Float64).alias("wikiCap"))
          .join(nba, on="arenaId", how="full", coalesce=True)
          .select("arenaId", pl.coalesce("nbaCap", "wikiCap").alias("venueCap")))
    demand = (pl.col("secondArena") == 1) & pl.col("mainEst").is_not_null() & (pl.col("venueCap") > pl.col("mainEst"))
    return (frame.join(main, on=["league", "season", "homeTeamId"], how="left")
            .join(vc, on="arenaId", how="left")
            .with_columns(demand.fill_null(False).cast(pl.Int64).alias("demandMove"))
            .with_columns(((pl.col("secondArena") == 1) & (pl.col("demandMove") == 0)).cast(pl.Int64).alias("otherVenue"))
            .drop("mainEst", "venueCap"))


def dummy_design(frame: pl.DataFrame, covars: list[str], factors: list[str]) -> tuple[np.ndarray, list[str]]:
    """Intercept, the covars, then one dummy per level of each factor
    column after its smallest (the base level), named factor_level."""
    cols = [np.ones(frame.height)] + [frame[c].cast(pl.Float64).to_numpy() for c in covars]
    names = ["intercept", *covars]
    for var in factors:
        v = frame[var].to_numpy()
        for lev in sorted(set(v.tolist()))[1:]:
            cols.append((v == lev).astype(float))
            names.append(f"{var}_{lev}")
    return np.column_stack(cols), names


def centered(b: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Effects of k levels from the k - 1 non-base dummy coefficients b
    (the base level is 0), each minus the mean of all k, with se from cov
    (the k - 1 square block) by the delta method: A b and diag(A cov A')."""
    k = len(b) + 1
    A = np.vstack([np.zeros(k - 1), np.eye(k - 1)]) - 1.0 / k
    return A @ b, np.sqrt(np.einsum("ij,jk,ik->i", A, cov, A))


def tobit_ll_offset(y: np.ndarray, cens: np.ndarray, X: np.ndarray, cluster: list[str], o: np.ndarray) -> dict:
    """tobit_fit with a known offset o (y* = X b + o + e): fits y - o
    censored at 1 - o."""
    return tobit_fit(y - o, cens, X, cluster, c=1.0 - o)


def profile_lower(y: np.ndarray, cens: np.ndarray, X: np.ndarray, cluster: list[str], dk: np.ndarray,
                  ll_sup: float, tol: float = 1e-11) -> tuple[float, dict]:
    """The 95% profile-likelihood lower bound for the coefficient d of the
    0/1 column dk when every row with dk = 1 is censored, so the MLE of d
    is infinite and ll_sup (the fit without those rows) is the supremum.
    Bisection on 2 (ll_sup - ll(d)) = PROFILE_CRIT, ll(d) the Tobit with
    d dk as an offset; it falls as d rises. Returns d and the fit at d."""
    def deficit(d):
        fit = tobit_ll_offset(y, cens, X, cluster, d * dk)
        return 2 * (ll_sup - fit["ll"]) - PROFILE_CRIT, fit
    lo, hi, step = 0.0, 0.0, 0.1
    while deficit(hi)[0] > 0:
        hi += step
        step *= 2
    step = 0.1
    while deficit(lo)[0] <= 0:
        lo -= step
        step *= 2
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if deficit(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
    d = (lo + hi) / 2
    return d, deficit(d)[1]


# Part 3: star absence (decision 17 in docs/design.md).
# The play-by-play archive of the family's shared layer
# (basketball-analysis-tools/pbp_history.py): one parquet file of
# PlayByPlayV3 events per league and season start year, regular season.
ARCHIVE = FAMILY / ".pbp-archive" / "events"
STAR_SEASONS = {"nba": range(1996, 2026), "wnba": range(1997, 2027)}
STAR_TOP = {"nba": 25, "wnba": 10}   # stars: the league's top scorers to date
STAR_MIN_GAMES = 5                   # games played before a player can rank
PERSON_MAX = 1_000_000_000           # team IDs (1610612737 on, 1611661313 on) are not players
PTS_RE = r"\((\d+) PTS\)"
BENCH_FOUL_RE = r"T\.FOUL|[Tt]echnical|Unsportsmanlike"   # a technical: no proof the player played
EVENT_COLS = ["gameId", "actionType", "personId", "teamId", "description", "home_id", "away_id"]


def archive_path(league: str, season: int) -> Path:
    return ARCHIVE / f"{league}_{season}_rs.parquet"


def player_games(events: pl.DataFrame) -> pl.DataFrame:
    """One row per game, team, and player who appears: gameId, teamId,
    personId, pts. A player appears when a row names the player's person ID
    (above 0, below PERSON_MAX) with a team that plays in the game; rows
    whose team is neither side (fouls and ejections on staff, replay rows)
    leave, and so do technical fouls and ejections, which a player who
    sits out can get from the bench (33 V3 inactives had only such rows,
    November 25, 2026). A Substitution row names the player who goes OUT,
    so a player who comes in, logs nothing, and stays on to the end has no
    row (decision 17). Points: the largest running total "(N PTS)" on the
    player's made shots and free throws (shotValue is 0 outside recent NBA
    seasons)."""
    pts = (pl.when(pl.col("actionType").is_in(["Made Shot", "Free Throw"]))
           .then(pl.col("description").str.extract(PTS_RE, 1).cast(pl.Int64)))
    bench = (pl.col("actionType") == "Ejection") | (
        (pl.col("actionType") == "Foul") & pl.col("description").fill_null("").str.contains(BENCH_FOUL_RE))
    return (
        events.filter((pl.col("personId") > 0) & (pl.col("personId") < PERSON_MAX)
                      & ((pl.col("teamId") == pl.col("home_id")) | (pl.col("teamId") == pl.col("away_id")))
                      & ~bench)
        .group_by("gameId", "teamId", "personId")
        .agg(pts.max().fill_null(0).cast(pl.Int64).alias("pts"))
        .select("gameId", pl.col("teamId").cast(pl.Int64), pl.col("personId").cast(pl.Int64), "pts")
        .sort("gameId", "teamId", "personId")
    )


def team_games(games: pl.DataFrame, played: set[str]) -> pl.DataFrame:
    """One row per game and side for games in `played` (games with archive
    events): gameId, league, season, gameDate (a date), teamId, home (1/0),
    and prevDate, the date of the team's previous such game that season."""
    g = games.filter(pl.col("gameId").is_in(list(played)) & pl.col("homeTeamId").is_not_null())
    sides = pl.concat([
        g.select("gameId", "league", "season", "gameDate", pl.col("homeTeamId").alias("teamId"), pl.lit(1).alias("home")),
        g.select("gameId", "league", "season", "gameDate", pl.col("roadTeamId").alias("teamId"), pl.lit(0).alias("home")),
    ])
    return (sides.with_columns(pl.col("gameDate").str.to_date(), pl.col("teamId").cast(pl.Int64),
                               pl.col("home").cast(pl.Int64))
            .sort("league", "season", "teamId", "gameDate", "gameId")
            .with_columns(pl.col("gameDate").shift(1).over("league", "season", "teamId").alias("prevDate")))


def stars_to_date(apps: pl.DataFrame, dates: pl.DataFrame) -> pl.DataFrame:
    """The stars before each game date: league, season, gameDate, personId,
    rank. apps: one row per appearance (league, season, gameDate, personId,
    pts). dates: league, season, gameDate. A player's points per game over
    appearances strictly before the date, with STAR_MIN_GAMES or more;
    the top STAR_TOP[league], ties to more points, then the lower ID."""
    cum = (apps.sort("league", "season", "personId", "gameDate")
           .with_columns(pl.col("pts").cum_sum().over("league", "season", "personId").alias("cpts"),
                         pl.col("pts").cum_count().over("league", "season", "personId").cast(pl.Int64).alias("cgp"))
           .select("league", "season", "personId", "gameDate", "cpts", "cgp").sort("gameDate"))
    players = apps.select("league", "season", "personId").unique()
    grid = dates.unique().join(players, on=["league", "season"]).sort("gameDate")
    top = pl.col("league").replace_strict(STAR_TOP, return_dtype=pl.Int64)
    return (grid.join_asof(cum, on="gameDate", by=["league", "season", "personId"], strategy="backward",
                           allow_exact_matches=False, check_sortedness=False)
            .filter(pl.col("cgp") >= STAR_MIN_GAMES)
            .with_columns((pl.col("cpts") / pl.col("cgp")).alias("ppg"))
            .sort(["league", "season", "gameDate", "ppg", "cpts", "personId"],
                  descending=[False, False, False, True, True, False])
            .with_columns((pl.col("personId").cum_count().over("league", "season", "gameDate")).cast(pl.Int64).alias("rank"))
            .filter(pl.col("rank") <= top)
            .select("league", "season", "gameDate", "personId", "rank")
            .sort("league", "season", "gameDate", "rank"))


STAR_VARS = ["homeStars", "roadStars", "homeOutKnown", "homeOutSurprise", "roadOutKnown", "roadOutSurprise"]


STANDINGS = ROOT / "data" / "raw" / "standings"
STANDINGS_SCHEMA = {"teamId": pl.Int64, "conference": pl.Utf8, "teamCity": pl.Utf8, "wins": pl.Int64,
                    "losses": pl.Int64}


def standings_path(league: str, season: int) -> Path:
    return STANDINGS / f"{league}_{season}.json.gz"


def parse_standings(response: dict) -> pl.DataFrame:
    """teamId, conference, teamCity, wins, losses from one LeagueStandingsV3
    response (its first result set)."""
    rs = response["resultSets"][0]
    h = rs["headers"]
    rows = [(int(r[h.index("TeamID")]), r[h.index("Conference")], r[h.index("TeamCity")],
             int(r[h.index("WINS")]), int(r[h.index("LOSSES")])) for r in rs["rowSet"]]
    return pl.DataFrame(rows, schema=STANDINGS_SCHEMA, orient="row").sort("teamId")


def read_standings(league: str, season: int) -> pl.DataFrame:
    with gzip.open(standings_path(league, season), "rt", encoding="utf-8") as f:
        return parse_standings(json.load(f))


# Part 3, the other drivers (decision 18).
RACE_GAMES = {"nba": 3.0, "wnba": 2.0}   # within this many games of the line
RACE_LATE = 0.75                         # share of the season played before the race counts
WNBA_LEAGUE_WIDE = 2016                  # WNBA playoff seeding is league-wide from this season
NEW_ARENA_DAYS = 365                     # an arena opened this close to the season counts as new
SEASON_START = {"nba": (10, 1), "wnba": (5, 15)}
# A team ID whose first season was a move, not an expansion: the New
# Orleans Hornets (the Charlotte franchise) in 2002.
RELOCATED_IDS = {("nba", 1610612740, 2002)}


def postseason_path(league: str, season: int, kind: str) -> Path:
    """The playoff ("po") or play-in ("pi") log file of a season."""
    year = season + 1 if league == "nba" else season
    return GAMELOGS / f"{league}_{year}_{kind}.csv"


def postseason_teams(league: str, season: int) -> set[int]:
    """Team IDs in the season's playoff or play-in logs."""
    ids: set[int] = set()
    for kind in ("po", "pi"):
        p = postseason_path(league, season, kind)
        if p.exists():
            ids |= {int(t) for t in pl.read_csv(p, infer_schema_length=0)["TEAM_ID"].to_list()}
    return ids


def race_groups(standings: pl.DataFrame, post: pl.DataFrame) -> pl.DataFrame:
    """league, season, teamId, grp, k: each team's seeding group (its
    conference; the whole WNBA from WNBA_LEAGUE_WIDE) and the number of
    postseason teams in that group. standings: league, season, teamId,
    conference. post: league, season, teamId (postseason teams)."""
    g = standings.with_columns(
        pl.when((pl.col("league") == "wnba") & (pl.col("season") >= WNBA_LEAGUE_WIDE))
        .then(pl.lit("League")).otherwise(pl.col("conference")).alias("grp"))
    k = (g.join(post, on=["league", "season", "teamId"]).group_by("league", "season", "grp")
         .agg(pl.len().cast(pl.Int64).alias("k")))
    return g.join(k, on=["league", "season", "grp"], how="left").with_columns(pl.col("k").fill_null(0)) \
        .select("league", "season", "teamId", "grp", "k")


def race_vars(records: pl.DataFrame, dates: pl.DataFrame, groups: pl.DataFrame) -> pl.DataFrame:
    """gameId, teamId, gamesFromLine, inRace for every team-game of records.
    records: gameId, teamId, league, season, gameDate (a date), win (0/1),
    priorGames, seasonGames. dates: league, season, gameDate (the dates to
    evaluate). groups: race_groups rows. Before each game, the
    group's wins minus losses to date (games strictly before the date);
    lineIn and lineOut are the k-th and (k + 1)-th largest. A team above
    lineOut is (W - L - lineOut) / 2 games inside, any other team
    (lineIn - (W - L)) / 2 games outside (0 in a tie at the line). In the
    race: RACE_LATE of the season played, and within RACE_GAMES[league]."""
    r = records.join(groups, on=["league", "season", "teamId"])
    cum = (r.sort("gameDate", "league", "season", "teamId").with_columns(
        (2 * pl.col("win") - 1).cum_sum().over("league", "season", "teamId").alias("diff"))
        .select("league", "season", "teamId", pl.col("gameDate").alias("d"), "diff"))
    # join_asof needs both sides sorted on the key; dates may come in any
    # order (a unique() upstream), and an unsorted left side gives wrong
    # matches that change from run to run.
    grid = (dates.join(groups, on=["league", "season"]).sort("gameDate", "league", "season", "teamId")
            .join_asof(cum.rename({"d": "gameDate"}).sort("gameDate"), on="gameDate",
                       by=["league", "season", "teamId"], strategy="backward", allow_exact_matches=False,
                       check_sortedness=False)
            .with_columns(pl.col("diff").fill_null(0)))
    lines = (grid.sort("diff", descending=True).group_by("league", "season", "gameDate", "grp")
             .agg(pl.col("diff").alias("v"), pl.col("k").first())
             # k = 0 would ask for index -1, which polars reads from the end.
             .with_columns(pl.when(pl.col("k") >= 1).then(pl.col("v").list.get(pl.col("k") - 1, null_on_oob=True))
                           .alias("lineIn"),
                           pl.col("v").list.get(pl.col("k"), null_on_oob=True).alias("lineOut"))
             .drop("v", "k"))
    own = (grid.join(lines, on=["league", "season", "gameDate", "grp"])
           .with_columns(pl.when(pl.col("diff") > pl.col("lineOut"))
                         .then((pl.col("diff") - pl.col("lineOut")) / 2)
                         .otherwise((pl.col("lineIn") - pl.col("diff")) / 2).alias("gamesFromLine")))
    late = pl.col("priorGames") >= RACE_LATE * pl.col("seasonGames")
    near = pl.col("gamesFromLine") <= pl.col("league").replace_strict(RACE_GAMES, return_dtype=pl.Float64)
    return (r.join(own.select("league", "season", "gameDate", "teamId", "gamesFromLine"),
                   on=["league", "season", "gameDate", "teamId"], how="left")
            .with_columns((late & near).fill_null(False).cast(pl.Int64).alias("inRace"))
            .select("gameId", "teamId", "gamesFromLine", "inRace").sort("gameId", "teamId"))


def new_arenas(openings: pl.DataFrame) -> pl.DataFrame:
    """league, teamId, firstSeason for the moves that count: the arena
    opened (or reopened after a rebuild) at most NEW_ARENA_DAYS before the
    start of the team's first season there (October 1 NBA, May 15 WNBA;
    an arena that opened during that season counts)."""
    rows = []
    for lg, t, opened, reopened, s in openings.select("league", "teamId", "opened", "reopened",
                                                      "firstSeason").iter_rows():
        o = datetime.strptime(reopened or opened, "%Y-%m-%d")
        m, d = SEASON_START[lg]
        if (datetime(s, m, d) - o).days <= NEW_ARENA_DAYS:
            rows.append((lg, t, s))
    return pl.DataFrame(rows, schema={"league": pl.Utf8, "teamId": pl.Int64, "firstSeason": pl.Int64}, orient="row")


SIGMA_PRE, SIGMA_BOOM, SIGMA_POST = (1989, 1993), (1994, 1999), (2000, 2004)   # decision 19


def arena_groups(openings: pl.DataFrame, presence: pl.DataFrame) -> pl.DataFrame:
    """teamId, group ("mover" or "stayer") for decision 19, NBA only.
    openings: the arena table; presence: league, season, teamId. A team
    counts only with the same ID in every season SIGMA_PRE[0] to
    SIGMA_POST[1]. Stayer: no table row in those seasons. Mover: exactly
    one, counted by new_arenas, with first season in SIGMA_BOOM."""
    lo, hi = SIGMA_PRE[0], SIGMA_POST[1]
    o = openings.filter(pl.col("league") == "nba")
    counted = {(t, s) for t, s in new_arenas(o).select("teamId", "firstSeason").iter_rows()}
    seasons = (presence.filter((pl.col("league") == "nba") & pl.col("season").is_between(lo, hi))
               .group_by("teamId").agg(pl.col("season").n_unique().alias("n")))
    full = sorted(seasons.filter(pl.col("n") == hi - lo + 1)["teamId"].to_list())
    rows = []
    for t in full:
        moves = [s for s in o.filter((pl.col("teamId") == t) & pl.col("firstSeason").is_between(lo, hi))["firstSeason"]]
        if not moves:
            rows.append((t, "stayer"))
        elif len(moves) == 1 and (t, moves[0]) in counted and SIGMA_BOOM[0] <= moves[0] <= SIGMA_BOOM[1]:
            rows.append((t, "mover"))
    return pl.DataFrame(rows, schema={"teamId": pl.Int64, "group": pl.Utf8}, orient="row")


def arena_vars(frame: pl.DataFrame, arenas: pl.DataFrame) -> pl.DataFrame:
    """Adds newArena1 (the home team's first season in a new arena) and
    newArena23 (its second and third) to a frame with league, season, and
    homeTeamId."""
    a = arenas.rename({"teamId": "homeTeamId"})
    j = (frame.select("league", "season", "homeTeamId").unique()
         .join(a, on=["league", "homeTeamId"], how="left")
         .with_columns((pl.col("season") - pl.col("firstSeason")).alias("age"))
         .group_by("league", "season", "homeTeamId")
         .agg((pl.col("age") == 0).sum().cast(pl.Int64).alias("newArena1"),
              pl.col("age").is_between(1, 2).sum().cast(pl.Int64).alias("newArena23")))
    return frame.join(j, on=["league", "season", "homeTeamId"], how="left")


CITY_ALIASES = {"LA": "Los Angeles"}   # the standings call the Clippers "LA" from 2015-16


def team_seasons(presence: pl.DataFrame) -> pl.DataFrame:
    """league, teamId, season, expansion1, relocation1. presence: league,
    season, teamId, teamCity (one row per team-season; teamCity may be
    missing outside the standings seasons). expansion1: the team ID played
    this season but not the one before (a first season or a return),
    except RELOCATED_IDS, which are relocation1. relocation1 also: the
    city differs from the previous season's, both known, and the team had
    no earlier season in it (the Hornets' 2007 return to New Orleans is not
    a move). City names pass through CITY_ALIASES first."""
    p = (presence.with_columns(pl.col("teamCity").replace(CITY_ALIASES))
         .sort("league", "teamId", "season").with_columns(
        pl.col("season").shift(1).over("league", "teamId").alias("prev"),
        pl.col("teamCity").shift(1).over("league", "teamId").alias("prevCity"),
        pl.col("season").min().over("league", "teamId", "teamCity").alias("cityFirst")))
    moved_id = pl.struct("league", "teamId", "season").is_in(
        [{"league": a, "teamId": b, "season": c} for a, b, c in sorted(RELOCATED_IDS)])
    fresh = pl.col("prev").is_null() | (pl.col("season") - pl.col("prev") > 1)
    city = ((pl.col("prev") == pl.col("season") - 1) & (pl.col("teamCity") != pl.col("prevCity"))
            & (pl.col("cityFirst") == pl.col("season")))
    return p.select("league", "teamId", "season",
                    (fresh & ~moved_id).cast(pl.Int64).alias("expansion1"),
                    (moved_id | city.fill_null(False)).cast(pl.Int64).alias("relocation1"))


ARENA_TZ = {"Eastern": "America/New_York", "Central": "America/Chicago", "Mountain": "America/Denver",
            "Pacific": "America/Los_Angeles"}
DAY_GAME_HOUR = 15   # a game that starts before 3 pm local time is a day game


def local_hour(response: dict) -> int | None:
    """The local start hour of a game from its V3 response: gameTimeUTC in
    the arena's time zone (arenaTimezone; an Arizona arena keeps no
    daylight saving, America/Phoenix). None when either is missing or the
    zone is not one of the four (games abroad, null records)."""
    s = response.get("boxScoreSummary") or {}
    arena = s.get("arena") or {}
    zone, utc = arena.get("arenaTimezone"), s.get("gameTimeUTC")
    if zone not in ARENA_TZ or not utc:
        return None
    name = "America/Phoenix" if zone == "Mountain" and arena.get("arenaState") == "AZ" else ARENA_TZ[zone]
    t =datetime.strptime(utc[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=ZoneInfo("UTC"))
    return t.astimezone(ZoneInfo(name)).hour


def home_games_left(games: pl.DataFrame) -> pl.DataFrame:
    """gameId and homeGamesLeft: the home team's home games after this one
    in the season (0 for its final home game), over the games that are not
    neutral, ordered by date and then game ID."""
    return (games.filter(~pl.col("neutral") & pl.col("homeTeamId").is_not_null())
            .sort("league", "season", "homeTeamId", "gameDate", "gameId")
            .with_columns((pl.len().over("league", "season", "homeTeamId")
                           - pl.int_range(1, pl.len() + 1).over("league", "season", "homeTeamId"))
                          .cast(pl.Int64).alias("homeGamesLeft"))
            .select("gameId", "homeGamesLeft"))


def team_trend(frame: pl.DataFrame, unit: str) -> tuple[np.ndarray, list[str]]:
    """One column per level of unit (every level, no base): months (30
    days) since the first game date of the row's league-season, on the
    unit's rows, else 0. Named trend_level. Why: in the WNBA, attendance
    rises late in some team-seasons faster than the league's month
    dummies allow, and a star's season-ending absence falls in that
    stretch (the star-absence check of November 26, 2026). With unit
    dummies already in the design, these give each unit its own slope."""
    d = frame.select(pl.col("gameDate").cast(pl.Utf8).str.to_date(), "league", "season", unit)
    t = ((d["gameDate"] - d.select(pl.col("gameDate").min().over("league", "season"))["gameDate"])
         .dt.total_days().cast(pl.Float64) / 30.0).to_numpy()
    v = frame[unit].to_numpy()
    levs = sorted(set(v.tolist()))
    cols = [np.where(v == lev, t, 0.0) for lev in levs]
    return np.column_stack(cols) if cols else np.zeros((frame.height, 0)), [f"trend_{lev}" for lev in levs]


def nested_dummies(frame: pl.DataFrame, var: str, within: str) -> tuple[np.ndarray, list[str]]:
    """One 0/1 column per level of var, except the smallest level inside
    each value of within, named var_level. Why: with home team-season and
    road team-season dummies, each season's road dummies sum to the same
    season indicator as its home dummies, so one road level per season must
    go (28 exact collinearities in the first NBA star fit, November 25,
    2026)."""
    pairs = sorted(set(zip(frame[within].to_list(), frame[var].to_list())))
    base, keep = set(), []
    for w, lev in pairs:
        if w in base:
            keep.append(lev)
        else:
            base.add(w)
    v = frame[var].to_numpy()
    cols = [(v == lev).astype(float) for lev in sorted(keep)]
    return np.column_stack(cols) if cols else np.zeros((frame.height, 0)), [f"{var}_{lev}" for lev in sorted(keep)]


def star_rows(pg: pl.DataFrame, tg: pl.DataFrame) -> pl.DataFrame:
    """One row per game, team, and star who counts for that team: gameId,
    league, teamId, home, personId, absent, known (booleans). pg:
    player_games rows; tg: team_games rows. A star counts for a team in a
    game when the star appears for it, or is absent: the star's latest
    appearance before the date was for that team, and the star's next
    appearance on or after the date (if any) is for it too, so a traded
    star is not absent for the old team. An absence is known when that
    latest appearance came before the team's previous game, a surprise
    when it came in it."""
    side = tg.select("gameId", "league", "season", "gameDate", "teamId")
    apps = pg.join(side, on=["gameId", "teamId"])
    dates = tg.select("league", "season", "gameDate").unique()
    stars = stars_to_date(apps, dates)
    a = apps.select("league", "season", "personId", "gameDate", pl.col("teamId").alias("t")).sort("gameDate")
    last = (stars.sort("gameDate")
            .join_asof(a.rename({"t": "lastTeam"}).with_columns(pl.col("gameDate").alias("lastDate")), on="gameDate",
                       by=["league", "season", "personId"], strategy="backward", allow_exact_matches=False,
                       check_sortedness=False)
            .join_asof(a.rename({"t": "nextTeam"}), on="gameDate", by=["league", "season", "personId"],
                       strategy="forward", allow_exact_matches=True, check_sortedness=False))
    cand = last.join(tg, on=["league", "season", "gameDate"])
    here = pg.select("gameId", "personId", pl.col("teamId").alias("appTeam"))
    cand = cand.join(here, on=["gameId", "personId"], how="left")
    present = (pl.col("appTeam") == pl.col("teamId")).fill_null(False)
    absent = (pl.col("appTeam").is_null() & (pl.col("lastTeam") == pl.col("teamId"))
              & (pl.col("nextTeam").is_null() | (pl.col("nextTeam") == pl.col("teamId")))).fill_null(False)
    return (cand.with_columns(absent.alias("absent"), present.alias("present"))
            .filter(pl.col("present") | pl.col("absent"))
            .with_columns((pl.col("absent") & (pl.col("lastDate") < pl.col("prevDate")).fill_null(False)).alias("known"))
            .select("gameId", "league", "teamId", "home", "personId", "absent", "known")
            .sort("gameId", "teamId", "personId"))


def star_game_vars(pg: pl.DataFrame, tg: pl.DataFrame) -> pl.DataFrame:
    """Per game (every game of tg): gameId and STAR_VARS, counts of the
    star_rows of each side: stars, known absences, surprise absences."""
    counts = (star_rows(pg, tg).group_by("gameId", "home")
              .agg(pl.len().alias("stars"), pl.col("known").sum().alias("known"),
                   (pl.col("absent") & ~pl.col("known")).sum().alias("surprise")))
    out = tg.select("gameId").unique()
    for h, pre in ((1, "home"), (0, "road")):
        c = counts.filter(pl.col("home") == h).select(
            "gameId", pl.col("stars").alias(f"{pre}Stars"), pl.col("known").alias(f"{pre}OutKnown"),
            pl.col("surprise").alias(f"{pre}OutSurprise"))
        out = out.join(c, on="gameId", how="left")
    return out.select("gameId", *[pl.col(v).fill_null(0).cast(pl.Int64) for v in STAR_VARS]).sort("gameId")
