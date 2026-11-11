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
no record of comes back with HTTP 200 and a null gameId (every WNBA 2020
bubble game tried, November 11, 2026); its status is "no_record". A record
whose attendance is 0 or null has attendance missing: the feed writes 0
when no count was kept (WNBA 1997, 2002, and 2003).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl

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


REPEAT_MIN = 3   # step 3 diagnostic only; the capacity rule is step 4's


def repeat_value(attendance: list[int | None], min_count: int = REPEAT_MIN) -> int | None:
    """The most common attendance value that occurs min_count or more times
    (ties go to the higher value); None when no value repeats that often.
    A step 3 diagnostic for the sellout flag, not the capacity rule."""
    counts: dict[int, int] = {}
    for a in attendance:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    best = [(n, v) for v, n in counts.items() if n >= min_count]
    return max(best)[1] if best else None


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
