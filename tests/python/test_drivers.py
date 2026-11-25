"""The part 3 driver functions in lib.py (decision 18) against hand
fixtures. tests/R/test_drivers.R asserts the same results for R/functions.R.

Race fixture: WNBA 2010, one conference of four teams (1, 2, 3, 4), k = 2,
four game days:
  day 1: 1 beats 2, 3 beats 4      day 3: 1 beats 4, 3 beats 2
  day 2: 1 beats 3, 2 beats 4      day 4: 1 beats 2, 3 beats 4
Before day 2: 1 and 3 at +1, 2 and 4 at -1 (lineIn +1, lineOut -1).
Before day 4: 1 at +3, 3 at +1, 2 at -1, 4 at -3 (lineIn +1, lineOut -1).
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[2]
DAYS = [(1, 1, 2), (1, 3, 4), (2, 1, 3), (2, 2, 4), (3, 1, 4), (3, 3, 2), (4, 1, 2), (4, 3, 4)]


@pytest.fixture(scope="module")
def lib():
    spec = importlib.util.spec_from_file_location("att_lib_drivers", REPO / "python" / "lib.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["att_lib_drivers"] = mod
    spec.loader.exec_module(mod)
    return mod


def race_records() -> pl.DataFrame:
    rows = []
    for i, (d, w, l) in enumerate(DAYS):
        g = f"g{i}"
        rows += [(g, w, d, 1), (g, l, d, 0)]
    r = pl.DataFrame(rows, schema=["gameId", "teamId", "day", "win"], orient="row").with_columns(
        pl.lit("wnba").alias("league"), pl.lit(2010).alias("season"),
        pl.date(2010, 6, pl.col("day")).alias("gameDate"))
    return r.sort("teamId", "day").with_columns(
        (pl.col("win").cum_count().over("teamId") - 1).cast(pl.Int64).alias("priorGames"),
        pl.lit(4).alias("seasonGames")).drop("day")


def groups(lib) -> pl.DataFrame:
    st = pl.DataFrame({"league": ["wnba"] * 4, "season": [2010] * 4, "teamId": [1, 2, 3, 4],
                       "conference": ["East"] * 4})
    post = pl.DataFrame({"league": ["wnba"] * 2, "season": [2010] * 2, "teamId": [1, 3]})
    return lib.race_groups(st, post)


def test_race_groups_and_league_wide_rule(lib):
    g = groups(lib)
    assert g["k"].to_list() == [2, 2, 2, 2] and set(g["grp"]) == {"East"}
    st = pl.DataFrame({"league": ["wnba", "wnba", "nba"], "season": [2016, 2016, 2016], "teamId": [1, 2, 3],
                       "conference": ["East", "West", "East"]})
    post = pl.DataFrame({"league": ["wnba", "wnba"], "season": [2016, 2016], "teamId": [1, 2]})
    g = lib.race_groups(st, post).sort("teamId")
    assert g["grp"].to_list() == ["League", "League", "East"]
    assert g["k"].to_list() == [2, 2, 0]


def test_race_vars_any_date_order(lib):
    # join_asof needs a sorted left side; dates in reverse order must give
    # the same answer (a bug of November 25, 2026: the result changed run
    # to run with the order of a unique()).
    # The 4-team fixture is too small to show it: 2 seasons, 2 conferences
    # of 4, 40 days of random results (seeded).
    import datetime as dt
    import random
    rng, rows = random.Random(1), []
    for season in (2010, 2011):
        for day in range(40):
            teams = list(range(1, 9))
            rng.shuffle(teams)
            for a in range(0, 8, 2):
                w = rng.random() < 0.5
                for t, win in ((teams[a], w), (teams[a + 1], not w)):
                    rows.append({"gameId": f"{season}-{day}-{a}", "teamId": t, "league": "wnba", "season": season,
                                 "gameDate": dt.date(season, 5, 1) + dt.timedelta(days=day), "win": int(win)})
    r = (pl.DataFrame(rows).sort("teamId", "gameDate")
         .with_columns(pl.int_range(pl.len()).over("season", "teamId").alias("priorGames"),
                       pl.lit(40).alias("seasonGames")))
    st = pl.DataFrame({"league": ["wnba"] * 16, "season": [2010] * 8 + [2011] * 8, "teamId": list(range(1, 9)) * 2,
                       "conference": (["East"] * 4 + ["West"] * 4) * 2})
    post = pl.DataFrame({"league": ["wnba"] * 8, "season": [2010] * 4 + [2011] * 4, "teamId": [1, 2, 5, 6] * 2})
    g = lib.race_groups(st, post)
    dates = r.select("league", "season", "gameDate").unique().sort("gameDate")
    a = lib.race_vars(r, dates, g)
    assert a.equals(lib.race_vars(r, dates.reverse(), g))
    assert a.equals(lib.race_vars(r, dates.sample(fraction=1, shuffle=True, seed=3), g))
    assert a["inRace"].sum() > 0


def test_race_vars_by_hand(lib):
    r = race_records()
    dates = r.select("league", "season", "gameDate").unique()
    v = lib.race_vars(r, dates, groups(lib)).join(r.select("gameId", "teamId", "gameDate"), on=["gameId", "teamId"])
    day2 = {t: x for t, x in v.filter(pl.col("gameDate") == date(2010, 6, 2)).select("teamId", "gamesFromLine").iter_rows()}
    assert day2 == {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
    day4 = {t: x for t, x in v.filter(pl.col("gameDate") == date(2010, 6, 4)).select("teamId", "gamesFromLine").iter_rows()}
    assert day4 == {1: 2.0, 2: 1.0, 3: 1.0, 4: 2.0}
    assert v.filter(pl.col("gameDate") == date(2010, 6, 4))["inRace"].to_list() == [1, 1, 1, 1]
    assert v.filter(pl.col("gameDate") < date(2010, 6, 4))["inRace"].sum() == 0   # before 75% of the season


def test_race_tie_at_the_line(lib):
    # Before day 3 of a two-team group with k = 1 after one split: both at 0.
    rows = [("a", 1, 1, 1), ("a", 2, 1, 0), ("b", 1, 2, 0), ("b", 2, 2, 1), ("c", 1, 3, 1), ("c", 2, 3, 0)]
    r = pl.DataFrame(rows, schema=["gameId", "teamId", "day", "win"], orient="row").with_columns(
        pl.lit("nba").alias("league"), pl.lit(2000).alias("season"), pl.date(2000, 11, pl.col("day")).alias("gameDate"),
        pl.lit(3).alias("seasonGames")).sort("teamId", "day").with_columns(
        (pl.col("win").cum_count().over("teamId") - 1).cast(pl.Int64).alias("priorGames")).drop("day")
    st = pl.DataFrame({"league": ["nba", "nba"], "season": [2000, 2000], "teamId": [1, 2], "conference": ["West"] * 2})
    g = lib.race_groups(st, pl.DataFrame({"league": ["nba"], "season": [2000], "teamId": [1]}))
    v = lib.race_vars(r, r.select("league", "season", "gameDate").unique(), g)
    c = v.filter(pl.col("gameId") == "c")
    assert c["gamesFromLine"].to_list() == [0.0, 0.0]
    assert c["inRace"].to_list() == [0, 0]   # 2 of 3 games played is under RACE_LATE


def test_new_arenas_rule(lib):
    o = pl.DataFrame({
        "league": ["nba", "nba", "wnba", "wnba", "nba"],
        "teamId": [10, 20, 30, 40, 50],
        "opened": ["1999-12-31", "1966-11-09", "1999-10-17", "1962-04-21", "2001-07-17"],
        "reopened": [None, None, None, "2021-10-19", None],
        "firstSeason": [1999, 1997, 2001, 2022, 2001],
    })
    assert lib.new_arenas(o).rows() == [("nba", 10, 1999), ("wnba", 40, 2022), ("nba", 50, 2001)]


def test_arena_vars(lib):
    a = pl.DataFrame({"league": ["nba", "nba"], "teamId": [7, 7], "firstSeason": [1995, 2004]})
    f = pl.DataFrame({"league": ["nba"] * 6, "season": [1995, 1996, 1997, 1998, 2004, 2006], "homeTeamId": [7] * 6})
    out = lib.arena_vars(f, a).sort("season")
    assert out["newArena1"].to_list() == [1, 0, 0, 0, 1, 0]
    assert out["newArena23"].to_list() == [0, 1, 1, 0, 0, 1]


def test_team_seasons_expansion_relocation(lib):
    p = pl.DataFrame({
        "league": ["nba"] * 7,
        "teamId": [1610612766, 1610612766, 1610612740, 1610612740, 1610612760, 1610612760, 1610612760],
        "season": [2001, 2004, 2002, 2003, 2007, 2008, 2009],
        "teamCity": ["Charlotte", "Charlotte", "New Orleans", "New Orleans", "Seattle", "Oklahoma City", None],
    })
    t = {(r[1], r[2]): (r[3], r[4]) for r in lib.team_seasons(p).iter_rows()}
    assert t[(1610612766, 2004)] == (1, 0)    # return after a gap: expansion
    assert t[(1610612740, 2002)] == (0, 1)    # a named move, not an expansion
    assert t[(1610612760, 2008)] == (0, 1)    # a new city
    assert t[(1610612760, 2009)] == (0, 0)    # an unknown city is no move
    assert t[(1610612740, 2003)] == (0, 0)


def test_team_seasons_return_and_alias(lib):
    p = pl.DataFrame({
        "league": ["nba"] * 6,
        "teamId": [1610612740] * 4 + [1610612746] * 2,
        "season": [2004, 2005, 2006, 2007, 2014, 2015],
        "teamCity": ["New Orleans", "New Orleans/Oklahoma City", "New Orleans/Oklahoma City", "New Orleans",
                     "Los Angeles", "LA"],
    })
    t = {(r[1], r[2]): r[4] for r in lib.team_seasons(p).iter_rows()}
    assert t[(1610612740, 2005)] == 1    # a city the team never had
    assert t[(1610612740, 2007)] == 0    # a return to an earlier city
    assert t[(1610612746, 2015)] == 0    # "LA" is Los Angeles
