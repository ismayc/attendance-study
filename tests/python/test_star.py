"""The star absence functions in lib.py (part 3, decision 17) against hand
fixtures. tests/R/test_star.R asserts the same results for R/functions.R.

The season fixture: WNBA 2024, teams 1 (A) and 2 (B) meet on days 1 to 9,
A at home on odd days. Players:
  10  A, 20 points a game on days 1 to 5 and 8; on day 9 only a technical
      foul (not an appearance); out on days 6 and 7.
  30  A on days 1 to 5, out on day 6, then B on days 7 to 9 (a trade).
  40  B on days 1 to 4 only (never 5 games: never a star).
  50  B every day.
  60  A on days 1 to 6, 8, and 9: on day 7, A has one known absence (10)
      and one surprise absence (60) on the same side.
  287 a row with team 0 (staff): never a player.
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[2]
DAYS = range(1, 10)


@pytest.fixture(scope="module")
def lib():
    spec = importlib.util.spec_from_file_location("att_lib_star", REPO / "python" / "lib.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["att_lib_star"] = mod
    spec.loader.exec_module(mod)
    return mod


def gid(d: int) -> str:
    return f"10224000{d:02d}"


def season_games() -> pl.DataFrame:
    return pl.DataFrame({
        "gameId": [gid(d) for d in DAYS], "league": ["wnba"] * 9, "season": [2024] * 9,
        "gameDate": [f"2024-06-{d:02d}" for d in DAYS],
        "homeTeamId": [1 if d % 2 else 2 for d in DAYS], "roadTeamId": [2 if d % 2 else 1 for d in DAYS],
    })


def season_events() -> pl.DataFrame:
    rows = []
    def ev(d, team, person, action, desc):  # noqa: E306
        home, away = (1, 2) if d % 2 else (2, 1)
        rows.append((gid(d), action, person, team, desc, home, away))
    for d in DAYS:
        if d in (1, 2, 3, 4, 5, 8):
            ev(d, 1, 10, "Made Shot", "Ten Jump Shot (18 PTS)")
            ev(d, 1, 10, "Free Throw", "Ten Free Throw 1 of 2 (20 PTS)")
            ev(d, 1, 10, "Free Throw", "MISS Ten Free Throw 2 of 2")
        if d == 9:
            ev(d, 1, 10, "Foul", "Ten T.FOUL (P0.T1)")
        if d <= 5:
            ev(d, 1, 30, "Made Shot", "Thirty Layup (12 PTS)")
        if d >= 7:
            ev(d, 2, 30, "Made Shot", "Thirty Layup (12 PTS)")
        if d <= 4:
            ev(d, 2, 40, "Made Shot", "Forty Dunk (30 PTS)")
        ev(d, 2, 50, "Rebound", "Fifty REBOUND (Off:0 Def:1)")
        if d != 7:
            ev(d, 1, 60, "Made Shot", "Sixty Layup (2 PTS)")
        ev(d, 0, 287, "Foul", "Staff foul")
    return pl.DataFrame(rows, schema=["gameId", "actionType", "personId", "teamId", "description", "home_id",
                                      "away_id"], orient="row")


def test_player_games_points_and_filters(lib):
    pg = lib.player_games(season_events())
    assert 287 not in pg["personId"].to_list()
    ten = pg.filter(pl.col("personId") == 10)
    assert ten["gameId"].to_list() == [gid(d) for d in (1, 2, 3, 4, 5, 8)]   # day 9: technical only
    assert ten["pts"].to_list() == [20] * 6
    assert pg.filter(pl.col("personId") == 50)["pts"].to_list() == [0] * 9


def test_pts_takes_the_first_running_total(lib):
    e = pl.DataFrame({"gameId": ["g"], "actionType": ["Made Shot"], "personId": [7], "teamId": [1],
                      "description": ["Seven Dunk (4 PTS) (Other 9 PTS)"], "home_id": [1], "away_id": [2]})
    assert lib.player_games(e)["pts"].to_list() == [4]


def test_team_games_previous_date(lib):
    pg = lib.player_games(season_events())
    tg = lib.team_games(season_games(), set(pg["gameId"].to_list()))
    a = tg.filter(pl.col("teamId") == 1).sort("gameDate")
    assert a["prevDate"][0] is None
    assert a["prevDate"][6].day == 6 and a["gameDate"][6].day == 7


def test_star_game_vars_by_hand(lib):
    pg = lib.player_games(season_events())
    tg = lib.team_games(season_games(), set(pg["gameId"].to_list()))
    v = lib.star_game_vars(pg, tg)
    want = {  # homeStars, roadStars, homeOutKnown, homeOutSurprise, roadOutKnown, roadOutSurprise
        6: (1, 2, 0, 0, 0, 1),   # B home: 50; A road: 60, and 10 out, played day 5 (surprise); 30 in transit
        7: (2, 2, 1, 1, 0, 0),   # A home: 10 out again (known), 60 out (surprise); B road: 30 and 50
        8: (2, 2, 0, 0, 0, 0),   # B home: 30 and 50; A road: 10 and 60 back
        9: (2, 2, 0, 1, 0, 0),   # A home: 60, and 10 only a technical (surprise); B road: 30 and 50
    }
    for d in DAYS:
        row = v.filter(pl.col("gameId") == gid(d)).select(lib.STAR_VARS).row(0)
        assert row == want.get(d, (0, 0, 0, 0, 0, 0)), d


def test_stars_to_date_floor_ties_and_cutoff(lib, monkeypatch):
    rows = []
    for d in range(1, 7):
        rows += [("wnba", 2024, d, 5, 10), ("wnba", 2024, d, 7, 10)]          # 6 games, 10 ppg
        if d <= 5:
            rows.append(("wnba", 2024, d, 3, 10))                              # 5 games, 10 ppg
        if d <= 4:
            rows.append(("wnba", 2024, d, 1, 40))                              # 4 games: below the floor
    apps = pl.DataFrame(rows, schema=["league", "season", "day", "personId", "pts"], orient="row").with_columns(
        pl.date(2024, 6, pl.col("day")).alias("gameDate")).drop("day")
    dates = pl.DataFrame({"league": ["wnba"], "season": [2024], "gameDate": [date(2024, 6, 7)]})
    s = lib.stars_to_date(apps, dates)
    assert s["personId"].to_list() == [5, 7, 3]     # tie on ppg: more points, then the lower ID; 1 below the floor
    monkeypatch.setitem(lib.STAR_TOP, "wnba", 2)
    assert lib.stars_to_date(apps, dates)["personId"].to_list() == [5, 7]


def test_nested_dummies_drop_one_level_per_season(lib):
    f = pl.DataFrame({"season": [1, 1, 1, 2, 2], "r": [11, 12, 13, 21, 22]})
    X, names = lib.nested_dummies(f, "r", "season")
    assert names == ["r_12", "r_13", "r_22"]
    assert X.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]]
    assert np.linalg.matrix_rank(np.column_stack([np.ones(5), X])) == 4


def test_team_trend_one_slope_per_unit(lib):
    f = pl.DataFrame({"league": ["wnba"] * 4 + ["nba"], "season": [2024, 2024, 2024, 2025, 2024],
                      "gameDate": ["2024-05-15", "2024-06-14", "2024-07-14", "2025-05-20", "2024-10-22"],
                      "u": [1, 2, 1, 3, 4]})
    X, names = lib.team_trend(f, "u")
    assert names == ["trend_1", "trend_2", "trend_3", "trend_4"]
    # each league-season starts at 0; 30 days is 1; zero off the unit's rows
    assert X.tolist() == [[0, 0, 0, 0], [0, 1, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]


def resp(utc, zone, state=""):
    return {"boxScoreSummary": {"gameTimeUTC": utc, "arena": {"arenaTimezone": zone, "arenaState": state}}}


def test_local_hour_zones_and_daylight_saving(lib):
    assert lib.local_hour(resp("2024-07-10T02:00:00Z", "Mountain", "AZ")) == 19   # Phoenix keeps no DST
    assert lib.local_hour(resp("2024-07-10T02:00:00Z", "Mountain", "CO")) == 20
    assert lib.local_hour(resp("2024-01-10T00:30:00Z", "Eastern")) == 19
    assert lib.local_hour(resp("2024-07-14T19:00:00Z", "Pacific")) == 12
    assert lib.local_hour(resp("2024-01-11T20:00:00Z", "")) is None             # a game abroad
    assert lib.local_hour({"boxScoreSummary": None}) is None


def test_home_games_left(lib):
    g = pl.DataFrame({"gameId": ["a", "b", "c", "d", "e"], "league": ["wnba"] * 5, "season": [2024] * 5,
                      "gameDate": ["2024-06-01", "2024-06-03", "2024-06-02", "2024-06-04", "2024-06-05"],
                      "homeTeamId": [1, 1, 1, 2, 1], "neutral": [False, False, False, False, True]})
    left = dict(lib.home_games_left(g).iter_rows())
    assert left == {"a": 2, "c": 1, "b": 0, "d": 0}   # e is neutral
