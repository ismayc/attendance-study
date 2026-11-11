"""python/lib.py against hand-built fixtures. tests/R/test_functions.R
asserts the same results for R/functions.R."""
from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[2]
BOS, NYK, ORL, MEM = 1610612738, 1610612752, 1610612753, 1610612763


@pytest.fixture(scope="module")
def lib():
    spec = importlib.util.spec_from_file_location("att_lib", REPO / "python" / "lib.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["att_lib"] = mod
    spec.loader.exec_module(mod)
    return mod


def logs() -> pl.DataFrame:
    # A home game (Knicks at Celtics) and a neutral-site game (two "@" rows).
    rows = [
        ("22024", str(BOS), "BOS", "0022400001", "2024-10-22", "BOS vs. NYK", "W"),
        ("22024", str(NYK), "NYK", "0022400001", "2024-10-22", "NYK @ BOS", "L"),
        ("22025", str(ORL), "ORL", "0022500578", "2026-01-15", "ORL @ MEM", "W"),
        ("22025", str(MEM), "MEM", "0022500578", "2026-01-15", "MEM @ ORL", "L"),
    ]
    cols = ["SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL"]
    return pl.DataFrame(rows, schema=cols, orient="row")


def v3(**fields) -> dict:
    base = {"gameId": "0022400001", "homeTeamId": BOS, "awayTeamId": NYK, "isNeutral": False,
            "attendance": 19156, "sellout": 1, "gameTimeUTC": "2024-10-22T23:30:00Z",
            "arena": {"arenaId": 17, "arenaName": "TD Garden"}}
    base.update(fields)
    return {"meta": {"version": 1}, "boxScoreSummary": base}


def test_league_and_season(lib):
    assert lib.league_from_game_id("0022400001") == "nba"
    assert lib.league_from_game_id("1022400001") == "wnba"
    assert lib.season_from_game_id("0022500147") == 2025
    assert lib.season_from_game_id("1029700001") == 1997
    assert lib.season_from_game_id("1029900001") == 1999
    assert lib.season_from_game_id("0028300001") == 1983
    assert lib.season_from_game_id("0020500001") == 2005
    assert lib.season_from_game_id("0024600001") == 1946
    with pytest.raises(KeyError):
        lib.league_from_game_id("2022400001")


def test_log_path(lib):
    assert lib.log_path("nba", 2025).name == "nba_2026_rs.csv"
    assert lib.log_path("wnba", 2024).name == "wnba_2024_rs.csv"


def test_games_from_logs(lib):
    g = lib.games_from_logs(logs())
    assert g["gameId"].to_list() == ["0022400001", "0022500578"]
    assert g["season"].to_list() == [2024, 2025]
    assert g["homeTeamId"].to_list() == [BOS, None]
    assert g["roadTeamId"].to_list() == [NYK, None]
    assert g["logNeutral"].to_list() == [False, True]
    assert g["gameDate"].to_list() == ["2024-10-22", "2026-01-15"]


def test_log_problems(lib):
    assert lib.log_problems(logs()) == []
    one_row = logs().head(3)
    assert lib.log_problems(one_row) == ["0022500578: 1 log rows"]
    wrong_season = logs().with_columns(pl.lit("22023").alias("SEASON_ID"))
    assert len(lib.log_problems(wrong_season)) == 2


def test_parse_summary(lib):
    p = lib.parse_summary(v3())
    assert p == {"status": "ok", "v3HomeTeamId": BOS, "v3RoadTeamId": NYK, "isNeutral": False,
                 "attendance": 19156, "sellout": 1, "arenaId": 17, "arenaName": "TD Garden",
                 "gameTimeUTC": "2024-10-22T23:30:00Z"}
    zero = lib.parse_summary(v3(attendance=0, sellout=0))
    assert zero["attendance"] is None and zero["sellout"] == 0
    no_arena = lib.parse_summary(v3(arena=None, isNeutral=True))
    assert no_arena["arenaId"] is None and no_arena["arenaName"] is None and no_arena["isNeutral"] is True
    none = lib.parse_summary(v3(gameId=None, homeTeamId=0, awayTeamId=0, attendance=0))
    assert none["status"] == "no_record" and none["attendance"] is None and none["v3HomeTeamId"] is None


def games_fixture() -> pl.DataFrame:
    # Team 1: 100 three times, 90 three times (tie -> 100), one 80, one missing.
    # Team 2: no value three times. One neutral game. One no_record game.
    rows = [
        ("nba", 2024, 1, False, 100, 1, "ok"), ("nba", 2024, 1, False, 100, 1, "ok"),
        ("nba", 2024, 1, False, 100, 0, "ok"), ("nba", 2024, 1, False, 90, 0, "ok"),
        ("nba", 2024, 1, False, 90, 0, "ok"), ("nba", 2024, 1, False, 90, 1, "ok"),
        ("nba", 2024, 1, False, 80, 0, "ok"), ("nba", 2024, 1, False, None, 0, "ok"),
        ("nba", 2024, 2, False, 50, 1, "ok"), ("nba", 2024, 2, False, 60, 0, "ok"),
        ("nba", 2024, 2, True, 70, 1, "ok"),
        ("nba", 2024, 2, False, None, None, "no_record"),
        ("nba", 2024, 2, False, None, None, "missing"),
    ]
    return pl.DataFrame(rows, schema={"league": pl.Utf8, "season": pl.Int64, "homeTeamId": pl.Int64,
                                      "neutral": pl.Boolean, "attendance": pl.Int64, "sellout": pl.Int64,
                                      "status": pl.Utf8}, orient="row")


def test_repeat_value(lib):
    assert lib.repeat_value([100, 100, 100, 90, 90, 90, 80, None]) == 100
    assert lib.repeat_value([90, 90, 90, 90, 100, 100, 100]) == 90
    assert lib.repeat_value([50, 60, 60]) is None
    assert lib.repeat_value([]) is None


def test_coverage(lib):
    c = lib.coverage(games_fixture()).row(0, named=True)
    assert c == {"league": "nba", "season": 2024, "games": 12, "harvested": 11, "no_record": 1,
                 "filled": 9, "sellout_flags": 4, "filled_share": 0.75}


def test_sellout_agreement(lib):
    a = lib.sellout_agreement(games_fixture()).row(0, named=True)
    # Team 1 only (team 2 has no repeat value): 7 games with attendance.
    assert a == {"league": "nba", "season": 2024, "games": 7, "both": 2, "flag_only": 1,
                 "repeat_only": 1, "neither": 3, "agreement": 5 / 7}


def test_read_summary_roundtrip(lib, tmp_path):
    p = tmp_path / "g.json.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write(json.dumps(v3()))
    assert lib.parse_summary(lib.read_summary(p))["attendance"] == 19156
