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


def test_read_summary_roundtrip(lib, tmp_path):
    p = tmp_path / "g.json.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write(json.dumps(v3()))
    assert lib.parse_summary(lib.read_summary(p))["attendance"] == 19156
