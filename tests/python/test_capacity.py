"""The capacity rule (lib.block_capacity, lib.capacities,
lib.capacity_wikipedia) against hand-built fixtures.
tests/R/test_capacity.R asserts the same results for R/functions.R."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[2]
BOS = 1610612738


@pytest.fixture(scope="module")
def lib():
    spec = importlib.util.spec_from_file_location("att_lib_cap", REPO / "python" / "lib.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["att_lib_cap"] = mod
    spec.loader.exec_module(mod)
    return mod


REPEAT = [100] * 4 + [101, 102, 98, 97, 103, 99]
TARGET = [8821] * 3 + [12000, 13000, 14000, 15000, 16000, 16421, 11000, 10000]
TARGET_FLAGS5 = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]
TARGET_FLAGS4 = [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]


def test_p90_nearest_rank(lib):
    assert lib.p90([5]) == 5
    assert lib.p90([2, 1]) == 2
    assert lib.p90(list(range(1, 11))) == 9
    assert lib.p90(list(range(1, 42))) == 37


def test_repeat_values_order(lib):
    assert lib.repeat_values([100] * 3 + [200] * 3 + [190, 195]) == [(200, 3), (100, 3)]
    assert lib.repeat_values([1, 2, 2]) == []


def test_repeat_tier(lib):
    b = lib.block_capacity(REPEAT, [0] * 10)
    assert (b["tier"], b["capacity"], b["repeatCount"], b["p90"]) == ("repeat", 100.0, 4, 102)
    assert b["overGames"] == 0 and b["twoValues"] is False and b["flagMedian"] is None


def test_tie_goes_high_and_two_values_flag(lib):
    b = lib.block_capacity([100] * 3 + [200] * 3 + [190, 195], [0] * 8)
    assert (b["tier"], b["capacity"], b["secondRepeat"], b["twoValues"]) == ("repeat", 200.0, 100, True)


def test_two_values_within_two_percent(lib):
    b = lib.block_capacity([19600] * 4 + [19700] * 3 + [19650], [1] * 8)
    assert (b["capacity"], b["secondRepeat"], b["twoValues"]) == (19600.0, 19700, False)


def test_guard_rejects_low_repeat_then_flag_tier(lib):
    b = lib.block_capacity(TARGET, TARGET_FLAGS5)
    assert b["repeatValue"] == 8821 and b["p90"] == 16000
    assert (b["tier"], b["capacity"], b["flagGames"], b["overGames"]) == ("flag", 14000.0, 5, 3)


def test_bound_tier_with_four_flags(lib):
    b = lib.block_capacity(TARGET, TARGET_FLAGS4)
    assert (b["tier"], b["capacity"], b["flagMedian"], b["overGames"]) == ("bound", 16421.0, 13500.0, 0)


def test_secondary_block(lib):
    b = lib.block_capacity([100] * 7, [1] * 7)
    assert (b["tier"], b["capacity"], b["overGames"], b["games"]) == ("secondary", None, None, 7)


def games_fixture() -> pl.DataFrame:
    rows = []
    def add(league, season, arena, att, sell, neutral=False, status="ok"):
        for i, (a, s) in enumerate(zip(att, sell)):
            rows.append({"gameId": f"{league}{season}{arena}{i:03d}", "league": league, "season": season,
                         "homeTeamId": BOS, "neutral": neutral, "attendance": a, "sellout": s,
                         "arenaId": arena, "arenaName": f"Arena {arena}", "status": status})
    add("nba", 2023, 1, REPEAT, [0] * 10)
    add("nba", 2024, 1, [110] * 4 + [111, 112, 108, 107, 113, 109], [0] * 10)
    add("nba", 2024, 2, [500, 600], [0, 0])
    add("nba", 2024, 3, [900] * 3, [0] * 3, neutral=True)
    add("wnba", 2020, 1, REPEAT, [0] * 10)
    add("nba", 2025, 1, [None] * 3, [None] * 3, status="no_record")
    return pl.DataFrame(rows, schema={"gameId": pl.Utf8, "league": pl.Utf8, "season": pl.Int64,
                                      "homeTeamId": pl.Int64, "neutral": pl.Boolean, "attendance": pl.Int64,
                                      "sellout": pl.Int64, "arenaId": pl.Int64, "arenaName": pl.Utf8,
                                      "status": pl.Utf8})


def test_capacities(lib):
    c = lib.capacities(games_fixture())
    assert c.columns == lib.CAPACITY_COLS
    assert c.select("season", "arenaId", "tier").rows() == [(2023, 1, "repeat"), (2024, 1, "repeat"), (2024, 2, "secondary")]
    assert c["capacity"].to_list() == [100.0, 110.0, None]
    assert c["prevCapacity"].to_list() == [None, 100.0, None]
    assert c["review"].to_list() == ["", "capacity change", ""]


def test_capacity_wikipedia(lib):
    c = lib.capacities(games_fixture())
    wiki = pl.DataFrame({"league": ["nba", "nba"], "v3Arena": ["Arena 1", "Arena 2"], "wikiCapacity": [104, 500]})
    w = lib.capacity_wikipedia(c, wiki)
    assert w.select("season", "capacity", "wikiCapacity").rows() == [(2023, 100.0, 104), (2024, 110.0, 104)]
    assert w["diff"].to_list() == pytest.approx([-4 / 104, 6 / 104])
    assert w["fail"].to_list() == [False, True]


def test_missing_arena_is_its_own_secondary_block(lib):
    # V3 gives arena "tbd" and no arenaId for the Tokyo openers of 1992,
    # 1994, and 1996; the sort once failed on the missing value.
    g = games_fixture()
    tokyo = g.head(1).with_columns(gameId=pl.lit("nba2024x000"), season=pl.lit(2024, pl.Int64),
                                   arenaId=pl.lit(None, pl.Int64), arenaName=pl.lit("tbd"))
    c = lib.capacities(pl.concat([g, tokyo]))
    assert c.height == 4
    t = c.filter(pl.col("arenaId").is_null())
    assert t.select("season", "games", "tier").rows() == [(2024, 1, "secondary")]
    assert c.filter(pl.col("arenaId").is_not_null())["prevCapacity"].to_list() == [None, 100.0, None]
