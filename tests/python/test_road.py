"""The road draw functions in lib.py (part 2, decision 16) against hand
fixtures. tests/R/test_road.R asserts the same results for R/functions.R.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[2]

X1 = np.arange(10.0)
Y_CENS = np.array([0.40, 0.55, 0.62, 0.70, 1.00, 0.85, 1.00, 0.93, 1.00, 1.00])
CL = list("aabbccddee")
BOUND = 0.2442616991887917   # tests/R/test_road.R pins the same value


@pytest.fixture(scope="module")
def lib():
    spec = importlib.util.spec_from_file_location("att_lib_road", REPO / "python" / "lib.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["att_lib_road"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_centered_by_hand(lib):
    # Levels 0 (base), 1, 2: mean 1, so -1, 0, 1. With cov I, the rows of
    # A are (-1/3, -1/3), (2/3, -1/3), (-1/3, 2/3): variances 2/9, 5/9, 5/9.
    est, se = lib.centered(np.array([1.0, 2.0]), np.eye(2))
    assert est == pytest.approx([-1.0, 0.0, 1.0])
    assert se == pytest.approx(np.sqrt([2 / 9, 5 / 9, 5 / 9]))
    assert est.sum() == pytest.approx(0.0, abs=1e-15)


def test_tobit_per_row_censoring_point_equals_scalar(lib):
    X, cens = np.column_stack([np.ones(10), X1]), Y_CENS >= 1
    a, b = lib.tobit_fit(Y_CENS, cens, X, CL), lib.tobit_fit(Y_CENS, cens, X, CL, c=np.ones(10))
    assert np.array_equal(a["b"], b["b"]) and a["ll"] == b["ll"]


def profile_fixture():
    X = np.column_stack([np.ones(10), X1])
    Xa = np.vstack([X, np.column_stack([np.ones(4), [2.0, 4, 6, 8]])])
    ya = np.append(Y_CENS, [1.0] * 4)
    dk = np.append(np.zeros(10), np.ones(4))
    return X, Xa, ya, ya >= 1, dk, CL + list("abcd")


def test_profile_lower_bound(lib):
    X, Xa, ya, ca, dk, cla = profile_fixture()
    sup = lib.tobit_fit(Y_CENS, Y_CENS >= 1, X, CL)["ll"]
    d, fit = lib.profile_lower(ya, ca, Xa, cla, dk, sup)
    assert d == pytest.approx(BOUND, abs=1e-9)
    assert 2 * (sup - fit["ll"]) == pytest.approx(lib.PROFILE_CRIT, abs=1e-8)
    # The supremum: at a large offset the four censored rows add nothing.
    assert lib.tobit_ll_offset(ya, ca, Xa, cla, 5 * dk)["ll"] == pytest.approx(sup, abs=1e-9)
    # The deficit falls as d rises, so the bound is the crossing point.
    lo = lib.tobit_ll_offset(ya, ca, Xa, cla, (d - 0.01) * dk)["ll"]
    hi = lib.tobit_ll_offset(ya, ca, Xa, cla, (d + 0.01) * dk)["ll"]
    assert 2 * (sup - lo) > lib.PROFILE_CRIT > 2 * (sup - hi)


def road_fixture():
    games = pl.DataFrame({
        "gameId": ["0022400100", "0022400101", "0022400102"], "league": ["nba"] * 3, "season": [2024] * 3,
        "gameDate": ["2024-11-01", "2024-11-02", "2024-11-03"], "homeTeamId": [1, 1, 1],
        "roadTeamId": [2, 2, 3], "neutral": [False] * 3, "attendance": [18000, 30000, 17000],
        "sellout": [0, 0, 0], "arenaId": [10, 20, 10], "arenaName": ["A", "Dome", "A"], "status": ["ok"] * 3})
    cap = pl.DataFrame({"league": ["nba", "nba"], "season": [2024, 2024], "homeTeamId": [1, 1],
                        "arenaId": [10, 20], "tier": ["repeat", "secondary"], "capacity": [19000.0, None]})
    rec = pl.DataFrame({
        "gameId": ["0022400100", "0022400100", "0022400101", "0022400101", "0022400102", "0022400102", "x"],
        "teamId": [1, 2, 1, 2, 1, 3, 2], "league": ["nba"] * 7, "season": [2024] * 6 + [2023],
        "priorGames": [5, 3, 6, 4, 4, 0, 0], "priorWins": [2, 2, 3, 2, 2, 0, 0],
        "seasonGames": [82] * 6 + [82], "seasonWins": [40] * 6 + [41]})
    return games, cap, rec


def test_road_frame(lib):
    games, cap, rec = road_fixture()
    r = lib.road_frame(games, cap, rec)
    # Game 102 leaves: the home team has 4 prior games (under PRIOR_MIN).
    assert r["gameId"].to_list() == ["0022400100", "0022400101"]
    assert r["secondArena"].to_list() == [0, 1]
    assert r["share"][0] == pytest.approx(18000 / 19000) and r["share"][1] is None
    assert r["roadWinPctToDate"].to_list() == pytest.approx([2 / 3, 0.5])
    assert r["roadLastWinPct"].to_list() == pytest.approx([41 / 82, 41 / 82])
    assert r["winPctToDate"].to_list() == pytest.approx([0.4, 0.5])
    assert r.columns == lib.ROAD_COLS


def test_dummy_design_base_is_smallest(lib):
    f = pl.DataFrame({"x": [0.5, 1.5, 2.5], "g": [30, 10, 20]})
    X, names = lib.dummy_design(f, ["x"], ["g"])
    assert names == ["intercept", "x", "g_20", "g_30"]
    assert X[:, 2].tolist() == [0, 0, 1] and X[:, 3].tolist() == [1, 0, 0]


def test_venue_moves_rule(lib):
    cap = pl.DataFrame({
        "league": ["wnba", "wnba", "wnba", "wnba", "nba"], "season": [2024] * 5,
        "homeTeamId": [1, 1, 1, 2, 9], "arenaId": [10, 20, 30, 40, 20], "games": [18, 1, 1, 18, 41],
        "tier": ["repeat", "secondary", "secondary", "bound", "repeat"],
        "capacity": [10000.0, None, None, 5000.0, 18000.0]})
    venues = pl.DataFrame({"arenaId": [20, 30], "capacity": [5000, 8000]})
    frame = pl.DataFrame({"league": ["wnba"] * 5, "season": [2024] * 5, "homeTeamId": [1, 1, 1, 2, 1],
                          "arenaId": [10, 20, 30, 20, 50], "secondArena": [0, 1, 1, 1, 1]})
    r = lib.venue_moves(frame, cap, venues)
    # 20: the NBA estimate (18,000) wins over the table (5,000), above the
    # sellout home team's 10,000; 30: smaller; 20 for team 2: its main
    # block is a bound; 50: no capacity anywhere.
    assert r["demandMove"].to_list() == [0, 1, 0, 0, 0]
    assert r["otherVenue"].to_list() == [0, 0, 1, 1, 1]
    assert r.columns == frame.columns + ["demandMove", "otherVenue"]
