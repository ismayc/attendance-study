"""The win-attendance model functions in lib.py against hand-built
fixtures and independent fitters. tests/R/test_model.R asserts the same
results for R/functions.R (and checks tobit_fit against survival::survreg).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import optimize, special

REPO = Path(__file__).resolve().parents[2]

X1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
Y_OPEN = np.array([0.10, 0.35, 0.42, 0.68, 0.71, 0.95, 0.80, 0.97, 0.90, 0.99])
Y_CENS = np.array([0.40, 0.55, 0.62, 0.70, 1.00, 0.85, 1.00, 0.93, 1.00, 1.00])
CL = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"]


@pytest.fixture(scope="module")
def lib():
    spec = importlib.util.spec_from_file_location("att_lib_model", REPO / "python" / "lib.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["att_lib_model"] = mod
    spec.loader.exec_module(mod)
    return mod


def design():
    return np.column_stack([np.ones(10), X1])


def test_tobit_without_censoring_is_ols(lib):
    X = design()
    fit = lib.tobit_fit(Y_OPEN, np.zeros(10, dtype=bool), X, CL)
    b = np.linalg.lstsq(X, Y_OPEN, rcond=None)[0]
    assert fit["b"] == pytest.approx(b, abs=1e-10)
    assert fit["s"] == pytest.approx(np.sqrt(np.mean((Y_OPEN - X @ b) ** 2)), abs=1e-10)
    assert fit["censored"] == 0


def test_tobit_gradient_and_hessian_match_finite_differences(lib):
    X, cens = design(), Y_CENS >= 1
    theta = np.array([2.0, 0.6, 4.0])
    ll, scores, hess = lib._tobit_parts(theta, Y_CENS, cens, X, 1.0)
    h = 1e-6
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        up, dn = lib._tobit_parts(theta + e, Y_CENS, cens, X, 1.0), lib._tobit_parts(theta - e, Y_CENS, cens, X, 1.0)
        assert scores.sum(axis=0)[j] == pytest.approx((up[0] - dn[0]) / (2 * h), abs=1e-6)
        assert hess[:, j] == pytest.approx((up[1].sum(axis=0) - dn[1].sum(axis=0)) / (2 * h), abs=1e-5)


def test_tobit_matches_a_general_optimizer(lib):
    X, cens = design(), Y_CENS >= 1

    def nll(p):
        b, s = p[:2], np.exp(p[2])
        mu = X @ b
        return -(np.sum(-np.log(s) - 0.5 * np.log(2 * np.pi) - 0.5 * ((Y_CENS[~cens] - mu[~cens]) / s) ** 2)
                 + np.sum(special.log_ndtr((mu[cens] - 1) / s)))

    opt = optimize.minimize(nll, np.array([0.5, 0.05, np.log(0.1)]), method="BFGS", options={"gtol": 1e-10})
    fit = lib.tobit_fit(Y_CENS, cens, X, CL)
    assert fit["b"] == pytest.approx(opt.x[:2], abs=1e-5)
    assert fit["s"] == pytest.approx(np.exp(opt.x[2]), abs=1e-5)
    assert fit["censored"] == 4


def test_cluster_cov_by_hand(lib):
    # Intercept-only OLS on 1, 2, 3, 4: b = 2.5, residuals -1.5, -0.5, 0.5,
    # 1.5; cluster sums -2 and 2; meat 8; bread 1/4; G/(G-1) = 2.
    fit = lib.ols_fit(np.array([1.0, 2, 3, 4]), np.ones((4, 1)), ["a", "a", "b", "b"])
    assert fit["b"][0] == pytest.approx(2.5)
    assert fit["cov"][0, 0] == pytest.approx(1.0)


def test_fit_refuses_missing_values(lib):
    with pytest.raises(ValueError):
        lib.ols_fit(np.array([1.0, np.nan]), np.ones((2, 1)), ["a", "b"])


def test_wilson_known_values(lib):
    assert lib.wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert lib.wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)


def test_win_records(lib):
    # Team 1: three games, two on one date (game ID breaks the tie); a game
    # with no result leaves. Team 2 plays the first game only.
    logs = pl.DataFrame({
        "SEASON_ID": ["22024"] * 5,
        "TEAM_ID": ["1", "2", "1", "1", "1"],
        "GAME_ID": ["0022400003", "0022400003", "0022400001", "0022400002", "0022400009"],
        "GAME_DATE": ["2024-11-02", "2024-11-02", "2024-11-01", "2024-11-01", "2024-11-03"],
        "WL": ["W", "L", "L", "W", None],
    })
    r = lib.win_records(logs).sort("teamId", "gameId")
    assert r.select("gameId", "teamId", "priorGames", "priorWins", "seasonGames", "seasonWins").rows() == [
        ("0022400001", 1, 0, 0, 3, 2),
        ("0022400002", 1, 1, 0, 3, 2),
        ("0022400003", 1, 2, 1, 3, 2),
        ("0022400003", 2, 0, 0, 1, 0),
    ]
    assert set(r["season"].to_list()) == {2024}


def test_era_of_boundaries(lib):
    assert [lib.era_of(s) for s in (1983, 1994, 1995, 2008, 2009, 2025)] == [
        "1983-1994", "1983-1994", "1995-2008", "1995-2008", "2009-2025", "2009-2025"]
    with pytest.raises(ValueError):
        lib.era_of(1982)
    with pytest.raises(ValueError):
        lib.era_of(2026)


def test_diff_interval(lib):
    d, se, lo, hi = lib.diff_interval(0.02, 0.003, 0.05, 0.004)
    assert d == pytest.approx(0.03)
    assert se == pytest.approx(0.005)
    assert (lo, hi) == pytest.approx((0.03 - lib.Z95 * 0.005, 0.03 + lib.Z95 * 0.005))


# Decision 20: per-row censoring points (rows 3, 5, 7, and 8 censored).
C_ROW = np.array([1, 1, 1, 0.6, 1, 0.9, 1, 0.9, 0.85, 1])


def test_tobit_with_a_censoring_point_per_row_matches_a_general_optimizer(lib):
    X = design()
    cens = Y_OPEN >= C_ROW
    y = np.minimum(Y_OPEN, C_ROW)

    def nll(p):
        b, s = p[:2], np.exp(p[2])
        mu = X @ b
        return -(np.sum(-np.log(s) - 0.5 * np.log(2 * np.pi) - 0.5 * ((y[~cens] - mu[~cens]) / s) ** 2)
                 + np.sum(special.log_ndtr((mu[cens] - C_ROW[cens]) / s)))

    opt = optimize.minimize(nll, np.array([0.3, 0.08, np.log(0.1)]), method="BFGS", options={"gtol": 1e-10})
    fit = lib.tobit_fit(y, cens, X, CL, c=C_ROW)
    assert fit["censored"] == 4
    assert fit["b"] == pytest.approx(opt.x[:2], abs=1e-5)
    assert fit["s"] == pytest.approx(np.exp(opt.x[2]), abs=1e-5)


def outcome_frame():
    return pl.DataFrame({
        "tier": ["repeat", "repeat", "flag", "bound", "bound"],
        "attendance": [100, 90, 105, 80, 70],
        "capacity": [100.0, 100.0, 100.0, 80.0, 80.0],
    })


def test_log_outcome_censors_estimated_blocks_only(lib):
    y, cens, c = lib.log_outcome(outcome_frame())
    assert cens.tolist() == [True, False, True, False, False]
    assert y == pytest.approx(np.log([100, 90, 100, 80, 70]))
    assert c == pytest.approx(np.log([100, 100, 100, 80, 80]))


def test_log_outcome_max_censored_censors_a_bound_game_at_its_block_maximum(lib):
    y, cens, _ = lib.log_outcome(outcome_frame(), max_censored=True)
    assert cens.tolist() == [True, False, True, True, False]
    assert y == pytest.approx(np.log([100, 90, 100, 80, 70]))


def test_flag_outcome_censors_a_flagged_game_at_its_own_share(lib):
    f = pl.DataFrame({"share": [1.0, 0.97, 0.90, 1.04], "sellout": [0, 1, 0, None]})
    y, cens, c = lib.flag_outcome(f)
    assert cens.tolist() == [True, True, False, True]
    assert c == pytest.approx([1.0, 0.97, 0.90, 1.0])
    assert y == pytest.approx([1.0, 0.97, 0.90, 1.0])
