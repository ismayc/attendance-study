"""The sigma-equation Tobit and the mover and stayer rule (decision 19)
against fixtures. tests/R/test_sigma.R asserts the same for R/functions.R.

Simulated data (the same in both languages, no random generator): row i
of 4000 has x = cos(1.3 i), group = i mod 2, post = floor(i / 2) mod 2,
and a standard normal draw from the quantile of the fractional part of
0.618... i. y* = 0.8 + 0.2 x + sigma e, log sigma = log 0.3 - 0.2 post +
0.1 group - 0.4 group x post, censored at 1.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import special

REPO = Path(__file__).resolve().parents[2]
G_TRUE = [math.log(0.3), -0.2, 0.1, -0.4]


@pytest.fixture(scope="module")
def lib():
    spec = importlib.util.spec_from_file_location("att_lib_sigma", REPO / "python" / "lib.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["att_lib_sigma"] = mod
    spec.loader.exec_module(mod)
    return mod


def sim():
    i = np.arange(1, 4001)
    x = np.cos(1.3 * i)
    grp, post = (i % 2).astype(float), ((i // 2) % 2).astype(float)
    e = special.ndtri((i * 0.6180339887498949) % 1)
    X = np.column_stack([np.ones(len(i)), x])
    Z = np.column_stack([np.ones(len(i)), post, grp, grp * post])
    ystar = 0.8 + 0.2 * x + np.exp(Z @ np.array(G_TRUE)) * e
    cens = ystar >= 1
    return np.minimum(ystar, 1.0), cens, X, Z, [str(k // 10) for k in range(len(i))]


def test_intercept_only_equals_tobit_fit(lib):
    y, cens, X, Z, cl = sim()
    a, b = lib.tobit_fit(y, cens, X, cl), lib.tobit_het_fit(y, cens, X, Z[:, :1], cl)
    assert np.allclose(a["b"], b["b"], atol=1e-9)
    assert abs(a["s"] - math.exp(b["g"][0])) < 1e-9


def test_recovers_sigma_equation(lib):
    y, cens, X, Z, cl = sim()
    f = lib.tobit_het_fit(y, cens, X, Z, cl)
    assert 0.2 < cens.mean() < 0.4
    assert np.allclose(f["g"], G_TRUE, atol=0.08)
    assert np.allclose(f["b"], [0.8, 0.2], atol=0.02)


def test_score_and_hessian_match_finite_differences(lib):
    y, cens, X, Z, _ = sim()
    c = np.where(np.arange(len(y)) % 3 == 0, 1.0, 1.1)    # a per-row censoring point
    b, g = np.array([0.75, 0.25]), np.array([-1.1, -0.1, 0.05, -0.3])
    _, sc, H = lib._tobit_het_parts(b, g, y, cens, c, X, Z)
    th = np.concatenate([b, g])
    for j in range(len(th)):
        e = np.zeros(len(th))
        e[j] = 1e-6
        lp, sp, _ = lib._tobit_het_parts((th + e)[:2], (th + e)[2:], y, cens, c, X, Z)
        lm, sm, _ = lib._tobit_het_parts((th - e)[:2], (th - e)[2:], y, cens, c, X, Z)
        assert abs((lp - lm) / 2e-6 - sc.sum(0)[j]) < 1e-5 * (1 + abs(sc.sum(0)[j]))
        assert np.allclose((sp.sum(0) - sm.sum(0)) / 2e-6, H[j], rtol=1e-5, atol=1e-4)


def test_arena_groups(lib):
    o = pl.DataFrame({
        "league": ["nba"] * 7 + ["wnba"],
        "teamId": [1, 2, 3, 4, 6, 6, 7, 8],
        "opened": ["1996-09-01", "1985-01-01", "2001-07-01", "1966-11-09", "1995-01-01", "1999-01-01",
                   "1996-09-01", "1996-09-01"],
        "reopened": [None] * 8,
        "firstSeason": [1996, 1985, 2001, 1997, 1995, 1999, 1996, 1996],
    })
    seasons = list(range(1989, 2005))
    pres = pl.DataFrame({"league": "nba", "season": seasons * 7 + seasons[1:],
                         "teamId": sum([[t] * 16 for t in (1, 2, 3, 4, 6, 9, 10)], []) + [7] * 15})
    g = lib.arena_groups(o, pres)
    # 1 a counted 1996 move; 2 a move before 1989; 3 out (2001); 4 out (an
    # uncounted rebuild); 6 out (two moves); 7 out (missing 1989); 9 and 10
    # no rows: stayers.
    assert g.sort("teamId").rows() == [(1, "mover"), (2, "stayer"), (9, "stayer"), (10, "stayer")]
