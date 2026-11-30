"""Python against R, every table, cell by cell (the fouls-study rule).

Each pair must have the same rows (after sorting on its key) and agree
within 1e-9 on every numeric cell and exactly on every text, integer, and
logical cell; a missing value must be missing in both (an empty text cell
counts as missing). Exit status 1 on any difference.
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-9   # the model tables too: Newton steps in both languages agree to about 5e-12

# (Python file, R file, key columns)
PAIRS = [
    (ROOT / "output" / "win_model.csv", ROOT / "data" / "win_model_r.csv", ["league", "model", "term"]),
    (ROOT / "output" / "win_curve.csv", ROOT / "data" / "win_curve_r.csv", ["league", "winPct"]),
    (ROOT / "output" / "win_model_era.csv", ROOT / "data" / "win_model_era_r.csv", ["league", "era", "term"]),
    (ROOT / "output" / "win_model_kept.csv", ROOT / "data" / "win_model_kept_r.csv",
     ["league", "model", "era", "term"]),
    (ROOT / "output" / "win_model_phase.csv", ROOT / "data" / "win_model_phase_r.csv",
     ["league", "model", "phase", "term"]),
    (ROOT / "output" / "road_draw.csv", ROOT / "data" / "road_draw_r.csv", ["league", "season", "roadTeamId"]),
    (ROOT / "output" / "road_record.csv", ROOT / "data" / "road_record_r.csv", ["league", "model", "term"]),
    (ROOT / "output" / "sellout_by_win.csv", ROOT / "data" / "sellout_by_win_r.csv", ["league", "bin"]),
    (ROOT / "output" / "star_absence.csv", ROOT / "data" / "star_absence_r.csv", ["league", "model", "term"]),
    (ROOT / "output" / "star_sellout.csv", ROOT / "data" / "star_sellout_r.csv", ["side", "group"]),
    (ROOT / "output" / "star_counts.csv", ROOT / "data" / "star_counts_r.csv", ["league", "season"]),
    (ROOT / "output" / "drivers.csv", ROOT / "data" / "drivers_r.csv", ["league", "model", "term"]),
    (ROOT / "output" / "race_counts.csv", ROOT / "data" / "race_counts_r.csv", ["league", "season"]),
    (ROOT / "output" / "sigma_arena.csv", ROOT / "data" / "sigma_arena_r.csv", ["model", "scale", "term"]),
    (ROOT / "output" / "sigma_arena_teams.csv", ROOT / "data" / "sigma_arena_teams_r.csv", ["homeTeamId"]),
    (ROOT / "data" / "star_games.csv", ROOT / "data" / "star_games_r.csv", ["gameId"]),
    (ROOT / "data" / "player_games.csv", ROOT / "data" / "player_games_r.csv", ["gameId", "teamId", "personId"]),
    (ROOT / "data" / "games.csv", ROOT / "data" / "games_r.csv", ["gameId"]),
    (ROOT / "output" / "coverage.csv", ROOT / "data" / "coverage_r.csv", ["league", "season"]),
    (ROOT / "output" / "sellout_agreement.csv", ROOT / "data" / "sellout_agreement_r.csv", ["league", "season"]),
    (ROOT / "output" / "capacity.csv", ROOT / "data" / "capacity_r.csv",
     ["league", "season", "homeTeamId", "arenaId"]),
    (ROOT / "output" / "capacity_wikipedia.csv", ROOT / "data" / "capacity_wikipedia_r.csv",
     ["league", "season", "homeTeamId", "arenaName"]),
]


def compare(py: pl.DataFrame, r: pl.DataFrame, key: list[str]) -> list[str]:
    bad: list[str] = []
    if py.columns != r.columns:
        return [f"columns differ: {py.columns} vs {r.columns}"]
    if py.height != r.height:
        return [f"rows differ: {py.height} vs {r.height}"]
    py, r = py.sort(key), r.sort(key)
    for c in py.columns:
        a, b = py[c], r[c]
        if a.dtype.is_numeric() and b.dtype.is_numeric():
            a, b = a.cast(pl.Float64), b.cast(pl.Float64)
            miss = a.is_null() != b.is_null()
            diff = ((a - b).abs() > TOL).fill_null(False)
            n = int((miss | diff).sum())
        else:
            a = a.cast(pl.Utf8).replace("", None).str.to_lowercase()
            b = b.cast(pl.Utf8).replace("", None).str.to_lowercase()
            n = int((a.ne_missing(b)).sum())
        if n:
            bad.append(f"{c}: {n} cells differ")
    return bad


def main() -> int:
    failures = 0
    for pyf, rf, key in PAIRS:
        py = pl.read_csv(pyf, infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
        r = pl.read_csv(rf, infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
        bad = compare(py, r, key)
        failures += bool(bad)
        print(f"{pyf.name}: {'agrees' if not bad else '; '.join(bad)}")
    print("reconcile: ok" if not failures else f"reconcile: {failures} tables differ")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
