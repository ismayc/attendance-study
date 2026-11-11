"""The game table: one row per regular-season game in every league-season
that has a harvest folder, from the game logs and the cached V3 responses.
Writes data/games.csv (local only: game-level NBA.com data). R/attendance.R
builds the same table as data/games_r.csv for python/03_reconcile.py.

Columns: gameId, league, season, gameDate, homeTeamId, roadTeamId,
neutral, attendance, sellout, arenaId, arenaName, status.
  - status: ok, no_record (V3 null record), or missing (not harvested yet).
  - homeTeamId and roadTeamId come from the log; for a neutral game (no
    " vs. " row) they come from the V3 record.
  - neutral: the log has no home row, or V3 says isNeutral.

Gates (exit 1): the log gate (lib.log_problems); on every ok record that
is not neutral, the V3 home and road teams equal the log's; every game with
no home row in the log is isNeutral in V3.

    python -I python/02_games.py           # build
    python -I python/02_games.py --check   # rebuild in memory, compare to the file
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

DEST = lib.DATA / "games.csv"
COLS = ["gameId", "league", "season", "gameDate", "homeTeamId", "roadTeamId", "neutral",
        "attendance", "sellout", "arenaId", "arenaName", "status"]
V3_SCHEMA = {"gameId": pl.Utf8, "status": pl.Utf8, "v3HomeTeamId": pl.Int64, "v3RoadTeamId": pl.Int64,
             "isNeutral": pl.Boolean, "attendance": pl.Int64, "sellout": pl.Int64, "arenaId": pl.Int64,
             "arenaName": pl.Utf8, "gameTimeUTC": pl.Utf8}


def harvested_seasons() -> list[tuple[str, int]]:
    out = []
    for lg in lib.LEAGUES:
        d = lib.SUMMARY / lg
        if d.exists():
            out += [(lg, int(p.name)) for p in sorted(d.iterdir()) if p.is_dir() and p.name.isdigit()]
    return out


def build() -> tuple[pl.DataFrame, list[str]]:
    problems: list[str] = []
    frames = []
    for lg, s in harvested_seasons():
        logs = lib.read_log(lg, s)
        problems += [f"{lg} {s} log: {p}" for p in lib.log_problems(logs)]
        games = lib.games_from_logs(logs)
        recs = []
        for g in games["gameId"].to_list():
            p = lib.summary_path(g)
            if p.exists():
                recs.append({"gameId": g, **lib.parse_summary(lib.read_summary(p))})
            else:
                recs.append({"gameId": g, **{k: None for k in V3_SCHEMA if k != "gameId"}, "status": "missing"})
        frames.append(games.join(pl.DataFrame(recs, schema=V3_SCHEMA), on="gameId", how="left"))
    if not frames:
        return pl.DataFrame(schema={c: pl.Utf8 for c in COLS}), ["no harvested seasons"]
    g = pl.concat(frames)

    ok = g.filter(pl.col("status") == "ok")
    clash = ok.filter(~pl.col("logNeutral") & ~pl.col("isNeutral").fill_null(False)
                      & ((pl.col("homeTeamId") != pl.col("v3HomeTeamId"))
                         | (pl.col("roadTeamId") != pl.col("v3RoadTeamId"))))
    problems += [f"{r['gameId']}: log home {r['homeTeamId']} vs V3 {r['v3HomeTeamId']}"
                 for r in clash.iter_rows(named=True)]
    unflagged = ok.filter(pl.col("logNeutral") & ~pl.col("isNeutral").fill_null(False))
    problems += [f"{r['gameId']}: no home row in the log but V3 isNeutral is not true"
                 for r in unflagged.iter_rows(named=True)]

    out = g.with_columns(
        pl.when(pl.col("logNeutral")).then(pl.col("v3HomeTeamId")).otherwise(pl.col("homeTeamId")).alias("homeTeamId"),
        pl.when(pl.col("logNeutral")).then(pl.col("v3RoadTeamId")).otherwise(pl.col("roadTeamId")).alias("roadTeamId"),
        (pl.col("logNeutral") | pl.col("isNeutral").fill_null(False)).alias("neutral"),
    ).select(COLS).sort("gameId")
    return out, problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    games, problems = build()
    for p in problems[:50]:
        print("PROBLEM", p)
    if args.check:
        old = pl.read_csv(DEST, schema=games.schema)
        same = old.equals(games)
        print(f"games: {games.height} rows, {len(problems)} problems, file {'reproduces' if same else 'DIFFERS'}")
        return 0 if same and not problems else 1
    games.write_csv(DEST)
    by = games.group_by("league", "status").len().sort("league", "status")
    print(by)
    print(f"games: {games.height} rows written to {DEST.relative_to(lib.ROOT)}, {len(problems)} problems")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
