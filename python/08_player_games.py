"""Part 3, step 1: who played, and the star variables per game (decision 17
in docs/design.md).

Reads the family play-by-play archive (lib.ARCHIVE, one parquet file per
league and season, regular season) for the star seasons (lib.STAR_SEASONS)
and writes:

  data/player_games.csv  local: one row per game, team, and player who
                         appears, with points (lib.player_games)
  data/star_games.csv    local: one row per game with archive events, the
                         six star variables (lib.star_game_vars) and the
                         local start hour (lib.local_hour, from the V3 cache)
  output/star_counts.csv committed: per league and season, the games with
                         star variables and the sums of the six variables

Gates (exit 1 on a failure):
  points     per team-game, archive points equal the log PTS in 99% or
             more of the team-games both sources have, in every league
             season except the named exceptions (POINTS_EXCEPTIONS)
  inactives  a player on a V3 inactive list never appears in that game
             (summary cache, every game with a list)

Also prints, as a check and not a gate, the share of archive star
absences that V3 lists inactive, per league, over team-games whose V3
inactive list is not empty. R/star_absence.R builds the same two data
tables and star_counts from the archive for 03_reconcile.py.

    python -I python/08_player_games.py [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

MATCH_MIN = 0.99
# Looked at November 25, 2026 (docs/findings/star-absence.md): WNBA 1997
# has 7 team-games 1 to 19 points high (no attendance that season, so out of
# the model anyway); WNBA 1998 has 3 team-games 2 to 9 points off, 295 of
# 298 matched, too small to move a top-10 scoring rank.
POINTS_EXCEPTIONS = {("wnba", 1997), ("wnba", 1998)}


def load_player_games() -> pl.DataFrame:
    frames = []
    for lg, seasons in lib.STAR_SEASONS.items():
        for s in seasons:
            p = lib.archive_path(lg, s)
            if not p.exists():
                raise FileNotFoundError(p)
            frames.append(lib.player_games(pl.read_parquet(p, columns=lib.EVENT_COLS)))
    return pl.concat(frames)


def points_gate(pg: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    team = pg.group_by("gameId", "teamId").agg(pl.col("pts").sum())
    logs = []
    for lg, seasons in lib.STAR_SEASONS.items():
        for s in seasons:
            logs.append(pl.read_csv(lib.log_path(lg, s), infer_schema_length=0).select(
                pl.col("GAME_ID").alias("gameId"), pl.col("TEAM_ID").cast(pl.Int64).alias("teamId"),
                pl.col("PTS").cast(pl.Int64).alias("logPts")))
    t = team.join(pl.concat(logs), on=["gameId", "teamId"]).with_columns(
        pl.col("gameId").map_elements(lib.league_from_game_id, return_dtype=pl.Utf8).alias("league"),
        pl.col("gameId").map_elements(lib.season_from_game_id, return_dtype=pl.Int64).alias("season"))
    rate = (t.group_by("league", "season").agg(pl.len().alias("teamGames"),
                                               (pl.col("pts") == pl.col("logPts")).sum().alias("match"))
            .with_columns((pl.col("match") / pl.col("teamGames")).alias("rate")).sort("league", "season"))
    bad = [f"points {lg} {s}: {m} of {n} team-games match" for lg, s, n, m, r in rate.iter_rows()
           if r < MATCH_MIN and (lg, s) not in POINTS_EXCEPTIONS]
    return rate, bad


def inactive_lists(game_ids: list[str]) -> pl.DataFrame:
    """gameId, teamId, personId for every V3 inactive in the cache."""
    rows = []
    for g in game_ids:
        p = lib.summary_path(g)
        if not p.exists():
            continue
        s = lib.read_summary(p).get("boxScoreSummary") or {}
        for side in ("homeTeam", "awayTeam"):
            t = s.get(side) or {}
            for q in t.get("inactives") or []:
                rows.append((g, int(t["teamId"]), int(q["personId"])))
    return pl.DataFrame(rows, schema={"gameId": pl.Utf8, "teamId": pl.Int64, "personId": pl.Int64}, orient="row")


def inactive_check(pg: pl.DataFrame, tg: pl.DataFrame) -> list[str]:
    ina = inactive_lists(sorted(set(tg["gameId"].to_list())))
    clash = ina.join(pg, on=["gameId", "teamId", "personId"])
    bad = [f"inactives: {clash.height} V3 inactive players appear in the archive"] if clash.height else []
    with_list = ina.select("gameId", "teamId").unique()
    ab = lib.star_rows(pg, tg).filter("absent").join(with_list, on=["gameId", "teamId"])
    ab = ab.join(ina.with_columns(pl.lit(True).alias("listed")), on=["gameId", "teamId", "personId"], how="left")
    for (lg,), d in ab.group_by("league", maintain_order=True):
        n, k = d.height, int(d["listed"].fill_null(False).sum())
        print(f"inactive check {lg}: {k} of {n} star absences on a team-game with a V3 list are listed inactive"
              f" ({k / n:.1%})" if n else f"inactive check {lg}: no team-game with a V3 list")
    print(f"inactives: {ina.height} V3 inactive rows, {clash.height} appear in the archive")
    return bad


def star_counts(sg: pl.DataFrame, tg: pl.DataFrame) -> pl.DataFrame:
    ls = tg.select("gameId", "league", "season").unique()
    return (sg.join(ls, on="gameId").group_by("league", "season")
            .agg(pl.len().alias("games"), *[pl.col(v).sum() for v in lib.STAR_VARS])
            .sort("league", "season"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    games = pl.read_csv(lib.DATA / "games.csv", infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
    pg = load_player_games()
    tg = lib.team_games(games, set(pg["gameId"].unique().to_list()))
    sg = lib.star_game_vars(pg, tg)
    counts = star_counts(sg, tg)
    hours = [lib.local_hour(lib.read_summary(lib.summary_path(g))) if lib.summary_path(g).exists() else None
             for g in sg["gameId"].to_list()]
    sg = sg.with_columns(pl.Series("localHour", hours, dtype=pl.Int64))
    print(f"local start hour: {sg['localHour'].null_count()} of {sg.height} games have none (abroad or no record)")
    rate, bad = points_gate(pg)
    low = rate.filter(pl.col("rate") < 1)
    print(f"points: {rate.height} league-seasons, {rate.height - low.height} match in every team-game")
    for lg, s, n, m, r in low.iter_rows():
        print(f"  points {lg} {s}: {m} of {n} ({r:.2%})")
    bad += inactive_check(pg, tg)
    tables = {lib.DATA / "player_games.csv": pg, lib.DATA / "star_games.csv": sg, lib.OUT / "star_counts.csv": counts}
    for dest, t in tables.items():
        if args.check:
            old = pl.read_csv(dest, schema=t.schema)
            same = old.equals(t)
            bad += [] if same else [f"{dest.name} differs"]
            print(f"{dest.name}: {'reproduces' if same else 'DIFFERS'}")
        else:
            t.write_csv(dest)
            print(f"{dest.name}: {t.height} rows written")
    for b in bad:
        print("PROBLEM", b)
    print("player games: ok" if not bad else f"player games: {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
