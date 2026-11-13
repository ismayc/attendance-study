"""Part 2: the road draw (decision 16 in docs/design.md).

Builds the local table data/road_games.csv (one row per home game with the
road team, lib.road_frame) and writes two committed tables:

  output/road_draw.csv   per league, season, and road team: the road draw,
                         the road team's effect minus the mean road effect
                         of the season, with a cluster-robust 95% interval
  output/road_record.csv per league: the effect of +10 points of the road
                         team's record this season (before the game) and
                         last season, with road franchise and home
                         team-season fixed effects

NBA: Tobit on share of capacity, censored at 1, one fit per season (the
seasons of model 1), home team dummies, the home record before the game,
Friday, Saturday, and Sunday, road team dummies. A home team with every
game censored leaves. A road team with every remaining game censored has
no finite effect: its row is the 95% profile-likelihood lower bound
(bound = true, hi missing), lib.profile_lower.
WNBA: OLS on log attendance, one fit per season, every arena block, same
variables. A game at a second venue enters: a demand move (lib.venue_moves:
the home team sells out its usual arena and the venue is larger) with no
dummy, so its crowd counts as draw; any other with an otherVenue dummy.

Units: NBA estimates in share of capacity, WNBA in percent of attendance
(100 * (exp(effect) - 1)); se on the model's linear scale. Clusters: home
team-season. R/road_draw.R writes the same tables to data/*_r.csv for
03_reconcile.py.

    python -I python/07_road_draw.py [--check]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

COVARS = ["winPctToDate", "fri", "sat", "sun"]
VENUES = lib.ROOT / "reference" / "venue_capacity.csv"
DRAW_SCHEMA = {"league": pl.Utf8, "season": pl.Int64, "roadTeamId": pl.Int64, "team": pl.Utf8,
               "scale": pl.Utf8, "games": pl.Int64, "censored": pl.Int64, "estimate": pl.Float64,
               "se": pl.Float64, "lo": pl.Float64, "hi": pl.Float64, "bound": pl.Boolean,
               "droppedHomeTeams": pl.Utf8}
RECORD_SCHEMA = {"league": pl.Utf8, "model": pl.Utf8, "term": pl.Utf8, "scale": pl.Utf8,
                 "estimate": pl.Float64, "se": pl.Float64, "lo": pl.Float64, "hi": pl.Float64,
                 "n": pl.Int64, "censored": pl.Int64, "clusters": pl.Int64, "droppedTeams": pl.Utf8}


def load() -> tuple[pl.DataFrame, dict]:
    games = pl.read_csv(lib.DATA / "games.csv", infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
    cap = pl.read_csv(lib.OUT / "capacity.csv")
    pairs = sorted({(lg, s + d) for lg, s in games.select("league", "season").unique().iter_rows() for d in (-1, 0)})
    logs = pl.concat([lib.read_log(lg, s) for lg, s in pairs if lib.log_path(lg, s).exists()])
    abbr = {}
    for gid, tid, a in logs.select("GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION").iter_rows():
        abbr[(lib.league_from_game_id(gid), lib.season_from_game_id(gid), int(tid))] = a
    venues = pl.read_csv(VENUES)
    return lib.venue_moves(lib.road_frame(games, cap, lib.win_records(logs)), cap, venues), abbr


def clusters(d: pl.DataFrame) -> list[str]:
    return [f"{t}-{s}" for t, s in zip(d["homeTeamId"].to_list(), d["season"].to_list())]


def nba_seasons(frame: pl.DataFrame) -> list[int]:
    """Seasons of model 1: SHARE_TEAMS_MIN or more home teams with a share."""
    d = frame.filter((pl.col("league") == "nba") & pl.col("share").is_not_null())
    t = d.group_by("season").agg(pl.col("homeTeamId").n_unique().alias("n"))
    return sorted(t.filter(pl.col("n") >= lib.SHARE_TEAMS_MIN)["season"].to_list())


def road_columns(names: list[str]) -> list[int]:
    return [j for j, n in enumerate(names) if n.startswith("roadTeamId_")]


def row(league, season, team, abbr, scale, games, cens, est, se, lo, hi, bound, dropped):
    return {"league": league, "season": season, "roadTeamId": team, "team": abbr.get((league, season, team), ""),
            "scale": scale, "games": games, "censored": cens, "estimate": est, "se": se, "lo": lo, "hi": hi,
            "bound": bound, "droppedHomeTeams": dropped}


def nba_season(frame: pl.DataFrame, season: int, abbr: dict) -> list[dict]:
    d = frame.filter((pl.col("league") == "nba") & (pl.col("season") == season) & pl.col("share").is_not_null())
    allc = d.group_by("homeTeamId").agg(pl.col("censored").all().alias("a")).filter("a")["homeTeamId"].to_list()
    d = d.filter(~pl.col("homeTeamId").is_in(allc))
    dropped = " ".join(str(t) for t in sorted(allc))
    full = sorted(d.group_by("roadTeamId").agg(pl.col("censored").all().alias("a")).filter("a")["roadTeamId"].to_list())
    m = d.filter(~pl.col("roadTeamId").is_in(full))
    X, names = lib.dummy_design(m, COVARS, ["homeTeamId", "roadTeamId"])
    y, cens = np.minimum(m["share"].to_numpy(), 1.0), m["censored"].to_numpy()
    fit = lib.tobit_fit(y, cens, X, clusters(m))
    rj = road_columns(names)
    est, se = lib.centered(fit["b"][rj], fit["cov"][np.ix_(rj, rj)])
    roads = sorted(set(m["roadTeamId"].to_list()))
    counts = {t: (n, c) for t, n, c in m.group_by("roadTeamId").agg(pl.len(), pl.col("censored").sum()).iter_rows()}
    rows = [row("nba", season, t, abbr, "share", counts[t][0], counts[t][1], float(e), float(s),
                float(e - lib.Z95 * s), float(e + lib.Z95 * s), False, dropped)
            for t, e, s in zip(roads, est, se)]
    for k in full:
        # Profile fit: k's games back in, the other full-censored road
        # teams still out, k's effect an offset, the main fit's road dummies.
        dk_frame = d.filter(pl.col("roadTeamId").is_in(roads + [k]))
        Xh, _ = lib.dummy_design(dk_frame, COVARS, ["homeTeamId"])
        rv = dk_frame["roadTeamId"].to_numpy()
        Xk = np.column_stack([Xh] + [(rv == t).astype(float) for t in roads[1:]])
        dk = (rv == k).astype(float)
        yk, ck = np.minimum(dk_frame["share"].to_numpy(), 1.0), dk_frame["censored"].to_numpy()
        dlo, fk = lib.profile_lower(yk, ck, Xk, clusters(dk_frame), dk, fit["ll"])
        lower = dlo - fk["b"][Xh.shape[1]:].sum() / len(roads)
        n_k = int(dk.sum())
        rows.append(row("nba", season, k, abbr, "share", n_k, n_k, float(lower), None, float(lower), None,
                        True, dropped))
    return rows


def wnba_season(frame: pl.DataFrame, season: int, abbr: dict) -> list[dict]:
    d = frame.filter((pl.col("league") == "wnba") & (pl.col("season") == season))
    covars = COVARS + (["otherVenue"] if d["otherVenue"].sum() > 0 else [])
    X, names = lib.dummy_design(d, covars, ["homeTeamId", "roadTeamId"])
    fit = lib.ols_fit(np.log(d["attendance"].to_numpy().astype(float)), X, clusters(d))
    rj = road_columns(names)
    est, se = lib.centered(fit["b"][rj], fit["cov"][np.ix_(rj, rj)])
    counts = {t: n for t, n in d.group_by("roadTeamId").agg(pl.len()).iter_rows()}
    pct = lambda v: 100 * (math.exp(v) - 1)  # noqa: E731
    return [row("wnba", season, t, abbr, "percent", counts[t], None, pct(e), float(s),
                pct(e - lib.Z95 * s), pct(e + lib.Z95 * s), False, "")
            for t, e, s in zip(sorted(counts), est, se)]


def road_draw(frame: pl.DataFrame, abbr: dict) -> pl.DataFrame:
    rows = []
    for s in nba_seasons(frame):
        rows += nba_season(frame, s, abbr)
    for s in sorted(set(frame.filter(pl.col("league") == "wnba")["season"].to_list())):
        rows += wnba_season(frame, s, abbr)
    return pl.DataFrame(rows, schema=DRAW_SCHEMA).sort("league", "season", "roadTeamId")


RECORD_TERMS = ["roadWinPctToDate", "roadLastWinPct"]


def record_sample(frame: pl.DataFrame, league: str) -> pl.DataFrame:
    d = frame.filter((pl.col("league") == league) & (pl.col("roadPriorGames") >= lib.PRIOR_MIN)
                     & pl.col("roadLastWinPct").is_not_null())
    if league == "nba":
        d = d.filter(pl.col("share").is_not_null() & pl.col("season").is_in(nba_seasons(frame)))
    return d.with_columns((pl.col("homeTeamId") * 10000 + pl.col("season")).alias("homeTeamSeason"))


def record_rows(league, model, scale, names, b, cov, extra) -> list[dict]:
    rows = []
    for term in RECORD_TERMS:
        j = names.index(term)
        est, se = lib.WIN_STEP * b[j], lib.WIN_STEP * math.sqrt(cov[j, j])
        v = [est, est - lib.Z95 * se, est + lib.Z95 * se]
        if scale == "percent":
            v = [100 * (math.exp(x) - 1) for x in v]
        rows.append({"league": league, "model": model, "term": term, "scale": scale, "estimate": v[0],
                     "se": se, "lo": v[1], "hi": v[2], **extra})
    return rows


def road_record(frame: pl.DataFrame) -> pl.DataFrame:
    rows = []
    d = record_sample(frame, "nba")
    allc = d.group_by("homeTeamSeason").agg(pl.col("censored").all().alias("a")).filter("a")["homeTeamSeason"]
    m = d.filter(~pl.col("homeTeamSeason").is_in(allc.implode()))
    X, names = lib.dummy_design(m, ["winPctToDate", *RECORD_TERMS, "fri", "sat", "sun"],
                                ["homeTeamSeason", "roadTeamId"])
    fit = lib.tobit_fit(np.minimum(m["share"].to_numpy(), 1.0), m["censored"].to_numpy(), X, clusters(m))
    extra = {"n": fit["n"], "censored": fit["censored"], "clusters": len(set(clusters(m))),
             "droppedTeams": f"{allc.len()} home team-seasons with every game censored"}
    rows += record_rows("nba", "tobit_share", "share", names, fit["b"], fit["cov"], extra)
    w = record_sample(frame, "wnba")
    X, names = lib.dummy_design(w, ["winPctToDate", *RECORD_TERMS, "fri", "sat", "sun", "otherVenue"],
                                ["homeTeamSeason", "roadTeamId"])
    fit = lib.ols_fit(np.log(w["attendance"].to_numpy().astype(float)), X, clusters(w))
    extra = {"n": fit["n"], "censored": None, "clusters": len(set(clusters(w))), "droppedTeams": ""}
    rows += record_rows("wnba", "ols_log_attendance", "percent", names, fit["b"], fit["cov"], extra)
    return pl.DataFrame(rows, schema=RECORD_SCHEMA)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    frame, abbr = load()
    out = {"road_draw": road_draw(frame, abbr), "road_record": road_record(frame)}
    bad = 0
    if not args.check:
        frame.write_csv(lib.DATA / "road_games.csv")
        print(f"road_games: {frame.height} rows written (local)")
    for name, t in out.items():
        dest = lib.OUT / f"{name}.csv"
        if args.check:
            old = pl.read_csv(dest, schema=t.schema)
            num = [c for c, dt in t.schema.items() if dt == pl.Float64]
            same = old.drop(num).equals(t.drop(num)) and all(
                ((old[c] - t[c]).abs().fill_null(0) <= 1e-9).all() and old[c].is_null().equals(t[c].is_null())
                for c in num)
            bad += not same
            print(f"{name}: {'reproduces' if same else 'DIFFERS'}")
        else:
            t.write_csv(dest)
            print(f"{name}: {t.height} rows written")
    print("road draw: ok" if not bad else f"road draw: {bad} tables differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
