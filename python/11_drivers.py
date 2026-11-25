"""Part 3: the other drivers of a game's crowd (decision 18 in
docs/design.md): the playoff race, a new arena, an expansion team's first
season, and a relocation, in one game-level model with the star and
calendar terms of 09_star_absence.py.

Inputs: the step 9 frame (09_star_absence.load), the standings cache
(10_standings.py), the playoff and play-in logs, the team-game logs, and
reference/arena_openings.csv (Wikipedia, decision 18). Writes:

  output/drivers.csv      per league: every term's effect with a
                          cluster-robust 95% interval and its count of
                          games (events) and of home team-seasons with
                          the term (treatedClusters); a term with no games
                          in a league's sample has no estimate
  output/race_counts.csv  per league and season: home games in the model
                          frame, and games with the home or road team in
                          the race

NBA: Tobit on share of capacity, censored at 1, the step 9 NBA seasons.
WNBA: OLS on log attendance with otherVenue. Fixed effects: month, home
franchise (not team-season, so the team-season drivers are identified
within a franchise over time), and road team-season. Home franchises, then
road team-seasons, with every game censored leave, repeated. Clusters: home
team-season. Records (winPctToDate, lastWinPct) are per +10 points; an
expansion team's missing last season is 0.5. Units: NBA share of capacity,
WNBA percent; se on the model's linear scale. R/drivers.R writes the same
tables to data/*_r.csv for 03_reconcile.py.

Gates (exit 1): every star season has standings; every log team is in
them with the logs' final record; in each seeding group the postseason
teams' final records are at least every other team's (ties allowed).
Printed for review: the expansion and relocation lists, and each new arena
against the capacity blocks.

    python -I python/11_drivers.py [--check]
"""
from __future__ import annotations

import argparse
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

s9 = importlib.import_module("09_star_absence")
OPENINGS = lib.ROOT / "reference" / "arena_openings.csv"
# Standings records that differ from the team-game logs, each checked by
# hand (November 25, 2026). The logs lack one game of each 2007 and 2009
# pair (both teams have 33 rows of 34); the 2018 game is the Aces' forfeit
# at Washington (August 3, 2018), a null WL in the logs.
_LOG_GAP = "one game missing from the team-game logs"
_FORFEIT = "the August 3, 2018 forfeit, no result in the logs"
RECORD_EXCEPTIONS = {("wnba", 2007, 1611661313): _LOG_GAP, ("wnba", 2007, 1611661323): _LOG_GAP,
                     ("wnba", 2009, 1611661313): _LOG_GAP, ("wnba", 2009, 1611661320): _LOG_GAP,
                     ("wnba", 2018, 1611661322): _FORFEIT, ("wnba", 2018, 1611661319): _FORFEIT}
RECORD_TERMS = ["winPctToDate", "lastWinPct"]
DRIVER_TERMS = ["homeRace", "roadRace", "newArena1", "newArena23", "expansion1", "relocation1"]
TERMS = (s9.OUT_TERMS + s9.STAR_TERMS + RECORD_TERMS + ["fri", "sat", "sun"] + s9.CAL_TERMS + DRIVER_TERMS)
SCHEMA = {"league": pl.Utf8, "model": pl.Utf8, "term": pl.Utf8, "scale": pl.Utf8, "estimate": pl.Float64,
          "se": pl.Float64, "lo": pl.Float64, "hi": pl.Float64, "n": pl.Int64, "censored": pl.Int64,
          "clusters": pl.Int64, "events": pl.Int64, "treatedClusters": pl.Int64, "dropped": pl.Utf8}


def all_logs() -> pl.DataFrame:
    return pl.concat([lib.read_log(lg, s) for lg in lib.LEAGUES for s in lib.SEASONS[lg] if lib.log_path(lg, s).exists()])


def standings() -> pl.DataFrame:
    rows = [lib.read_standings(lg, s).with_columns(pl.lit(lg).alias("league"), pl.lit(s).cast(pl.Int64).alias("season"))
            for lg, seasons in lib.STAR_SEASONS.items() for s in seasons]
    return pl.concat(rows).select("league", "season", "teamId", "conference", "teamCity", "wins", "losses")


def postseason() -> pl.DataFrame:
    rows = [(lg, s, t) for lg, seasons in lib.STAR_SEASONS.items() for s in seasons for t in lib.postseason_teams(lg, s)]
    return pl.DataFrame(rows, schema={"league": pl.Utf8, "season": pl.Int64, "teamId": pl.Int64}, orient="row")


def results(logs: pl.DataFrame) -> pl.DataFrame:
    """win_records rows with gameDate (a date) and win, for race_vars."""
    rec = lib.win_records(logs)
    wl = logs.filter(pl.col("WL").is_in(["W", "L"])).select(
        pl.col("GAME_ID").alias("gameId"), pl.col("TEAM_ID").cast(pl.Int64).alias("teamId"),
        pl.col("GAME_DATE").str.to_date().alias("gameDate"), (pl.col("WL") == "W").cast(pl.Int64).alias("win"))
    return rec.join(wl, on=["gameId", "teamId"])


def gates(st: pl.DataFrame, rec: pl.DataFrame, grp: pl.DataFrame, post: pl.DataFrame) -> list[str]:
    bad = []
    final = (rec.group_by("league", "season", "teamId").agg(pl.col("seasonWins").first(), pl.col("seasonGames").first())
             .filter(pl.struct("league", "season").is_in(st.select("league", "season").unique().to_dicts())))
    j = final.join(st, on=["league", "season", "teamId"], how="left")
    missing = j.filter(pl.col("conference").is_null())
    bad += [f"standings: {lg} {s} team {t} has no standings row" for lg, s, t in missing.select("league", "season", "teamId").iter_rows()]
    off = j.filter(pl.col("wins").is_not_null() & ((pl.col("wins") != pl.col("seasonWins"))
                                                  | (pl.col("wins") + pl.col("losses") != pl.col("seasonGames"))))
    for lg, s, t in off.select("league", "season", "teamId").iter_rows():
        if (lg, s, t) in RECORD_EXCEPTIONS:
            print(f"standings: {lg} {s} team {t} record differs from the logs, known: {RECORD_EXCEPTIONS[(lg, s, t)]}")
        else:
            bad.append(f"standings: {lg} {s} team {t} record differs from the logs")
    d = grp.join(st.select("league", "season", "teamId", (pl.col("wins") - pl.col("losses")).alias("diff")),
                 on=["league", "season", "teamId"]).join(post.with_columns(pl.lit(True).alias("post")),
                                                         on=["league", "season", "teamId"], how="left")
    chk = (d.group_by("league", "season", "grp")
           .agg(pl.col("diff").filter(pl.col("post").is_not_null()).min().alias("worstIn"),
                pl.col("diff").filter(pl.col("post").is_null()).max().alias("bestOut")))
    viol = chk.filter(pl.col("worstIn") < pl.col("bestOut")).sort("league", "season", "grp")
    for lg, s, g, wi, bo in viol.iter_rows():
        print(f"line: {lg} {s} {g}: a postseason team at {wi} (W - L) below a team left out at {bo}")
    print(f"line gate: {viol.height} of {chk.height} seeding groups have a postseason team below one left out")
    if viol.height > 3:
        bad.append(f"line: {viol.height} groups fail (more than a few: stop and ask)")
    return bad


def review(ts: pl.DataFrame, st: pl.DataFrame, arenas: pl.DataFrame) -> None:
    star = pl.lit(False)
    for lg, seasons in lib.STAR_SEASONS.items():
        star = star | ((pl.col("league") == lg) & pl.col("season").is_in(list(seasons)))
    names = st.select("league", "season", "teamId", "teamCity")
    for col in ("expansion1", "relocation1"):
        x = ts.filter(star & (pl.col(col) == 1)).join(names, on=["league", "season", "teamId"], how="left")
        print(f"{col}: " + "; ".join(f"{lg} {s} {c or t}" for lg, t, s, c in
                                     x.select("league", "teamId", "season", "teamCity").sort("league", "season").iter_rows()))
    cap = pl.read_csv(lib.OUT / "capacity.csv")
    main = (cap.filter(pl.col("tier") != "secondary").sort(["games", "arenaId"], descending=[True, False])
            .group_by("league", "season", "homeTeamId", maintain_order=True).first()
            .sort("league", "homeTeamId", "season")
            .with_columns(pl.col("arenaId").shift(1).over("league", "homeTeamId").alias("prevId"),
                          pl.col("capacity").shift(1).over("league", "homeTeamId").alias("prevCap"),
                          pl.col("maxAttendance").shift(1).over("league", "homeTeamId").alias("prevMax")))
    moved = main.filter((pl.col("arenaId") != pl.col("prevId"))
                        | ((pl.col("capacity") - pl.col("prevCap")).abs() > 0.02 * pl.col("prevCap"))
                        | ((pl.col("maxAttendance") - pl.col("prevMax")).abs() > 0.05 * pl.col("prevMax")))
    for lg, t, s in arenas.select("league", "teamId", "firstSeason").iter_rows():
        near = moved.filter((pl.col("league") == lg) & (pl.col("homeTeamId") == t) & pl.col("season").is_between(s - 1, s + 1))
        print(f"new arena {lg} {t} {s}: {'a block change in ' + ', '.join(map(str, near['season'].to_list())) if near.height else 'NO block change within a season'}")


def frame_with_drivers(frame, rec, st, post, logs) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The frame with the driver terms, and the seeding groups, team-season
    flags, and counted new arenas (for the gates and the review)."""
    grp = lib.race_groups(st.select("league", "season", "teamId", "conference"), post)
    dates = frame.select("league", "season", pl.col("gameDate").str.to_date()).unique()
    race = lib.race_vars(rec, dates, grp)
    presence = (logs.select(pl.col("GAME_ID").alias("gameId"), pl.col("TEAM_ID").cast(pl.Int64).alias("teamId"))
                .with_columns(pl.col("gameId").map_elements(lib.league_from_game_id, return_dtype=pl.Utf8).alias("league"),
                              pl.col("gameId").map_elements(lib.season_from_game_id, return_dtype=pl.Int64).alias("season"))
                .select("league", "season", "teamId").unique()
                .join(st.select("league", "season", "teamId", "teamCity"), on=["league", "season", "teamId"], how="left"))
    ts = lib.team_seasons(presence)
    arenas = lib.new_arenas(pl.read_csv(OPENINGS))
    last = (rec.group_by("league", "season", "teamId").agg(pl.col("seasonWins").first(), pl.col("seasonGames").first())
            .select("league", (pl.col("season") + 1).alias("season"), pl.col("teamId").alias("homeTeamId"),
                    (pl.col("seasonWins") / pl.col("seasonGames")).alias("lastWinPct")))
    out = (lib.arena_vars(frame, arenas)
           .join(race.select("gameId", pl.col("teamId").alias("homeTeamId"), pl.col("inRace").alias("homeRace")),
                 on=["gameId", "homeTeamId"], how="left")
           .join(race.select("gameId", pl.col("teamId").alias("roadTeamId"), pl.col("inRace").alias("roadRace")),
                 on=["gameId", "roadTeamId"], how="left")
           .join(ts.rename({"teamId": "homeTeamId"}), on=["league", "season", "homeTeamId"], how="left")
           .join(last, on=["league", "season", "homeTeamId"], how="left")
           .with_columns(pl.col("lastWinPct").fill_null(0.5), *[pl.col(c).fill_null(0) for c in DRIVER_TERMS]))
    return out, grp, ts, arenas


def drop_censored(d: pl.DataFrame) -> tuple[pl.DataFrame, int, int]:
    nh = nr = 0
    while True:
        h = d.group_by("homeTeamId").agg(pl.col("censored").all().alias("a")).filter("a")["homeTeamId"]
        d = d.filter(~pl.col("homeTeamId").is_in(h.implode()))
        r = d.group_by("roadTeamSeason").agg(pl.col("censored").all().alias("a")).filter("a")["roadTeamSeason"]
        d = d.filter(~pl.col("roadTeamSeason").is_in(r.implode()))
        nh, nr = nh + h.len(), nr + r.len()
        if h.len() == 0 and r.len() == 0:
            return d, nh, nr


def fit_rows(league, model, scale, d, terms, fit_fn, extra) -> list[dict]:
    live = [t for t in terms if d[t].cast(pl.Float64).std() > 0]
    X, names = lib.dummy_design(d, live, ["month", "homeTeamId", "roadTeamSeason"])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise SystemExit(f"{league}: design rank {np.linalg.matrix_rank(X)} of {X.shape[1]} columns")
    fit = fit_fn(X)
    cl = np.asarray(s9.clusters(d))
    rows = []
    for t in terms:
        events = int(d[t].sum()) if t not in RECORD_TERMS else None
        treated = len(set(cl[d[t].to_numpy() != 0])) if t not in RECORD_TERMS else None
        row = {"league": league, "model": model, "term": t, "scale": scale, "estimate": None, "se": None, "lo": None,
               "hi": None, "events": events, "treatedClusters": treated, **extra(fit)}
        if t in names:
            j = names.index(t)
            step = lib.WIN_STEP if t in RECORD_TERMS else 1.0
            est, se = step * float(fit["b"][j]), step * math.sqrt(fit["cov"][j, j])
            v = [est, est - lib.Z95 * se, est + lib.Z95 * se]
            if scale == "percent":
                v = [100 * (math.exp(x) - 1) for x in v]
            row.update(estimate=v[0], se=se, lo=v[1], hi=v[2])
        rows.append(row)
    return rows


def drivers(frame: pl.DataFrame) -> pl.DataFrame:
    d = frame.filter((pl.col("league") == "nba") & pl.col("share").is_not_null()
                     & pl.col("season").is_in(s9.nba_seasons(frame)))
    m, nh, nr = drop_censored(d)
    y, cens = np.minimum(m["share"].to_numpy(), 1.0), m["censored"].to_numpy()
    rows = fit_rows("nba", "tobit_share", "share", m, TERMS, lambda X: lib.tobit_fit(y, cens, X, s9.clusters(m)),
                    lambda f: {"n": f["n"], "censored": f["censored"], "clusters": len(set(s9.clusters(m))),
                               "dropped": f"{nh} home franchises and {nr} road team-seasons with every game censored"})
    w = frame.filter(pl.col("league") == "wnba")
    yw = np.log(w["attendance"].to_numpy().astype(float))
    rows += fit_rows("wnba", "ols_log_attendance", "percent", w, TERMS + ["otherVenue"],
                     lambda X: lib.ols_fit(yw, X, s9.clusters(w)),
                     lambda f: {"n": f["n"], "censored": None, "clusters": len(set(s9.clusters(w))), "dropped": ""})
    return pl.DataFrame(rows, schema=SCHEMA)


def race_counts(frame: pl.DataFrame) -> pl.DataFrame:
    return (frame.group_by("league", "season").agg(pl.len().alias("games"), pl.col("homeRace").sum(),
                                                   pl.col("roadRace").sum())
            .sort("league", "season"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    logs = all_logs()
    rec = results(logs)
    st, post = standings(), postseason()
    frame, grp, ts, arenas = frame_with_drivers(s9.load(), rec, st, post, logs)
    bad = gates(st, rec, grp, post)
    review(ts, st, arenas)
    out = {"drivers": drivers(frame), "race_counts": race_counts(frame)}
    for name, t in out.items():
        dest = lib.OUT / f"{name}.csv"
        if args.check:
            old = pl.read_csv(dest, schema=t.schema)
            num = [c for c, dt in t.schema.items() if dt == pl.Float64]
            same = old.drop(num).equals(t.drop(num)) and all(
                ((old[c] - t[c]).abs().fill_null(0) <= 1e-9).all() and old[c].is_null().equals(t[c].is_null())
                for c in num)
            bad += [] if same else [f"{name} differs"]
            print(f"{name}: {'reproduces' if same else 'DIFFERS'}")
        else:
            t.write_csv(dest)
            print(f"{name}: {t.height} rows written")
    for b in bad:
        print("PROBLEM", b)
    print("drivers: ok" if not bad else f"drivers: {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
