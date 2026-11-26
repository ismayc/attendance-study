"""Part 3: does a star's absence cost attendance? (decision 17 in
docs/design.md)

Joins the star variables of 08_player_games.py (data/star_games.csv) onto
the part 2 frame (lib.road_frame with lib.venue_moves) and writes two
committed tables:

  output/star_absence.csv per league: the effect of one absent star, home
                          and road, known and surprise, the known minus
                          surprise contrast, and the effect of one more
                          star on each side, with cluster-robust 95%
                          intervals
  output/star_sellout.csv NBA model sample: the sellout share of games with
                          no absent star on a side, with a known absence,
                          and with only a surprise absence (Wilson 95%)

NBA: Tobit on share of capacity, censored at 1, model 1 seasons from
1996-97. WNBA: OLS on log attendance, every season with archive events and
attendance, with otherVenue. Both: home team-season and road team-season
dummies, the home record to date, Friday, Saturday, and Sunday, and month
dummies (Chester, November 25, 2026: star absences and sellouts both rise
from November to April, so without month an absent star seems to add
fans), and three calendar terms (Chester, the same day, after the WNBA
check): a day game (local start before 3 pm), the home team's final home
game, and its last three home games. Three sensitivity fits sit beside each
main model: month dummies only (model name ending _month_only), neither
(_no_month), and the main model plus one time slope per home team-season
(_team_trend, WNBA only; Chester, November 26, 2026, after the WNBA check
found attendance already high before season-ending star absences). A game with no local start hour (abroad, no record) leaves.
Units: NBA
in share of capacity (0.01 is one point), WNBA in percent; se on the
model's linear scale. Clusters: home team-season. R/star_absence.R writes
the same tables to data/*_r.csv for 03_reconcile.py.

    python -I python/09_star_absence.py [--check]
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

VENUES = lib.ROOT / "reference" / "venue_capacity.csv"
OUT_TERMS = ["homeOutKnown", "homeOutSurprise", "roadOutKnown", "roadOutSurprise"]
STAR_TERMS = ["homeStars", "roadStars"]
CAL_TERMS = ["dayGame", "lastHome", "last3"]
VARIANTS = [("", True, True, False), ("_month_only", True, False, False), ("_no_month", False, False, False),
            ("_team_trend", True, True, True)]
BASE = ["winPctToDate", "fri", "sat", "sun"]
CONTRASTS = [("homeKnownMinusSurprise", "homeOutKnown", "homeOutSurprise"),
             ("roadKnownMinusSurprise", "roadOutKnown", "roadOutSurprise")]
LOSS_MAX = 0.05   # stop if the star sample loses more of the part 2 games
EFFECT_SCHEMA = {"league": pl.Utf8, "model": pl.Utf8, "term": pl.Utf8, "scale": pl.Utf8, "estimate": pl.Float64,
                 "se": pl.Float64, "lo": pl.Float64, "hi": pl.Float64, "n": pl.Int64, "censored": pl.Int64,
                 "clusters": pl.Int64, "events": pl.Int64, "dropped": pl.Utf8}
SELLOUT_SCHEMA = {"side": pl.Utf8, "group": pl.Utf8, "games": pl.Int64, "sellouts": pl.Int64,
                  "share": pl.Float64, "lo": pl.Float64, "hi": pl.Float64}


def load() -> pl.DataFrame:
    games = pl.read_csv(lib.DATA / "games.csv", infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
    cap = pl.read_csv(lib.OUT / "capacity.csv")
    pairs = sorted({(lg, s + d) for lg, s in games.select("league", "season").unique().iter_rows() for d in (-1, 0)})
    logs = pl.concat([lib.read_log(lg, s) for lg, s in pairs if lib.log_path(lg, s).exists()])
    frame = lib.venue_moves(lib.road_frame(games, cap, lib.win_records(logs)), cap, pl.read_csv(VENUES))
    star = pl.read_csv(lib.DATA / "star_games.csv", schema_overrides={"gameId": pl.Utf8})
    in_star = pl.lit(False)
    for lg, seasons in lib.STAR_SEASONS.items():
        in_star = in_star | ((pl.col("league") == lg) & pl.col("season").is_in(list(seasons)))
    frame = frame.filter(in_star)
    out = frame.join(star, on="gameId")
    hourless = out["localHour"].null_count()
    out = out.filter(pl.col("localHour").is_not_null()).join(lib.home_games_left(games), on="gameId")
    print(f"local start hour: {hourless} games in the star sample have none and leave")
    loss = 1 - out.height / frame.height
    print(f"star sample: {out.height} of {frame.height} part 2 games in the star seasons ({loss:.2%} lost)")
    if loss > LOSS_MAX:
        raise SystemExit(f"star sample loses {loss:.2%} of the part 2 games (limit {LOSS_MAX:.0%}): stop and ask")
    return out.with_columns((pl.col("homeTeamId") * 10000 + pl.col("season")).alias("homeTeamSeason"),
                            (pl.col("roadTeamId") * 10000 + pl.col("season")).alias("roadTeamSeason"),
                            pl.col("gameDate").str.to_date().dt.month().cast(pl.Int64).alias("month"),
                            (pl.col("localHour") < lib.DAY_GAME_HOUR).cast(pl.Int64).alias("dayGame"),
                            (pl.col("homeGamesLeft") == 0).cast(pl.Int64).alias("lastHome"),
                            (pl.col("homeGamesLeft") <= 2).cast(pl.Int64).alias("last3"))


def clusters(d: pl.DataFrame) -> list[str]:
    return [f"{t}-{s}" for t, s in zip(d["homeTeamId"].to_list(), d["season"].to_list())]


def nba_seasons(frame: pl.DataFrame) -> list[int]:
    """Seasons of model 1: SHARE_TEAMS_MIN or more home teams with a share."""
    d = frame.filter((pl.col("league") == "nba") & pl.col("share").is_not_null())
    t = d.group_by("season").agg(pl.col("homeTeamId").n_unique().alias("n"))
    return sorted(t.filter(pl.col("n") >= lib.SHARE_TEAMS_MIN)["season"].to_list())


def drop_censored(d: pl.DataFrame) -> tuple[pl.DataFrame, int, int]:
    """Drop home team-seasons, then road team-seasons, with every game
    censored, until neither has one. Returns the frame and both counts."""
    nh = nr = 0
    while True:
        h = d.group_by("homeTeamSeason").agg(pl.col("censored").all().alias("a")).filter("a")["homeTeamSeason"]
        d = d.filter(~pl.col("homeTeamSeason").is_in(h.implode()))
        r = d.group_by("roadTeamSeason").agg(pl.col("censored").all().alias("a")).filter("a")["roadTeamSeason"]
        d = d.filter(~pl.col("roadTeamSeason").is_in(r.implode()))
        nh, nr = nh + h.len(), nr + r.len()
        if h.len() == 0 and r.len() == 0:
            return d, nh, nr


def design(d: pl.DataFrame, covars: list[str], month: bool, trend: bool = False) -> tuple[np.ndarray, list[str]]:
    """Intercept, covars, month dummies (if month), home team-season
    dummies, road team-season dummies with one base level per season
    (lib.nested_dummies), and (if trend) one time slope per home
    team-season (lib.team_trend). A trend design must be full rank."""
    X, names = lib.dummy_design(d, covars, (["month"] if month else []) + ["homeTeamSeason"])
    R, rnames = lib.nested_dummies(d, "roadTeamSeason", "season")
    X, names = np.column_stack([X, R]), names + rnames
    if trend:
        T, tnames = lib.team_trend(d, "homeTeamSeason")
        X, names = np.column_stack([X, T]), names + tnames
        if np.linalg.matrix_rank(X) < X.shape[1]:
            raise SystemExit(f"trend design rank {np.linalg.matrix_rank(X)} of {X.shape[1]} columns")
    return X, names


def effect_rows(league, model, scale, names, b, cov, m, extra) -> list[dict]:
    rows = []
    def add(term, est, se, events):  # noqa: E306
        v = [est, est - lib.Z95 * se, est + lib.Z95 * se]
        if scale == "percent":
            v = [100 * (math.exp(x) - 1) for x in v]
        rows.append({"league": league, "model": model, "term": term, "scale": scale, "estimate": v[0], "se": se,
                     "lo": v[1], "hi": v[2], "events": events, **extra})
    for term in OUT_TERMS + STAR_TERMS + [t for t in CAL_TERMS if t in names]:
        j = names.index(term)
        add(term, float(b[j]), math.sqrt(cov[j, j]), int(m[term].sum()))
    for term, k, s in CONTRASTS:
        i, j = names.index(k), names.index(s)
        add(term, float(b[i] - b[j]), math.sqrt(cov[i, i] + cov[j, j] - 2 * cov[i, j]), None)
    return rows


def star_absence(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    d = frame.filter((pl.col("league") == "nba") & pl.col("share").is_not_null()
                     & pl.col("season").is_in(nba_seasons(frame)))
    m, nh, nr = drop_censored(d)
    w = frame.filter(pl.col("league") == "wnba")
    rows = []
    for tag, month, cal, trend in VARIANTS:
        covars = OUT_TERMS + STAR_TERMS + BASE + (CAL_TERMS if cal else [])
        # The trend variant is WNBA only: in 7 NBA home team-seasons every
        # game before a date is uncensored and every game after it censored
        # (or the reverse), so a team-season slope has no finite Tobit
        # maximum (tobit_fit stops at 200 steps; checked November 26, 2026).
        if not trend:
            X, names = design(m, covars, month, trend)
            fit = lib.tobit_fit(np.minimum(m["share"].to_numpy(), 1.0), m["censored"].to_numpy(), X, clusters(m))
            extra = {"n": fit["n"], "censored": fit["censored"], "clusters": len(set(clusters(m))),
                     "dropped": f"{nh} home and {nr} road team-seasons with every game censored"}
            rows += effect_rows("nba", "tobit_share" + tag, "share", names, fit["b"], fit["cov"], m, extra)
        X, names = design(w, covars + ["otherVenue"], month, trend)
        fit = lib.ols_fit(np.log(w["attendance"].to_numpy().astype(float)), X, clusters(w))
        extra = {"n": fit["n"], "censored": None, "clusters": len(set(clusters(w))), "dropped": ""}
        rows += effect_rows("wnba", "ols_log_attendance" + tag, "percent", names, fit["b"], fit["cov"], w, extra)
    return pl.DataFrame(rows, schema=EFFECT_SCHEMA), sellout(m)


def sellout(m: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for side in ("home", "road"):
        k, s = pl.col(f"{side}OutKnown"), pl.col(f"{side}OutSurprise")
        g = m.with_columns(pl.when(k > 0).then(pl.lit("known")).when(s > 0).then(pl.lit("surprise"))
                           .otherwise(pl.lit("none")).alias("group"))
        for grp in ("none", "known", "surprise"):
            x = g.filter(pl.col("group") == grp)
            n, c = x.height, int(x["censored"].sum())
            lo, hi = lib.wilson(c, n)
            rows.append({"side": side, "group": grp, "games": n, "sellouts": c, "share": c / n, "lo": lo, "hi": hi})
    return pl.DataFrame(rows, schema=SELLOUT_SCHEMA)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    frame = load()
    eff, sell = star_absence(frame)
    bad = 0
    for name, t in {"star_absence": eff, "star_sellout": sell}.items():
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
    print("star absence: ok" if not bad else f"star absence: {bad} tables differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
