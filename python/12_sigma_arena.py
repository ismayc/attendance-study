"""The arena-boom test of the NBA sigma drop (decision 19 in
docs/design.md): did sigma fall more for the teams that moved into a new
arena in 1994-99 than for the teams that stayed in one arena throughout?

Sample: the NBA share sample of part 1 (06_win_model.share_sample), repeat
tier only, seasons 1989-93 (pre) and 2000-04 (post), the movers and
stayers of lib.arena_groups. Model: lib.tobit_het_fit, the era model's
mean equation (lib.design_matrix) with a home franchise effect per
window (model franchise_window; the sensitivity model franchise has one
over both windows) and log sigma = intercept + post + mover
+ mover x post, on two scales: share of capacity (censored at 1) and
attendance in thousands (censored at the block capacity). Franchise
units with every game censored leave. Clusters: home team-season. Writes:

  output/sigma_arena.csv        per model and scale: the four cell sigmas (delta
                                method 95% intervals on log sigma), the
                                ratios exp(g) for post, mover, and mover x
                                post (the test), and the record effects;
                                moversPost counts the movers with games in
                                the post window (the mover post sigma
                                rests on these teams only)
  output/sigma_arena_teams.csv  per team: group, games and mean block
                                capacity in each window, share of games
                                censored

R/sigma_arena.R writes the same tables to data/*_r.csv for
03_reconcile.py.

    python -I python/12_sigma_arena.py [--check]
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

w6 = importlib.import_module("06_win_model")
OPENINGS = lib.ROOT / "reference" / "arena_openings.csv"
CELLS = [("stayer", "pre"), ("stayer", "post"), ("mover", "pre"), ("mover", "post")]
RATIOS = [("post", 1), ("mover", 2), ("moverPost", 3)]
SCHEMA = {"model": pl.Utf8, "scale": pl.Utf8, "term": pl.Utf8, "estimate": pl.Float64, "se": pl.Float64, "lo": pl.Float64,
          "hi": pl.Float64, "n": pl.Int64, "censored": pl.Int64, "clusters": pl.Int64, "movers": pl.Int64,
          "stayers": pl.Int64, "moversPost": pl.Int64, "droppedTeams": pl.Utf8}


def window(season: pl.Expr) -> pl.Expr:
    return (pl.when(season.is_between(*lib.SIGMA_PRE)).then(pl.lit("pre"))
            .when(season.is_between(*lib.SIGMA_POST)).then(pl.lit("post")))


def presence() -> pl.DataFrame:
    lo, hi = lib.SIGMA_PRE[0], lib.SIGMA_POST[1]
    logs = pl.concat([lib.read_log("nba", s) for s in range(lo, hi + 1) if lib.log_path("nba", s).exists()])
    return (logs.select(pl.col("GAME_ID").map_elements(lib.season_from_game_id, return_dtype=pl.Int64).alias("season"),
                        pl.col("TEAM_ID").cast(pl.Int64).alias("teamId"))
            .unique().with_columns(pl.lit("nba").alias("league")))


def sample(frame: pl.DataFrame, groups: pl.DataFrame) -> pl.DataFrame:
    d = (w6.share_sample(frame, "nba").filter(pl.col("tier") == "repeat")
         .with_columns(window(pl.col("season")).alias("window"))
         .filter(pl.col("window").is_not_null())
         .join(groups.rename({"teamId": "homeTeamId"}), on="homeTeamId"))
    return d.sort("gameId")


def design(m: pl.DataFrame, model: str) -> tuple[np.ndarray, list[str]]:
    """The era model's design. franchise_window: its team dummies become
    franchise-window dummies less one base per window, because each
    window's franchise dummies sum to the same indicator as its season
    dummies (R stopped on the singular matrix; numpy did not, November 25,
    2026). A rank check follows in fit_scale."""
    X, names = lib.design_matrix(m)
    if model == "franchise":
        return X, names
    keep = [j for j, n in enumerate(names) if not n.startswith("team_")]
    U, unames = lib.nested_dummies(m, "unit", "window")
    return np.column_stack([X[:, keep], U]), [names[j] for j in keep] + unames


def fit_scale(m: pl.DataFrame, model: str, scale: str, dropped: list[str]) -> list[dict]:
    X, names = design(m, model)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise SystemExit(f"{model}: design rank {np.linalg.matrix_rank(X)} of {X.shape[1]} columns")
    post = (m["window"] == "post").to_numpy().astype(float)
    mover = (m["group"] == "mover").to_numpy().astype(float)
    Z = np.column_stack([np.ones(m.height), post, mover, mover * post])
    cens = m["censored"].to_numpy()
    if scale == "share":
        y, c = np.minimum(m["share"].to_numpy(), 1.0), 1.0
    else:
        capk = m["capacity"].to_numpy().astype(float) / 1000
        y, c = np.minimum(m["attendance"].to_numpy().astype(float) / 1000, capk), capk
    cl = w6.clusters(m)
    fit = lib.tobit_het_fit(y, cens, X, Z, cl, c)
    p = X.shape[1]
    extra = {"n": fit["n"], "censored": fit["censored"], "clusters": len(set(cl)),
             "movers": m.filter(pl.col("group") == "mover")["homeTeamId"].n_unique(),
             "stayers": m.filter(pl.col("group") == "stayer")["homeTeamId"].n_unique(),
             "moversPost": m.filter((pl.col("group") == "mover") & (pl.col("window") == "post"))["homeTeamId"].n_unique(),
             "droppedTeams": " ".join(dropped)}
    rows = []
    for grp, win in CELLS:
        z = np.array([1.0, win == "post", grp == "mover", grp == "mover" and win == "post"], dtype=float)
        lg = float(z @ fit["g"])
        se = math.sqrt(float(z @ fit["cov"][p:, p:] @ z))
        rows.append({"model": model, "scale": scale, "term": f"sigma_{grp}_{win}", "estimate": math.exp(lg), "se": se,
                     "lo": math.exp(lg - lib.Z95 * se), "hi": math.exp(lg + lib.Z95 * se), **extra})
    for term, j in RATIOS:
        g, se = float(fit["g"][j]), math.sqrt(float(fit["cov"][p + j, p + j]))
        rows.append({"model": model, "scale": scale, "term": f"ratio_{term}", "estimate": math.exp(g), "se": se,
                     "lo": math.exp(g - lib.Z95 * se), "hi": math.exp(g + lib.Z95 * se), **extra})
    for term in ("winPctToDate", "lastWinPct"):
        j = names.index(term)
        est, se = lib.WIN_STEP * float(fit["b"][j]), lib.WIN_STEP * math.sqrt(float(fit["cov"][j, j]))
        rows.append({"model": model, "scale": scale, "term": term, "estimate": est, "se": se, "lo": est - lib.Z95 * se,
                     "hi": est + lib.Z95 * se, **extra})
    return rows


def teams(d: pl.DataFrame) -> pl.DataFrame:
    out = (d.group_by("homeTeamId", "group", "window")
           .agg(pl.len().alias("games"), pl.col("capacity").mean().alias("capacity"),
                pl.col("censored").mean().alias("censoredShare"))
           .pivot(on="window", index=["homeTeamId", "group"], values=["games", "capacity", "censoredShare"]))
    cols = ["homeTeamId", "group"] + [f"{v}_{w}" for v in ("games", "capacity", "censoredShare") for w in ("pre", "post")]
    for c in cols:
        if c not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    return out.select(cols).with_columns(pl.col("^games_.*$").cast(pl.Int64)).sort("group", "homeTeamId")


def tables() -> dict[str, pl.DataFrame]:
    groups = lib.arena_groups(pl.read_csv(OPENINGS), presence())
    d = sample(w6.load(), groups)
    rows = []
    # Main model: a franchise effect per window (as the era model, fit one
    # era at a time); sensitivity: one franchise effect over both windows
    # (decision 19 as first written; Chester's choice, November 25, 2026).
    for model, split in (("franchise_window", True), ("franchise", False)):
        unit = (pl.col("homeTeamId") * 10 + (pl.col("window") == "post").cast(pl.Int64)) if split else pl.col("homeTeamId")
        u = d.with_columns(unit.alias("unit"))
        allc = u.group_by("unit").agg(pl.col("censored").all().alias("a")).filter("a")["unit"]
        m = u.filter(~pl.col("unit").is_in(allc.implode()))
        label = (lambda x: f"{x // 10}-{'post' if x % 10 else 'pre'}") if split else str
        dropped = [label(x) for x in sorted(allc.to_list())]
        rows += fit_scale(m, model, "share", dropped) + fit_scale(m, model, "attendance", dropped)
    return {"sigma_arena": pl.DataFrame(rows, schema=SCHEMA), "sigma_arena_teams": teams(d)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = tables()
    bad = 0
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
    print("sigma arena: ok" if not bad else f"sigma arena: {bad} tables differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
