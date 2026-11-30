"""Part 1: does winning fill the arena? (decision 14 in docs/design.md)

Builds the local model table data/model_games.csv (one row per home game,
lib.model_frame) and writes three committed tables:

  output/win_model.csv      per league and model, the effect of +10 points
                            of win percentage this season (record before
                            the game) and last season, the Friday,
                            Saturday, and Sunday effects, and sigma, each
                            with a cluster-robust 95% interval
  output/win_curve.csv      model 1: predicted sellout probability and
                            expected share of capacity over win percentage
                            .20 to .80, with delta-method 95% intervals
  output/sellout_by_win.csv the sellout share by win-percentage bin, with
                            Wilson 95% intervals (the report CLAUDE.md
                            requires beside a censored model)
  output/win_model_era.csv  model 1 for the NBA fitted separately in each
                            of lib.NBA_ERAS (decision 15), plus each later
                            era minus the first for the two win terms and
                            for winPerSigma
  output/win_model_kept.csv decision 20: model 3, a Tobit on log
                            attendance censored at log capacity, on the
                            model 1 games (tobit_log_est), with the bound
                            blocks kept (tobit_log_all), and with bound
                            games at their block maximum censored
                            (tobit_log_all_maxcens), NBA eras for est and
                            all, era differences in log points; and
                            tobit_share_flagcens, model 1 with flagged
                            sellouts censored at their own share
  output/win_model_phase.csv decision 21: the two win terms and last minus
                            this per third of the season (early, middle,
                            late), late minus early for each, the phase
                            main effects, and games per phase; model 1
                            for both leagues and model 2 for the WNBA

Each model also has a lastMinusThis row (last season's effect minus this
season's, per +10 points, from the full covariance: the test behind any
claim that one record matters more than the other) and, for the Tobit, a
winPerSigma row (this season's effect per +10 points divided by sigma,
delta method). Model "tobit_share_franchise_se" is model 1 for the NBA with
the same estimates and standard errors clustered by franchise instead of
team-season (demand shocks that carry over between seasons; the review of
November 28, 2026).

Model 1 ("tobit_share"): share of capacity, censored at 1, team and season
fixed effects, NBA and WNBA separately, league-seasons with
SHARE_TEAMS_MIN or more teams with a capacity estimate. A team whose every
game is censored has no finite fixed effect; it leaves model 1 and is
named in droppedTeams.
Model 2 ("ols_log_attendance"): log attendance, WNBA only, every season.

Units: tobit terms are in share of capacity (win terms per +10 points);
ols terms are percent change in attendance; se is on the model's own
linear scale (share, or log points). R/win_model.R writes the same tables
to data/*_r.csv for 03_reconcile.py.

    python -I python/06_win_model.py [--check]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

REPORT = ["winPctToDate", "lastWinPct", "fri", "sat", "sun"]
GRID = [round(0.2 + 0.05 * i, 2) for i in range(13)]


def load() -> pl.DataFrame:
    games = pl.read_csv(lib.DATA / "games.csv", infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
    cap = pl.read_csv(lib.OUT / "capacity.csv")
    pairs = sorted({(lg, s + d) for lg, s in games.select("league", "season").unique().iter_rows() for d in (-1, 0)})
    logs = pl.concat([lib.read_log(lg, s) for lg, s in pairs if lib.log_path(lg, s).exists()])
    return lib.model_frame(games, cap, lib.win_records(logs))


def share_sample(frame: pl.DataFrame, league: str) -> pl.DataFrame:
    d = frame.filter((pl.col("league") == league) & pl.col("share").is_not_null())
    teams = d.group_by("season").agg(pl.col("homeTeamId").n_unique().alias("teams"))
    keep = teams.filter(pl.col("teams") >= lib.SHARE_TEAMS_MIN)["season"].implode()
    return d.filter(pl.col("season").is_in(keep))


def clusters(d: pl.DataFrame) -> list[str]:
    return [f"{t}-{s}" for t, s in zip(d["homeTeamId"].to_list(), d["season"].to_list())]


def term_rows(league, model, names, b, cov, scale, extra) -> list[dict]:
    rows = []
    for term in REPORT:
        j = names.index(term)
        k = lib.WIN_STEP if term.startswith(("win", "last")) else 1.0
        est, se = k * b[j], k * math.sqrt(cov[j, j])
        lo, hi = est - lib.Z95 * se, est + lib.Z95 * se
        if scale == "percent":
            est, lo, hi = (100 * (math.exp(v) - 1) for v in (est, lo, hi))
        rows.append({"league": league, "model": model, "term": term, "scale": scale,
                     "estimate": est, "se": se, "lo": lo, "hi": hi, **extra})
    # Last season minus this season, per +10 points, with the covariance.
    a = np.zeros(cov.shape[0])
    a[names.index("lastWinPct")] = lib.WIN_STEP
    a[names.index("winPctToDate")] = -lib.WIN_STEP
    est, se = float(a[:len(b)] @ b), math.sqrt(float(a @ cov @ a))
    lo, hi = est - lib.Z95 * se, est + lib.Z95 * se
    if scale == "percent":
        est, lo, hi = (100 * (math.exp(v) - 1) for v in (est, lo, hi))
    rows.append({"league": league, "model": model, "term": "lastMinusThis", "scale": scale,
                 "estimate": est, "se": se, "lo": lo, "hi": hi, **extra})
    return rows


def fit_tobit(d: pl.DataFrame, league: str, model: str = "tobit_share", by_franchise: bool = False):
    allc = d.group_by("homeTeamId").agg(pl.col("censored").all().alias("all")).filter("all")["homeTeamId"]
    dropped = sorted(allc.to_list())
    m = d.filter(~pl.col("homeTeamId").is_in(dropped))
    X, names = lib.design_matrix(m)
    y = np.minimum(m["share"].to_numpy(), 1.0)
    cens = m["censored"].to_numpy()
    cl = [str(t) for t in m["homeTeamId"].to_list()] if by_franchise else clusters(m)
    fit = lib.tobit_fit(y, cens, X, cl)
    extra = {"n": fit["n"], "censored": fit["censored"], "clusters": len(set(cl)),
             "droppedTeams": " ".join(str(t) for t in dropped)}
    rows = term_rows(league, model, names, fit["b"], fit["cov"], "share", extra)
    p = len(names)
    se_s = math.sqrt(fit["cov"][p, p])
    rows.append({"league": league, "model": model, "term": "sigma", "scale": "share",
                 "estimate": fit["s"], "se": se_s, "lo": fit["s"] - lib.Z95 * se_s,
                 "hi": fit["s"] + lib.Z95 * se_s, **extra})
    # This season's effect per +10 points as a share of sigma (delta method).
    j = names.index("winPctToDate")
    r = lib.WIN_STEP * fit["b"][j] / fit["s"]
    gr = np.zeros(p + 1)
    gr[j], gr[p] = lib.WIN_STEP / fit["s"], -lib.WIN_STEP * fit["b"][j] / fit["s"] ** 2
    se_r = math.sqrt(float(gr @ fit["cov"] @ gr))
    rows.append({"league": league, "model": model, "term": "winPerSigma", "scale": "ratio",
                 "estimate": float(r), "se": se_r, "lo": float(r) - lib.Z95 * se_r,
                 "hi": float(r) + lib.Z95 * se_r, **extra})
    # Curve: other columns at their sample means, last season .500.
    xbar = X.mean(axis=0)
    xbar[names.index("lastWinPct")] = 0.5
    curve = []
    for w in GRID:
        x = xbar.copy()
        x[names.index("winPctToDate")] = w
        mu, s = float(x @ fit["b"]), fit["s"]
        q = (mu - 1) / s
        d_ = (1 - mu) / s
        ps = float(special.ndtr(q))
        es = mu * special.ndtr(d_) - s * stats.norm.pdf(d_) + (1 - special.ndtr(d_))
        gp = np.append(stats.norm.pdf(q) * x / s, -stats.norm.pdf(q) * (mu - 1) / s ** 2)
        ge = np.append(special.ndtr(d_) * x, -stats.norm.pdf(d_))
        sp, se_ = math.sqrt(gp @ fit["cov"] @ gp), math.sqrt(ge @ fit["cov"] @ ge)
        curve.append({"league": league, "winPct": w, "pSellout": ps, "pLo": ps - lib.Z95 * sp,
                      "pHi": ps + lib.Z95 * sp, "expShare": float(es), "eLo": float(es) - lib.Z95 * se_,
                      "eHi": float(es) + lib.Z95 * se_})
    return rows, curve


def fit_ols(d: pl.DataFrame, league: str) -> list[dict]:
    X, names = lib.design_matrix(d)
    fit = lib.ols_fit(np.log(d["attendance"].to_numpy().astype(float)), X, clusters(d))
    extra = {"n": fit["n"], "censored": None, "clusters": len(set(clusters(d))), "droppedTeams": ""}
    return term_rows(league, "ols_log_attendance", names, fit["b"], fit["cov"], "percent", extra)


def bins(d: pl.DataFrame, league: str) -> list[dict]:
    rows = []
    for lo, hi, label in lib.WIN_BINS:
        b = d.filter((pl.col("winPctToDate") >= lo) & (pl.col("winPctToDate") < hi))
        n, k = b.height, int(b["censored"].sum())
        wl, wh = lib.wilson(k, n) if n else (None, None)
        rows.append({"league": league, "bin": label, "games": n, "sellouts": k,
                     "selloutShare": k / n if n else None, "lo": wl, "hi": wh})
    return rows


ERA_TERMS = ["winPctToDate", "lastWinPct", "winPerSigma"]
ERA_COLS = ["league", "era", "term", "estimate", "se", "lo", "hi", "n", "censored", "clusters", "droppedTeams"]


def eras(d: pl.DataFrame) -> list[dict]:
    """Model 1 on the NBA share sample, one fit per era, then each later era
    minus the first for ERA_TERMS (lib.diff_interval: the eras share no
    team-season cluster)."""
    rows = []
    for lo, hi in lib.NBA_ERAS:
        r, _ = fit_tobit(d.filter(pl.col("season").is_between(lo, hi)), "nba")
        rows += [{**{c: x[c] for c in ERA_COLS if c != "era"}, "era": f"{lo}-{hi}"} for x in r]
    get = {(r["era"], r["term"]): r for r in rows}
    first = f"{lib.NBA_ERAS[0][0]}-{lib.NBA_ERAS[0][1]}"
    for lo, hi in lib.NBA_ERAS[1:]:
        label = f"{lo}-{hi}"
        for term in ERA_TERMS:
            a, b = get[(first, term)], get[(label, term)]
            est, se, l, h = lib.diff_interval(a["estimate"], a["se"], b["estimate"], b["se"])
            rows.append({"league": "nba", "era": f"{label} minus {first}", "term": term, "estimate": est,
                         "se": se, "lo": l, "hi": h, "n": None, "censored": None, "clusters": None,
                         "droppedTeams": ""})
    return rows


KEPT_COLS = ["league", "model", "era", "term", "scale", "estimate", "se", "lo", "hi", "n", "censored",
             "clusters", "droppedTeams"]
KEPT_SCHEMA = {"league": pl.Utf8, "model": pl.Utf8, "era": pl.Utf8, "term": pl.Utf8, "scale": pl.Utf8,
               "estimate": pl.Float64, "se": pl.Float64, "lo": pl.Float64, "hi": pl.Float64, "n": pl.Int64,
               "censored": pl.Int64, "clusters": pl.Int64, "droppedTeams": pl.Utf8}


def fit_censored(d: pl.DataFrame, league: str, model: str, era: str, outcome, scale: str) -> list[dict]:
    """Decision 20: a Tobit with a per-game censoring point from outcome
    (lib.log_outcome or lib.flag_outcome), the model 1 design, team-season
    clusters. A team with every game censored leaves, as in model 1."""
    _, cens, _ = outcome(d)
    allc = (d.with_columns(pl.Series("_c", cens)).group_by("homeTeamId").agg(pl.col("_c").all().alias("all"))
            .filter("all")["homeTeamId"])
    dropped = sorted(allc.to_list())
    m = d.filter(~pl.col("homeTeamId").is_in(dropped))
    y, cens, c = outcome(m)
    X, names = lib.design_matrix(m)
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        raise SystemExit(f"{model} {league} {era}: design rank {rank} of {X.shape[1]} columns")
    cl = clusters(m)
    fit = lib.tobit_fit(y, cens, X, cl, c=c)
    extra = {"n": fit["n"], "censored": fit["censored"], "clusters": len(set(cl)),
             "droppedTeams": " ".join(str(t) for t in dropped)}
    rows = term_rows(league, model, names, fit["b"], fit["cov"], scale, extra)
    p = len(names)
    se_s = math.sqrt(fit["cov"][p, p])
    rows.append({"league": league, "model": model, "term": "sigma", "scale": "log" if scale == "percent" else scale,
                 "estimate": fit["s"], "se": se_s, "lo": fit["s"] - lib.Z95 * se_s,
                 "hi": fit["s"] + lib.Z95 * se_s, **extra})
    # Keep the linear-scale win terms for the era differences.
    for term in ("winPctToDate", "lastWinPct"):
        j = names.index(term)
        rows.append({"league": league, "model": model, "term": f"{term}Linear", "scale": "linear",
                     "estimate": lib.WIN_STEP * fit["b"][j], "se": lib.WIN_STEP * math.sqrt(fit["cov"][j, j]),
                     "lo": lib.WIN_STEP * (fit["b"][j] - lib.Z95 * math.sqrt(fit["cov"][j, j])),
                     "hi": lib.WIN_STEP * (fit["b"][j] + lib.Z95 * math.sqrt(fit["cov"][j, j])), **extra})
    return [{**r, "era": era} for r in rows]


def kept(frame: pl.DataFrame) -> list[dict]:
    """Decision 20. Model 3, log attendance censored at log capacity:
    tobit_log_est (the model 1 games), tobit_log_all (bound blocks kept),
    tobit_log_all_maxcens (bound games at their block maximum censored),
    NBA by era for est and all; and tobit_share_flagcens (model 1 with
    flagged sellouts censored), NBA full and its last era."""
    rows = []
    log_ = lib.log_outcome
    for lg in lib.LEAGUES:
        est, every = share_sample(frame, lg), frame.filter(pl.col("league") == lg)
        # The bound-block games model 1 leaves out: games (n), games at
        # their block maximum (censored), and team-seasons (clusters).
        b = every.filter(pl.col("tier") == "bound")
        rows.append({"league": lg, "model": "bound_blocks", "era": "all", "term": "count", "scale": "count",
                     "estimate": None, "se": None, "lo": None, "hi": None, "n": b.height,
                     "censored": int((b["attendance"] >= b["capacity"]).sum()),
                     "clusters": b.select("season", "homeTeamId").unique().height, "droppedTeams": ""})
        rows += fit_censored(est, lg, "tobit_log_est", "all", log_, "percent")
        rows += fit_censored(every, lg, "tobit_log_all", "all", log_, "percent")
        rows += fit_censored(every, lg, "tobit_log_all_maxcens", "all",
                             lambda f: lib.log_outcome(f, max_censored=True), "percent")
    nba_est, nba_all = share_sample(frame, "nba"), frame.filter(pl.col("league") == "nba")
    for lo, hi in lib.NBA_ERAS:
        era = f"{lo}-{hi}"
        rows += fit_censored(nba_est.filter(pl.col("season").is_between(lo, hi)), "nba", "tobit_log_est", era,
                             log_, "percent")
        rows += fit_censored(nba_all.filter(pl.col("season").is_between(lo, hi)), "nba", "tobit_log_all", era,
                             log_, "percent")
    rows += fit_censored(nba_est, "nba", "tobit_share_flagcens", "all", lib.flag_outcome, "share")
    lo, hi = lib.NBA_ERAS[-1]
    rows += fit_censored(nba_est.filter(pl.col("season").is_between(lo, hi)), "nba", "tobit_share_flagcens",
                         f"{lo}-{hi}", lib.flag_outcome, "share")
    # Each later era minus the first, on the linear (log) scale, in log points.
    get = {(r["model"], r["era"], r["term"]): r for r in rows}
    first = f"{lib.NBA_ERAS[0][0]}-{lib.NBA_ERAS[0][1]}"
    for model in ("tobit_log_est", "tobit_log_all"):
        for lo, hi in lib.NBA_ERAS[1:]:
            label = f"{lo}-{hi}"
            for term in ("winPctToDate", "lastWinPct"):
                a, b = get[(model, first, f"{term}Linear")], get[(model, label, f"{term}Linear")]
                est, se, l, h = lib.diff_interval(a["estimate"], a["se"], b["estimate"], b["se"])
                rows.append({"league": "nba", "model": model, "era": f"{label} minus {first}",
                             "term": term, "scale": "logPoints", "estimate": 100 * est, "se": 100 * se,
                             "lo": 100 * l, "hi": 100 * h, "n": None, "censored": None, "clusters": None,
                             "droppedTeams": ""})
    return rows


PHASE_COLS = ["league", "model", "phase", "term", "scale", "estimate", "se", "lo", "hi", "n", "censored",
              "clusters", "droppedTeams"]
PHASE_SCHEMA = {"league": pl.Utf8, "model": pl.Utf8, "phase": pl.Utf8, "term": pl.Utf8, "scale": pl.Utf8,
                "estimate": pl.Float64, "se": pl.Float64, "lo": pl.Float64, "hi": pl.Float64, "n": pl.Int64,
                "censored": pl.Int64, "clusters": pl.Int64, "droppedTeams": pl.Utf8}


def combo(a: np.ndarray, b: np.ndarray, cov: np.ndarray, scale: str) -> tuple[float, float, float, float]:
    """A linear combination a'b with its se from the full covariance (a is
    padded to the covariance size); percent scale reports 100 (exp - 1)."""
    est, se = float(a[:len(b)] @ b), math.sqrt(float(a @ cov @ a))
    lo, hi = est - lib.Z95 * se, est + lib.Z95 * se
    if scale == "percent":
        est, lo, hi = (100 * (math.exp(v) - 1) for v in (est, lo, hi))
    return est, se, lo, hi


def fit_phase(d: pl.DataFrame, league: str, model: str) -> list[dict]:
    """Decision 21: model 1 (tobit_share) or model 2 (ols_log_attendance)
    with lib.phase_design. A team with every game censored leaves model 1,
    as in fit_tobit."""
    if model == "tobit_share":
        allc = d.group_by("homeTeamId").agg(pl.col("censored").all().alias("all")).filter("all")["homeTeamId"]
        dropped = sorted(allc.to_list())
    else:
        dropped = []
    m = d.filter(~pl.col("homeTeamId").is_in(dropped))
    X, names = lib.phase_design(m)
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        raise SystemExit(f"phase {model} {league}: design rank {rank} of {X.shape[1]} columns")
    cl = clusters(m)
    if model == "tobit_share":
        fit = lib.tobit_fit(np.minimum(m["share"].to_numpy(), 1.0), m["censored"].to_numpy(), X, cl)
        scale, ncens = "share", fit["censored"]
    else:
        fit = lib.ols_fit(np.log(m["attendance"].to_numpy().astype(float)), X, cl)
        scale, ncens = "percent", None
    extra = {"n": fit["n"], "censored": ncens, "clusters": len(set(cl)),
             "droppedTeams": " ".join(str(t) for t in dropped)}
    size = fit["cov"].shape[0]
    ph = lib.phase_index(m["priorGames"].to_numpy(), m["seasonGames"].to_numpy())

    def vec(term: str, phase: str) -> np.ndarray:
        a = np.zeros(size)
        if term == "lastMinusThis":
            a[names.index(f"lastWinPct_{phase}")] = lib.WIN_STEP
            a[names.index(f"winPctToDate_{phase}")] = -lib.WIN_STEP
        else:
            a[names.index(f"{term}_{phase}")] = lib.WIN_STEP
        return a

    def row(phase: str, term: str, a: np.ndarray) -> dict:
        est, se, lo, hi = combo(a, fit["b"], fit["cov"], scale)
        return {"league": league, "model": model, "phase": phase, "term": term, "scale": scale,
                "estimate": est, "se": se, "lo": lo, "hi": hi, **extra}

    rows = []
    for k, phase in enumerate(lib.PHASES):
        sel = ph == k
        rows.append({"league": league, "model": model, "phase": phase, "term": "games", "scale": "count",
                     "estimate": None, "se": None, "lo": None, "hi": None, "n": int(sel.sum()),
                     "censored": int(m["censored"].to_numpy()[sel].sum()) if model == "tobit_share" else None,
                     "clusters": len(set(c for c, s_ in zip(cl, sel) if s_)), "droppedTeams": ""})
        for term in ("winPctToDate", "lastWinPct", "lastMinusThis"):
            rows.append(row(phase, term, vec(term, phase)))
        if k:
            a = np.zeros(size)
            a[names.index(f"phase_{phase}")] = 1.0
            rows.append(row(phase, "phaseShift", a))
    for term in ("winPctToDate", "lastWinPct", "lastMinusThis"):
        rows.append(row("late minus early", term, vec(term, "late") - vec(term, "early")))
    return rows


def phases(frame: pl.DataFrame) -> list[dict]:
    """Decision 21: model 1 for both leagues, model 2 for the WNBA."""
    rows = []
    for lg in lib.LEAGUES:
        rows += fit_phase(share_sample(frame, lg), lg, "tobit_share")
    rows += fit_phase(frame.filter(pl.col("league") == "wnba"), "wnba", "ols_log_attendance")
    return rows


def tables() -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    frame = load()
    model, curve, sell = [], [], []
    for lg in lib.LEAGUES:
        d = share_sample(frame, lg)
        r, c = fit_tobit(d, lg)
        model += r
        curve += c
        sell += bins(d, lg)
        if lg == "nba":
            model += fit_tobit(d, lg, "tobit_share_franchise_se", by_franchise=True)[0]
    model += fit_ols(frame.filter(pl.col("league") == "wnba"), "wnba")
    ms = {"league": pl.Utf8, "model": pl.Utf8, "term": pl.Utf8, "scale": pl.Utf8, "estimate": pl.Float64,
          "se": pl.Float64, "lo": pl.Float64, "hi": pl.Float64, "n": pl.Int64, "censored": pl.Int64,
          "clusters": pl.Int64, "droppedTeams": pl.Utf8}
    out = {
        "win_model": pl.DataFrame(model, schema=ms),
        "win_curve": pl.DataFrame(curve).sort("league", "winPct"),
        "win_model_era": pl.DataFrame(eras(share_sample(frame, "nba")), schema={
            "league": pl.Utf8, "era": pl.Utf8, "term": pl.Utf8, "estimate": pl.Float64, "se": pl.Float64,
            "lo": pl.Float64, "hi": pl.Float64, "n": pl.Int64, "censored": pl.Int64, "clusters": pl.Int64,
            "droppedTeams": pl.Utf8}).select(ERA_COLS),
        "sellout_by_win": pl.DataFrame(sell, schema={"league": pl.Utf8, "bin": pl.Utf8, "games": pl.Int64,
                                                     "sellouts": pl.Int64, "selloutShare": pl.Float64,
                                                     "lo": pl.Float64, "hi": pl.Float64}),
        "win_model_kept": pl.DataFrame(kept(frame), schema=KEPT_SCHEMA).select(KEPT_COLS),
        "win_model_phase": pl.DataFrame(phases(frame), schema=PHASE_SCHEMA).select(PHASE_COLS),
    }
    return frame, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    frame, out = tables()
    bad = 0
    if not args.check:
        frame.write_csv(lib.DATA / "model_games.csv")
        print(f"model_games: {frame.height} rows written (local)")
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
    print("win model: ok" if not bad else f"win model: {bad} tables differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
