"""The WNBA known-home-star-absence check of November 26, 2026
(docs/findings/star-absence.md). A diagnostic, not part of the gate: it
writes nothing and prints the fits, the event table, and each team-season
with a season-ending home star absence (names from the local archive).

Why: the main WNBA model gives a known home star absence +4.6% attendance.
The checks here: the absence split into season-ending and not; a lead
term for the 3 home games before a season-ending absence starts; a time
slope per home team-season (lib.team_trend, the _team_trend row);
games-left dummies; final games x playoff team; non-star scorers ranked
11 to 30 as a placebo; the home team's demand moves; and leave one
team-season out.

    python -I scripts/wnba_absence_check.py   (about 2 minutes)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import lib  # noqa: E402

spec = importlib.util.spec_from_file_location("sa", ROOT / "python" / "09_star_absence.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

frame = sa.load()
w = frame.filter(pl.col("league") == "wnba")

# star rows (home, known) with a season-ending flag
games = pl.read_csv(lib.DATA / "games.csv", infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
pg = pl.read_csv(lib.DATA / "player_games.csv", schema_overrides={"gameId": pl.Utf8})
tg = lib.team_games(games, set(pg["gameId"].unique().to_list()))
tg = tg.filter(pl.col("league") == "wnba")
sr = lib.star_rows(pg.filter(pl.col("gameId").str.starts_with("1")), tg)
apps = pg.join(tg.select("gameId", "teamId", "season", "gameDate"), on=["gameId", "teamId"])
lastapp = apps.group_by("season", "personId").agg(pl.col("gameDate").max().alias("lastApp"))
hk = (sr.filter((pl.col("home") == 1) & pl.col("known"))
      .join(tg.filter(pl.col("home") == 1).select("gameId", "season", "gameDate"), on="gameId")
      .join(lastapp, on=["season", "personId"]))
hk = hk.with_columns((pl.col("gameDate") > pl.col("lastApp")).alias("ending"))
per = hk.group_by("gameId").agg(pl.col("ending").sum().alias("knownEnd"),
                                 (~pl.col("ending")).sum().alias("knownBack"))
w = w.join(per, on="gameId", how="left").with_columns(pl.col("knownEnd", "knownBack").fill_null(0).cast(pl.Int64))
assert (w["knownEnd"] + w["knownBack"] == w["homeOutKnown"]).all(), "split does not add up"
print("WNBA games", w.height, "| known home absences", int(w["homeOutKnown"].sum()),
      "ending", int(w["knownEnd"].sum()), "back", int(w["knownBack"].sum()))

# day within season, per team-season trend columns
w = w.with_columns(pl.col("gameDate").str.to_date().alias("d"))
w = w.with_columns(((pl.col("d") - pl.col("d").min().over("season")).dt.total_days() / 30.0).alias("t"))

# lead: the 3 home games just before a season-ending absence starts
first_end = (w.filter(pl.col("knownEnd") > 0).group_by("homeTeamSeason").agg(pl.col("d").min().alias("dEnd")))
w = w.join(first_end, on="homeTeamSeason", how="left").sort("homeTeamSeason", "d")
w = w.with_columns(pl.when(pl.col("d") < pl.col("dEnd")).then(1).otherwise(0).alias("_pre"))
w = w.with_columns((pl.col("_pre").cum_sum(reverse=True).over("homeTeamSeason")).alias("_k"))
w = w.with_columns(((pl.col("_pre") == 1) & (pl.col("_k") <= 3)).cast(pl.Int64).alias("lead3"))

covbase = sa.OUT_TERMS + sa.STAR_TERMS + sa.BASE + sa.CAL_TERMS + ["otherVenue"]


def fit(d, covars, trend=False, label=""):
    X, names = sa.design(d.drop("d", "t"), covars, True, trend)
    r = np.linalg.matrix_rank(X)
    f = lib.ols_fit(np.log(d["attendance"].to_numpy().astype(float)), X, sa.clusters(d))
    out = []
    for term in ["homeOutKnown", "knownEnd", "knownBack", "lead3", "homeOutSurprise"]:
        if term in names:
            j = names.index(term)
            b, se = f["b"][j], np.sqrt(f["cov"][j, j])
            pct = [100 * (np.exp(x) - 1) for x in (b, b - 1.96 * se, b + 1.96 * se)]
            out.append(f"{term} {pct[0]:+.2f}% ({pct[1]:+.2f}, {pct[2]:+.2f})")
    print(f"{label:38s} rank {r}/{X.shape[1]} | " + " | ".join(out))


split = [c for c in covbase if c != "homeOutKnown"] + ["knownEnd", "knownBack"]
fit(w, covbase, label="M0 main (should be +4.57)")
fit(w, split, label="M1 split ending/back")
fit(w, split + ["lead3"], label="M2 split + lead3")
fit(w, covbase, trend=True, label="M3 main + team-season trend")
fit(w, split, trend=True, label="M4 split + team-season trend")
fit(w, split + ["lead3"], trend=True, label="M5 split + lead3 + trend")

# raw event study: log attendance minus team-season mean, by home-game
# index relative to the first season-ending absent game
ev = w.filter(pl.col("dEnd").is_not_null()).with_columns(
    (np.log(pl.col("attendance")) - np.log(pl.col("attendance")).mean().over("homeTeamSeason")).alias("dev"))
ev = ev.with_columns(pl.int_range(pl.len()).over("homeTeamSeason").alias("i"))
idx0 = ev.filter(pl.col("d") == pl.col("dEnd")).select("homeTeamSeason", pl.col("i").alias("i0"))
ev = ev.join(idx0, on="homeTeamSeason").with_columns((pl.col("i") - pl.col("i0")).alias("rel"))
tab = (ev.with_columns(pl.col("rel").clip(-8, 8)).group_by("rel")
       .agg(pl.len().alias("n"), (100 * pl.col("dev").mean()).round(1).alias("devPct"))
       .sort("rel"))
pl.Config.set_tbl_rows(60)
print("team-seasons with a season-ending home absence:", ev["homeTeamSeason"].n_unique())
print(tab)

# same table for team-seasons with no season-ending absence, by home-game
# index from the end (for a baseline shape of the season)
noev = w.filter(pl.col("dEnd").is_null()).with_columns(
    (np.log(pl.col("attendance")) - np.log(pl.col("attendance")).mean().over("homeTeamSeason")).alias("dev"),
    (pl.int_range(pl.len()).over("homeTeamSeason") - pl.len().over("homeTeamSeason")).alias("fromEnd"))
print("baseline, other team-seasons, by home games from the end:")
print(noev.with_columns(pl.col("fromEnd").clip(-17, -1)).group_by("fromEnd")
      .agg(pl.len().alias("n"), (100 * pl.col("dev").mean()).round(1).alias("devPct")).sort("fromEnd"))
# where do season-ending absences fall: home games left
print(w.filter(pl.col("knownEnd") > 0).group_by(pl.col("homeGamesLeft").clip(0, 10)).agg(pl.len()).sort("homeGamesLeft"))
print(w.filter(pl.col("lead3") > 0).group_by(pl.col("homeGamesLeft").clip(0, 10)).agg(pl.len()).sort("homeGamesLeft"))
# games-left dummies in place of lastHome and last3
for k in range(10):
    w = w.with_columns((pl.col("homeGamesLeft") == k).cast(pl.Int64).alias(f"left{k}"))
left = [f"left{k}" for k in range(10)]
nocal = [c for c in split if c not in ("lastHome", "last3")]
fit(w, nocal + left, label="M6 split, games-left dummies 0-9")
fit(w, nocal + left + ["lead3"], label="M7 M6 + lead3")
fit(w, [c for c in covbase if c not in ("lastHome", "last3")] + left, label="M8 main, games-left dummies")
fit(w, [c for c in covbase if c not in ("lastHome", "last3")] + left, trend=True, label="M9 M8 + team-season trend")

# per team-season detail: the season-ending star(s), dates, and deviations
names = {}
for s in sorted(w["season"].unique().to_list()):
    pth = ROOT.parent / ".pbp-archive" / "events" / f"wnba_{s}_rs.parquet"
    if pth.exists():
        e = pl.read_parquet(pth, columns=["personId", "playerName"]).drop_nulls().unique("personId")
        names.update(dict(zip(e["personId"].to_list(), e["playerName"].to_list())))
lg = pl.concat([lib.read_log("wnba", s) for s in sorted(w["season"].unique().to_list()) if lib.log_path("wnba", s).exists()])
abbr = dict(zip(lg["TEAM_ID"].cast(pl.Int64).to_list(), lg["TEAM_ABBREVIATION"].to_list()))
se = hk.filter("ending").group_by("season", "teamId").agg(pl.col("personId").unique(), pl.col("lastApp").max())
for r in se.sort("season", "teamId").iter_rows(named=True):
    hts = r["teamId"] * 10000 + r["season"]
    g = ev.filter(pl.col("homeTeamSeason") == hts).sort("rel")
    devs = {k: v for k, v in zip(g["rel"].to_list(), (100 * g["dev"]).round(0).to_list())}
    rr = " ".join(f"{k:+d}:{devs[k]:+.0f}" for k in range(-3, 4) if k in devs)
    big = g.filter(pl.col("rel").is_between(-3, 3) & (pl.col("dev") > 0.15)).select(
        "rel", pl.col("roadTeamId").replace_strict(abbr, default="?"), "demandMove", "dayGame", "homeGamesLeft")
    print(r["season"], abbr.get(r["teamId"]), ", ".join(names.get(x, str(x)) for x in r["personId"]),
          "| last app", r["lastApp"], "| home games after:", g.filter(pl.col("rel") >= 0).height, "|", rr)
    if big.height:
        print("     big games:", big.rows())

# playoff team x final home games
post = []
for s in sorted(w["season"].unique().to_list()):
    try:
        post += [(s, t) for t in lib.postseason_teams("wnba", s)]
    except Exception as ex:  # noqa: BLE001
        print("no postseason list", s, ex)
pt = pl.DataFrame(post, schema={"season": pl.Int64, "homeTeamId": pl.Int64}, orient="row").with_columns(pl.lit(1).alias("playoff"))
w = w.join(pt, on=["season", "homeTeamId"], how="left").with_columns(pl.col("playoff").fill_null(0))
print("playoff team-seasons:", pt.height, "| season-ending absences at playoff teams:",
      int(w.filter(pl.col("playoff") == 1)["knownEnd"].sum()), "of", int(w["knownEnd"].sum()))
w = w.with_columns((pl.col("lastHome") * pl.col("playoff")).alias("lastHomeP"),
                   (pl.col("last3") * pl.col("playoff")).alias("last3P"))
fit(w, covbase + ["lastHomeP", "last3P"], label="M10 main + final games x playoff")
fit(w, split + ["lastHomeP", "last3P"], label="M11 split + final games x playoff")
fit(w, split + ["lastHomeP", "last3P", "lead3"], label="M12 M11 + lead3")
for k in range(10):
    w = w.with_columns((pl.col(f"left{k}") * pl.col("playoff")).alias(f"leftP{k}"))
leftP = [f"leftP{k}" for k in range(10)]
base8 = [c for c in covbase if c not in ("lastHome", "last3")]
fit(w, base8 + left + leftP, label="M13 games-left dummies x playoff")
fit(w, [c for c in split if c not in ("lastHome", "last3")] + left + leftP + ["lead3"], label="M14 M13 split + lead3")
X, names = sa.design(w, covbase + ["lastHomeP", "last3P"], True)
f = lib.ols_fit(np.log(w["attendance"].to_numpy().astype(float)), X, sa.clusters(w))
for term in ["lastHome", "last3", "lastHomeP", "last3P"]:
    j = names.index(term); b, s_ = f["b"][j], np.sqrt(f["cov"][j, j])
    print(term, [round(100 * (np.exp(x) - 1), 1) for x in (b, b - 1.96 * s_, b + 1.96 * s_)])

# placebo: scorers ranked 11 to 30 to date, same absence rules
top0 = dict(lib.STAR_TOP)
lib.STAR_TOP["wnba"] = 30
sr30 = lib.star_rows(pg.filter(pl.col("gameId").str.starts_with("1")), tg)
lib.STAR_TOP.clear(); lib.STAR_TOP.update(top0)
plc = sr30.join(sr.select("gameId", "teamId", "personId"), on=["gameId", "teamId", "personId"], how="anti")
pc = (plc.filter(pl.col("home") == 1).group_by("gameId")
      .agg(pl.col("known").sum().alias("plKnown"), (pl.col("absent") & ~pl.col("known")).sum().alias("plSurprise"),
           pl.len().alias("plCount")))
w = w.join(pc, on="gameId", how="left").with_columns(pl.col("plKnown", "plSurprise", "plCount").fill_null(0).cast(pl.Int64))
print("placebo home known absences:", int(w["plKnown"].sum()), "| surprise:", int(w["plSurprise"].sum()))
X, names = sa.design(w, covbase + ["plKnown", "plSurprise", "plCount"], True)
f = lib.ols_fit(np.log(w["attendance"].to_numpy().astype(float)), X, sa.clusters(w))
for term in ["homeOutKnown", "homeOutSurprise", "plKnown", "plSurprise"]:
    j = names.index(term); b, s_ = f["b"][j], np.sqrt(f["cov"][j, j])
    print("M15", term, [round(100 * (np.exp(x) - 1), 2) for x in (b, b - 1.96 * s_, b + 1.96 * s_)])
# placebo known absences by home games left
print(w.filter(pl.col("plKnown") > 0).select(pl.col("homeGamesLeft").clip(0, 10)).to_series().value_counts().sort("homeGamesLeft"))

print("demand-move home games:", int(w["demandMove"].sum()), "| with a known home star absence:",
      int(w.filter(pl.col("demandMove") == 1)["homeOutKnown"].sum()))
fit(w, covbase + ["demandMove"], label="M16 main + demandMove dummy")
fit(w.filter(pl.col("demandMove") == 0), covbase, label="M17 main, demand moves out")
fit(w, covbase + ["demandMove"], trend=True, label="M18 M16 + team-season trend")
# leave one team-season out, among those with known home absences
X, names = sa.design(w, covbase, True)
y = np.log(w["attendance"].to_numpy().astype(float)); j = names.index("homeOutKnown")
hts = w["homeTeamSeason"].to_numpy()
res = []
for h in sorted(set(w.filter(pl.col("homeOutKnown") > 0)["homeTeamSeason"].to_list())):
    k = hts != h
    Xk = X[k][:, np.abs(X[k]).sum(0) > 0]
    nk = [n for n, keep in zip(names, np.abs(X[k]).sum(0) > 0) if keep]
    b = np.linalg.lstsq(Xk, y[k], rcond=None)[0][nk.index("homeOutKnown")]
    res.append((round(100 * (np.exp(b) - 1), 2), h % 10000, h // 10000))
res.sort()
print("leave-one-out range:", res[0], res[-1], "| team-seasons:", len(res))
print("lowest 3:", res[:3], "highest 3:", res[-3:])
