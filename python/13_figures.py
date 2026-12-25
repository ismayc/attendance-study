"""Figures for the client summary (docs/story.md), from committed outputs
only. Every number drawn, titled, or annotated is read from output/ here.

Plotly originals go to figures/; the family's report_builder.py swaps in
the famplot engine at publish time, so only what famplot draws is used
(scatter markers and lines, toself bands, text annotations without
arrows). Intervals are drawn as short line traces, not error bars. No
label may sit on a data mark or on other text (the global rule of
November 26, 2026): check the built page with
~/.claude/scripts/check_label_overlap.py docs/index.html (run in
Chester's shell; the sandbox blocks headless Chrome).

Figures:
  fig1_sellout_curve_py  NBA chance of a sellout against this season's
                         record, last season fixed at .500 (win_curve.csv)
  fig2_era_effect_py     NBA effect of +10 points of record, this season, by
                         era, with its 95% interval and the era's sigma
                         (win_model_era.csv)
  fig3_road_draw_py      the top NBA road draw of each season, with the
                         stars named (road_draw.csv)
  fig4_sigma_arena_py    sigma before and after the 1994-99 arena moves,
                         movers and stayers (sigma_arena.csv)
  fig5_phase_split_py    NBA effect of +10 points of this season's and
                         last season's record in each third of the season
                         (win_model_phase.csv, decision 21)

Run:  python -I python/13_figures.py   (then report_builder.py builds the page)
"""
from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

OUT = lib.ROOT / "output"
FIG = lib.ROOT / "figures"
BLUE, ORANGE, GREY, INK2 = "#2a78d6", "#eb6834", "#898781", "#52514e"
# era key -> (hover label, short tick label, middle season). Short ticks:
# the long ones overlapped each other at 390px (check_label_overlap.py).
ERAS = {"1983-1994": ("1983-84 to 1994-95", "1983-94", 1989), "1995-2008": ("1995-96 to 2008-09", "1995-08", 2002),
        "2009-2025": ("2009-10 to 2025-26", "2009-25", 2017)}
# Road draws named in fig3: (season start year, team) -> label. The labels
# are names only; every value comes from road_draw.csv.
NAMED = {(1984, "BOS"): "Bird's Celtics", (1985, "LAL"): "Magic's Lakers", (1992, "CHI"): "Jordan's Bulls",
         (2001, "WAS"): "Jordan's Wizards", (2008, "CLE"): "LeBron's Cavaliers",
         (2016, "GSW"): "Curry's Warriors", (2018, "LAL"): "LeBron's Lakers"}


def layout(title: str, xtitle: str, ytitle: str, height: int = 420) -> dict:
    return dict(title=title, xaxis_title=xtitle, yaxis_title=ytitle, template="plotly_white", height=height,
                margin=dict(l=70, r=30, t=60, b=60), legend=dict(orientation="h", y=-0.2), showlegend=True)


def note(f: go.Figure, x, y, text: str, color: str = INK2, xanchor: str = "left", xshift: int = 0) -> None:
    f.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor=xanchor, yanchor="middle", xshift=xshift,
                     font=dict(color=color, size=12))


def season_label(s: int) -> str:
    return f"{s}-{(s + 1) % 100:02d}"


def fig1() -> go.Figure:
    c = pl.read_csv(OUT / "win_curve.csv").filter(pl.col("league") == "nba").sort("winPct")
    x = c["winPct"].to_list()
    f = go.Figure()
    f.add_trace(go.Scatter(x=x + x[::-1], y=[100 * v for v in c["pHi"].to_list() + c["pLo"].to_list()[::-1]],
                           fill="toself", fillcolor="rgba(42,120,214,0.18)", line=dict(width=0),
                           name="95% interval", hoverinfo="skip"))
    f.add_trace(go.Scatter(x=x, y=[100 * v for v in c["pSellout"].to_list()], mode="lines+markers",
                           line=dict(color=BLUE, width=3), name="Chance of a sellout",
                           hovertemplate="record %{x:.3f}: %{y:.0f}%<extra></extra>"))
    f.update_layout(**layout("NBA: chance of a sellout by this season's record",
                             "Win percentage this season (last season .500)", "Chance of a sellout (%)"))
    f.update_xaxes(tickformat=".3f")
    return f


def fig2() -> go.Figure:
    e = pl.read_csv(OUT / "win_model_era.csv")
    f = go.Figure()
    top = 0.0
    for era, (label, _, mid) in ERAS.items():
        r = e.filter((pl.col("era") == era) & (pl.col("term") == "winPctToDate")).row(0, named=True)
        s = e.filter((pl.col("era") == era) & (pl.col("term") == "sigma"))["estimate"][0]
        f.add_trace(go.Scatter(x=[mid, mid], y=[100 * r["lo"], 100 * r["hi"]], mode="lines",
                               line=dict(color=BLUE, width=3), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=[mid], y=[100 * r["estimate"]], mode="markers", marker=dict(color=BLUE, size=12),
                               name=label, showlegend=False,
                               hovertemplate=f"{label}: %{{y:+.1f}} points<extra></extra>"))
        # Two short lines centered above the interval's top: a label beside
        # the point ran into the next era's line at 390px.
        f.add_annotation(x=mid, y=100 * r["hi"], text=f"+{100 * r['estimate']:.1f}<br>sigma {100 * s:.1f}",
                         showarrow=False, xanchor="center", yanchor="bottom", yshift=8,
                         font=dict(color=INK2, size=12))
        top = max(top, 100 * r["hi"])
    f.update_layout(**layout("NBA: effect of +10 points of this season's record, by era",
                             "Era (seasons by start year)", "Points of capacity per +10 points"))
    f.update_layout(showlegend=False)
    f.update_xaxes(tickvals=[m for _, _, m in ERAS.values()], ticktext=[t for _, t, _ in ERAS.values()],
                   range=[1982, 2024])
    f.update_yaxes(range=[0, top * 1.45])
    return f


def fig3() -> go.Figure:
    d = (pl.read_csv(OUT / "road_draw.csv").filter(pl.col("league") == "nba")
         .sort("season", "estimate", descending=[False, True]).group_by("season", maintain_order=True).first())
    f = go.Figure()
    f.add_trace(go.Scatter(x=d["season"].to_list(), y=[100 * v for v in d["estimate"].to_list()],
                           mode="lines+markers", line=dict(color=BLUE, width=2), marker=dict(size=7),
                           name="Top road draw of the season",
                           customdata=[[t, "at least " if b else ""] for t, b in zip(d["team"], d["bound"])],
                           hovertemplate="%{x}: %{customdata[0]} %{customdata[1]}%{y:+.1f}<extra></extra>"))
    # A season whose top value is a lower bound (its visitor sold out every
    # road game in the model's sample) gets an open triangle on its point: the true draw may be
    # larger (the review of November 28, 2026).
    bnd = d.filter(pl.col("bound"))
    f.add_trace(go.Scatter(x=bnd["season"].to_list(), y=[100 * v for v in bnd["estimate"].to_list()],
                           mode="markers", name="Lower bound only (sold out every sampled road game)",
                           marker=dict(symbol="triangle-up-open", color=INK2, size=14, line=dict(width=2)),
                           customdata=bnd["team"].to_list(),
                           hovertemplate="%{x}: %{customdata} at least %{y:+.1f}<extra></extra>"))
    # The star seasons get their own markers; their names go in the
    # caption and the hover, not on the chart, where neighboring seasons
    # leave no clear space (the labels printed over the line, November 26).
    star = d.filter(pl.struct("season", "team").map_elements(lambda s: (s["season"], s["team"]) in NAMED,
                                                              return_dtype=pl.Boolean))
    f.add_trace(go.Scatter(x=star["season"].to_list(), y=[100 * v for v in star["estimate"].to_list()],
                           mode="markers", marker=dict(color=ORANGE, size=11), name="Named in the caption",
                           customdata=[NAMED[(s, t)] + " " + season_label(s) for s, t in zip(star["season"], star["team"])],
                           hovertemplate="%{customdata}: %{y:+.1f}<extra></extra>"))
    f.update_layout(**layout("NBA: the visiting team that added the most demand, each season",
                             "Season (start year)", "Points of capacity over the average visitor"))
    return f


def fig4() -> go.Figure:
    s = pl.read_csv(OUT / "sigma_arena.csv").filter((pl.col("model") == "franchise_window")
                                                    & (pl.col("scale") == "share"))
    n = s.row(0, named=True)
    f = go.Figure()
    for grp, color, count in (("mover", BLUE, n["movers"]), ("stayer", ORANGE, n["stayers"])):
        rows = [s.filter(pl.col("term") == f"sigma_{grp}_{w}").row(0, named=True) for w in ("pre", "post")]
        name = f"{count} teams that {'moved to a new arena in 1994-99' if grp == 'mover' else 'stayed in one arena'}"
        for x, r in zip((0, 1), rows):
            xo = x + (-0.03 if grp == "mover" else 0.03)
            f.add_trace(go.Scatter(x=[xo, xo], y=[100 * r["lo"], 100 * r["hi"]], mode="lines",
                                   line=dict(color=color, width=2), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=[-0.03 if grp == "mover" else 0.03, 1 + (-0.03 if grp == "mover" else 0.03)],
                               y=[100 * r["estimate"] for r in rows], mode="lines+markers",
                               line=dict(color=color, width=3), marker=dict(size=11), name=name,
                               hovertemplate="%{y:.1f} points<extra></extra>"))
    f.update_layout(**layout("NBA: the spread of demand before and after the arena boom",
                             "Window", "Sigma (points of capacity)"))
    f.update_xaxes(tickvals=[0, 1], ticktext=["1989-90 to 1993-94", "2000-01 to 2004-05"], range=[-0.4, 1.4])
    return f


def fig5() -> go.Figure:
    p = pl.read_csv(OUT / "win_model_phase.csv").filter((pl.col("league") == "nba")
                                                        & (pl.col("model") == "tobit_share"))
    f = go.Figure()
    ticks = [("early", "First third"), ("middle", "Middle third"), ("late", "Last third")]
    for term, color, off, name in (("winPctToDate", BLUE, -0.06, "This season's record (to date)"),
                                   ("lastWinPct", ORANGE, 0.06, "Last season's record")):
        rows = [p.filter((pl.col("phase") == ph) & (pl.col("term") == term)).row(0, named=True) for ph, _ in ticks]
        xs = [i + off for i in range(len(ticks))]
        for x, r in zip(xs, rows):
            f.add_trace(go.Scatter(x=[x, x], y=[100 * r["lo"], 100 * r["hi"]], mode="lines",
                                   line=dict(color=color, width=2), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=xs, y=[100 * r["estimate"] for r in rows], mode="lines+markers",
                               line=dict(color=color, width=3), marker=dict(size=11), name=name,
                               customdata=[t for _, t in ticks],
                               hovertemplate="%{customdata}: %{y:+.1f} points<extra></extra>"))
    f.update_layout(**layout("NBA: which record moves the crowd, by part of the season",
                             "Part of the home team's season", "Points of capacity per +10 points"))
    f.update_xaxes(tickvals=[0, 1, 2], ticktext=[t for _, t in ticks], range=[-0.4, 2.4])
    f.update_yaxes(rangemode="tozero")
    return f


def main() -> int:
    FIG.mkdir(exist_ok=True)
    for name, fn in (("fig1_sellout_curve_py", fig1), ("fig2_era_effect_py", fig2),
                     ("fig3_road_draw_py", fig3), ("fig4_sigma_arena_py", fig4),
                     ("fig5_phase_split_py", fig5)):
        fn().write_html(FIG / f"{name}.html", include_plotlyjs="cdn", full_html=True)
        print(f"wrote figures/{name}.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
