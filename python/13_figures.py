"""Figures for the client summary (docs/story.md), from committed outputs
only. Every number drawn, titled, or annotated is read from output/ here.

Plotly originals go to figures/; the family's report_builder.py swaps in
the famplot engine at publish time, so only what famplot draws is used
(scatter markers and lines, toself bands, text annotations without
arrows). Intervals are drawn as short line traces, not error bars.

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
ERAS = {"1983-1994": ("1983-84 to 1994-95", 1989), "1995-2008": ("1995-96 to 2008-09", 2002),
        "2009-2025": ("2009-10 to 2025-26", 2017)}
# Road draws named in fig3: (season start year, team) -> label. The labels
# are names only; every value comes from road_draw.csv.
NAMED = {(1984, "BOS"): "Bird's Celtics", (1985, "LAL"): "Magic's Lakers", (1992, "CHI"): "Jordan's Bulls",
         (2001, "WAS"): "Jordan's Wizards", (2008, "CLE"): "LeBron's Cavaliers",
         (2016, "GSW"): "Curry's Warriors", (2018, "LAL"): "LeBron's Lakers"}


def layout(title: str, xtitle: str, ytitle: str, height: int = 420) -> dict:
    return dict(title=title, xaxis_title=xtitle, yaxis_title=ytitle, template="plotly_white", height=height,
                margin=dict(l=70, r=30, t=60, b=60), legend=dict(orientation="h", y=-0.2), showlegend=True)


def note(f: go.Figure, x, y, text: str, color: str = INK2, xanchor: str = "left", yshift: int = 0) -> None:
    f.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor=xanchor, yanchor="middle", yshift=yshift,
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
    for wp in (0.2, 0.5, 0.8):
        p = c.filter(pl.col("winPct") == wp)["pSellout"][0]
        note(f, wp, 100 * p, f"{100 * p:.0f}%", xanchor="left" if wp < 0.8 else "right", yshift=14)
    f.update_layout(**layout("NBA: chance of a sellout by this season's record",
                             "Win percentage this season (last season .500)", "Chance of a sellout (%)"))
    f.update_xaxes(tickformat=".3f")
    return f


def fig2() -> go.Figure:
    e = pl.read_csv(OUT / "win_model_era.csv")
    f = go.Figure()
    for era, (label, mid) in ERAS.items():
        r = e.filter((pl.col("era") == era) & (pl.col("term") == "winPctToDate")).row(0, named=True)
        s = e.filter((pl.col("era") == era) & (pl.col("term") == "sigma"))["estimate"][0]
        f.add_trace(go.Scatter(x=[mid, mid], y=[100 * r["lo"], 100 * r["hi"]], mode="lines",
                               line=dict(color=BLUE, width=3), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=[mid], y=[100 * r["estimate"]], mode="markers", marker=dict(color=BLUE, size=12),
                               name=label, showlegend=False,
                               hovertemplate=f"{label}: %{{y:+.1f}} points<extra></extra>"))
        note(f, mid, 100 * r["estimate"], f"+{100 * r['estimate']:.1f} (sigma {100 * s:.1f})", yshift=0)
    f.update_layout(**layout("NBA: effect of +10 points of this season's record, by era",
                             "Era (middle season)", "Points of capacity per +10 points"))
    f.update_layout(showlegend=False)
    f.update_xaxes(tickvals=[m for _, m in ERAS.values()], ticktext=[lab for lab, _ in ERAS.values()],
                   range=[1984, 2024])
    f.update_yaxes(rangemode="tozero")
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
    for r in d.iter_rows(named=True):
        lab = NAMED.get((r["season"], r["team"]))
        if lab:
            note(f, r["season"], 100 * r["estimate"], f"{lab} {season_label(r['season'])}", yshift=12,
                 xanchor="left" if r["season"] < 2010 else "right")
    f.update_layout(**layout("NBA: the visiting team that added the most demand, each season",
                             "Season (start year)", "Points of capacity over the average visitor"))
    f.update_layout(showlegend=False)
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


def main() -> int:
    FIG.mkdir(exist_ok=True)
    for name, fn in (("fig1_sellout_curve_py", fig1), ("fig2_era_effect_py", fig2),
                     ("fig3_road_draw_py", fig3), ("fig4_sigma_arena_py", fig4)):
        fn().write_html(FIG / f"{name}.html", include_plotlyjs="cdn", full_html=True)
        print(f"wrote figures/{name}.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
