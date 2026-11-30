# Attendance study

Does winning fill the arena, and what else does? This study measures home
attendance against win percentage in the NBA and the WNBA, the crowd a
visiting team adds on the road, and the other things that move a game's
crowd: the day of the week, the opponent, a playoff race, a new arena, an
expansion team's first year, and a star's absence.

Design, decisions, and data checks: `docs/design.md`. Data sources and
licenses: `DATA_SOURCES.md`. Private repo; not yet on the family hub.

## Results

The client summary of parts 1 to 3 is `docs/story.md`. Every number in it
is bound to one cell of a committed table in `output/`
(`number_checks/`, checked by the family's `verify_numbers.py --check`).
The WNBA star-absence terms are reported with the per-team-season trend
row beside them (`docs/findings/star-absence.md`).

## Technical write-up

The page's "Method, code, and verification" section points here. The
full write-up is `docs/design.md`; this section says where each part is.

- **Data provenance:** `docs/design.md` (harvest, game table, capacity
  tiers, decision 13) and `DATA_SOURCES.md`.
- **Model specification:** `docs/design.md` decisions 14 (win model:
  Tobit on share of capacity with franchise and season fixed effects for
  the NBA, OLS on log attendance for the WNBA), 15 (sample start and
  eras), 16 (road
  draw), 17 (star absence), 18 (drivers), 19 (the arena-boom sigma
  test), and 20 (the log-attendance Tobit that keeps the bound-tier
  blocks, and the flag-tier censoring check, in
  `output/win_model_kept.csv`). Code: `python/lib.py` and its R twin `R/functions.R`.
- **Intervals:** 95%, cluster-robust by home team-season, by the delta
  method where a quantity is a function of the estimates. No interval is
  resampled. `output/win_model.csv` also carries the NBA model with
  franchise clusters (`tobit_share_franchise_se`), the last-season minus
  this-season contrast (`lastMinusThis`), and the effect per sigma
  (`winPerSigma`, with era differences in `output/win_model_era.csv`).
- **Validation gates:** `run_checks.sh` (unit tests in both languages,
  each step's `--check` replay, and the R against Python reconcile).
- **R and Python:** R builds its own chain from the same raw cache
  (`R/attendance.R` reads `data/raw/summary`; later R scripts read only
  R's own `data/*_r.csv`). `python/03_reconcile.py` compares every
  published table cell by cell and fails on any numeric difference over
  its stated tolerance (`TOL` in that file) or any text or count
  difference. Since no interval is resampled,
  interval endpoints match at the same tolerance as point estimates.
- **Stated limitations:** the Limits section of `docs/story.md`, and
  `docs/design.md` for each decision. Open items from the review of
  November 28, 2026 (not yet fixed): the within-season split of the two
  record effects and the small cluster count behind each per-season
  road-draw interval. Decision 20 (November 29, 2026) closed the other
  two: flagged sellouts left uncensored in the flag tier, and a model
  that keeps the bound-tier blocks.

## Building the page

The private page `docs/index.html` is built from the summary: run
`python -I python/13_figures.py`, then `python report_builder.py attendance-study`
in `../basketball-analysis-tools` (without `-I`).
