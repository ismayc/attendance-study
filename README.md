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

The private page `docs/index.html` is built from the summary: run
`python -I python/13_figures.py`, then `python report_builder.py attendance-study`
in `../basketball-analysis-tools` (without `-I`).
