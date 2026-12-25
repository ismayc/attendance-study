# Attendance study

Does winning fill the arena, and what else does? Home attendance against
win percentage in the NBA and the WNBA, the crowd a visiting team brings
(the road draw), and the other drivers of a game's crowd. Personal research
in the basketball-data-science family (backlog:
`../hub/ideas/historical-analysis-ideas.md`, "does winning fill the arena,
and what else does?"). Decisions and their dates: `docs/design.md`. Publish
prepared November 30, 2026: once the repo is public, findings and working
notes live in the project memory, never in the repo.

## Data context

- **Sources:** `BoxScoreSummaryV3` from the stats API (one call per game:
  `attendance`, `sellout`, `arena`), for the game IDs in the LeagueGameLog
  team-game logs that playoff-series-study already harvested
  (`../playoff-series-study/data/raw/gamelogs/*_rs.csv`). Wins and losses
  come from the same logs.
- **Grain:** one row per game (`gameId`, date, home team, road team,
  attendance, sellout flag, arena). Outputs: team-season (home attendance,
  capacity estimate, share of capacity, win percentage) and
  team-season road draw.
- **Keys:** `gameId` 10-character text (NBA `002YY...`, WNBA `102YY...`,
  regular season); season is the season start year.
- **Definitions:** `python/lib.py` and its R twin `R/functions.R`.
  Capacity is derived, not looked up, per arena block (team, season,
  `arenaId`): the repeated sellout number, else the median of flagged
  sellouts, else only a bound (decision 13 in `docs/design.md`, approved
  by Chester November 11, 2026). Share of capacity uses only blocks with a
  repeat or flag estimate; for the WNBA that is mostly 2024 on (2 of 12
  and 3 of 12 non-secondary blocks in 2022 and 2023), and the estimates
  for several WNBA arenas change by season (7 of the 13 with two or more
  estimated seasons).
- **Known issues** (sample of November 10, 2026, and the census of
  November 11, 2026, WNBA all seasons and NBA 2023-24 on; see
  working notes, not published):
  - Use V3, not `BoxScoreSummaryV2`: V2 returns None for NBA 2025-26.
  - WNBA 1997, 2002, and 2003 have no attendance (0 of 112, 1 of 256, 0
    of 238). WNBA 2020 has records but no attendance. Single empty games
    occur in seasons that otherwise have values.
  - The WNBA `sellout` flag is 0 in every game before 2010.
  - Off-site "home" games (NBA Cup semifinals 2023, Mexico City, Paris,
    Austin) carry a home team in both the log and V3, so `neutral` misses
    them. `arenaId` also changes with a naming-rights change (Cleveland
    and Phoenix 2024-25), so a new ID is not proof of a move, and it
    stays the same across real moves (Portland 1995-96, Utah 1991-92, and
    others), so the same ID is not proof of no move
    (working notes, not published).
  - The V3 arena name is often the current name, not the historical one
    (a 1996 Celtics game says TD Garden), but not always (a 1997 Sparks
    game says Great Western Forum). It cannot date an arena move until the
    census shows which rule holds.
  - A game V3 has no data for comes back as HTTP 200 with a null
    `gameId` (three NBA games of November 19, 2025); the parse step marks
    it `no_record`.
  - The sandbox cannot write anywhere under `data/` (the
    `Edit(/data/raw/**)` rule); the harvest runs in Chester's shell.
  - The early `sellout` flag looks wrong (18,624 in 1996 with sellout 0).
    The first season it can be trusted from is unverified.
  - Attendance is tickets distributed, not people in seats, and the
    counting rule differs by team and era.
  - COVID seasons (NBA 2019-20 restart and 2020-21, WNBA 2020 and 2021)
    have no crowds or capped crowds and leave the sample.
- **Sources of truth:** Basketball-Reference NBA box scores for spot checks
  of single games (19,156 on October 22, 2024 matches the API), and
  Wikipedia for the current capacity of current arenas. Checks only, never
  sources, with one exception (Chester, November 13, 2026): the capacities
  of 17 WNBA second venues in `reference/venue_capacity.csv`, used only to
  tell a demand move from a displacement (decision 16).
- **Suspicious results:** an attendance above the capacity estimate by more
  than 5%, a capacity estimate that changes with no arena move or known
  renovation, or a team-season with under 80% of its home games filled in,
  means stop and check.

Data sources and licenses: `DATA_SOURCES.md`. Game rows stay local.

## How work is done here

- Family layout: `python/NN_*.py`, `python/lib.py` with its R twin,
  `R/attendance.R` for the full R pipeline, tests in both languages,
  `output/` committed, `run_checks.sh` as the gate. Python uses polars and
  plotly; the shared venv is `../.venv`.
- Python and R agree on every reconciled cell within 1e-9.
- Every estimate carries an interval, and the page says which method and
  why. Sellouts censor attendance, so a capacity-share model is a censored
  one (Tobit) or the page reports sellout share beside it.
- The harvest is one request per game with a pause between requests and a
  per-game cache, resumable. Never a fast loop against the stats hosts.
- README results are generated; never type a number into them.
- **Plan mode first** for any step that drops games or seasons, changes the
  capacity rule, or joins tables. Label anything not checked against data
  as unverified.
