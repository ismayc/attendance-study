# Design and decisions

Made by Chester Ismay:

1. **Three parts** (November 10, 2026, from the backlog entry of that day):
   the win-attendance curve, the road draw, and the other drivers of a
   game's crowd. NBA and WNBA.
2. **Ticket prices stay out for now** (November 10, 2026). No public
   historical source is known, and the page says so.
3. **Capacity is derived from the attendance data** (November 10, 2026).
   A sold-out arena reports the same number game after game, so the most
   common high value in a team-season is the capacity estimate. Why: no
   outside source gives capacity by season for either league. The derived
   value comes from the same feed as attendance, so it covers every season
   attendance covers and follows arena moves and seat changes with no
   hand-built arena table. Cost: a team that seldom sells out gives only a
   lower bound (its highest crowd). Those team-seasons are flagged and stay
   out of share-of-capacity claims, or are reported as bounds. Wikipedia
   and the V3 sellout flag are checks, not sources.
4. **Its own private repo** in the family layout (November 11, 2026). No
   release date is set.

Defaults taken from the family, open to change:

5. **Game-level attendance rows stay local**; the repo commits team-season
   and league-season tables only (the playoff-series-study precedent for
   per-game tables).
6. **Regular season only** to start. Playoff crowds are a later cut.
7. **COVID seasons leave the sample**: NBA 2019-20 after the restart and
   2020-21, WNBA 2020 and 2021.

Data limits found before building (sampled November 10, 2026, about 130
games; evidence in `docs/findings/attendance-data-sources.md`):

8. **Attendance comes from `BoxScoreSummaryV3`.** V2 returns None for NBA
   2025-26. NBA values exist back to 1983-84 in the sample. WNBA values
   start in 1998, and 1997, 2002, and 2003 were empty in every sampled
   game, so a WNBA series skips those seasons unless another source fills
   them.

## Open design choices

To settle in plan mode before the step that needs each one:

- The exact capacity rule: how many repeats make a value "the sellout
  number", and how a mid-season seat change is handled.
- The first NBA season of the study (the sample reaches 1983-84; the
  filled share per season decides).
- The censored model for part 1 (Tobit against a sellout-share report),
  and which win percentage enters it (this season's, last season's, or
  both).
- The star-absence measure for part 3, which leans on the availability
  table of the injury idea, not built yet.

## Data checks

To be added as each step is built.
