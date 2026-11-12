# Data sources

One row per dataset. A dataset is not used until its **License** cell is filled
from the source's own page (quote it), or marked "unverified" with the reason.
Game-level attendance rows stay local (`data/` is outside git); this repo
publishes only team-season and league-season aggregates.

| Dataset | URL | License (quoted) | Commercial use | Redistribution | Retrieved | Local file |
|---|---|---|---|---|---|---|
| `BoxScoreSummaryV3` per game (attendance, sellout flag, arena), NBA and WNBA regular season | https://stats.nba.com/stats/boxscoresummaryv3 | unverified: NBA.com terms of use | no (personal research) | no: kept in `data/raw/`, outside git | November 11, 2026: WNBA 1997 to 2026 and NBA 2023-24 to 2025-26 (10,184 games); NBA 1983-84 to 2022-23 not yet | `data/raw/summary/<league>/<season>/<gameId>.json.gz` (40 MB) |
| LeagueGameLog team-game logs (game IDs, home and road team, wins and losses), NBA and WNBA regular season | https://stats.nba.com/stats/leaguegamelog (harvested by playoff-series-study) | unverified: NBA.com terms of use | no | no | October 2026 | `../playoff-series-study/data/raw/gamelogs/*_rs.csv` |
| Basketball-Reference NBA box scores (single-game attendance, spot checks only, read by hand) | https://www.basketball-reference.com/boxscores/ | unverified: Sports Reference terms of use; no bulk download | no | no | November 10, 2026 (one game) | none |
| Wikipedia current-arena capacities (a check on the derived capacity, never a source): "List of NBA arenas" (revision 1384377827) and the teams table of "Women's National Basketball Association" (revision 1384910878) | https://en.wikipedia.org/wiki/List_of_NBA_arenas and https://en.wikipedia.org/wiki/Women%27s_National_Basketball_Association | "Creative Commons Attribution-ShareAlike 4.0 License" (page footer; not re-read for this study: unverified) | yes, with attribution | yes, share-alike (the committed table names both pages and revisions) | November 11, 2026 (raw wikitext, values checked by hand) | `reference/wikipedia_capacity.csv` (45 rows) |

## Notes

- Coverage is checked in the first step, not assumed. The November 10
  sample (about 130 games) found attendance for NBA 1983-84 on and for the
  WNBA from 1998, with nothing in WNBA 1997, 2002, and 2003. The full
  harvest reports the filled share per league-season before anything is
  built on it.
- The game logs hold 80 NBA and 30 WNBA regular-season files. Which of them
  this study uses is set by the attendance coverage above.
- No source gives arena capacity by season (ESPN's NBA PCT column is mostly
  blank, its WNBA attendance URL returned 404, and Basketball-Reference has
  none), so capacity is derived from the attendance rows.
- Ticket prices are out of scope (Chester, November 10, 2026).
