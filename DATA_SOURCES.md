# Data sources

One row per dataset. A dataset is not used until its **License** cell is filled
from the source's own page (quote it), or marked "unverified" with the reason.
Game-level attendance rows stay local (`data/` is outside git); this repo
publishes only team-season and league-season aggregates.

| Dataset | URL | License (quoted) | Commercial use | Redistribution | Retrieved | Local file |
|---|---|---|---|---|---|---|
| `BoxScoreSummaryV3` per game (attendance, sellout flag, arena), NBA and WNBA regular season | https://stats.nba.com/stats/boxscoresummaryv3 | unverified: NBA.com terms of use | no (personal research) | no: kept in `data/raw/`, outside git | November 11 and 12, 2026: WNBA 1997 to 2026 and NBA 1983-84 to 2025-26 (55,612 games) | `data/raw/summary/<league>/<season>/<gameId>.json.gz` (218 MB) |
| LeagueGameLog team-game logs (game IDs, home and road team, wins and losses), NBA and WNBA regular season | https://stats.nba.com/stats/leaguegamelog (harvested by playoff-series-study) | unverified: NBA.com terms of use | no | no | October 2026 | `../playoff-series-study/data/raw/gamelogs/*_rs.csv` |
| `PlayByPlayV3` events, regular season, NBA 1996-97 to 2025-26 and WNBA 1997 to 2026 (part 3: who appeared in each game, and points) | https://github.com/shufinskiy/nba_data (built into the family archive by `basketball-analysis-tools/pbp_history.py`) | Repository: "Apache License 2.0" (GitHub license metadata). The rows come from stats.nba.com, so NBA.com terms still govern the data: unverified | no (personal research) | no: read in place, outside every repo; only league-season counts and model effects are committed | October 19, 2026 (archive build) | `../.pbp-archive/events/{nba,wnba}_<yyyy>_rs.parquet` (read in place) |
| `LeagueStandingsV3` per league-season (conference, team city, final wins and losses), NBA 1996-97 to 2025-26 and WNBA 1997 to 2026 (part 3: the playoff race and relocations) | https://stats.nba.com/stats/leaguestandingsv3 | unverified: NBA.com terms of use | no (personal research) | no: kept in `data/raw/`, outside git | November 25, 2026 (60 paced requests, `python/10_standings.py`, Chester's shell) | `data/raw/standings/<league>_<season>.json.gz` |
| Wikipedia arena openings (opened and reopened dates, a source for the new-arena terms of decision 18 and the movers and stayers of decision 19, Chester's exception of November 25, 2026): one article per arena, revision ID in each row | One article per arena, page and revision in each row of the table | "Creative Commons Attribution-ShareAlike 4.0 License" (page footer; not re-read for this study: unverified) | yes, with attribution | yes, share-alike (the table names each page and revision) | November 25, 2026 (MediaWiki API, revision IDs recorded; 13 NBA rows for 1984-93 added the same day for decision 19) | `reference/arena_openings.csv` (51 rows) |
| Player-team context in the story's prose and the fig3 caption (Magic's 1985-86 Lakers, Bird's 1984-85 Celtics, Jordan's 1992-93 Bulls and 2001-02 Wizards, LeBron's 2008-09 Cavaliers and 2018-19 Lakers, Curry's 2016-17 Warriors, and the 2024 Fever as Caitlin Clark's first season). The study's tables name teams only; the player names are labels, not data | none: general knowledge, not checked against a roster source for this study (unverified) | not applicable | not applicable | not applicable | not checked | none |
| Basketball-Reference NBA box scores (single-game attendance, spot checks only, read by hand) | https://www.basketball-reference.com/boxscores/ | unverified: Sports Reference terms of use; no bulk download | no | no | November 10, 2026 (one game) | none |
| Wikipedia current-arena capacities (a check on the derived capacity, never a source): "List of NBA arenas" (revision 1384377827) and the teams table of "Women's National Basketball Association" (revision 1384910878) | https://en.wikipedia.org/wiki/List_of_NBA_arenas and https://en.wikipedia.org/wiki/Women%27s_National_Basketball_Association | "Creative Commons Attribution-ShareAlike 4.0 License" (page footer; not re-read for this study: unverified) | yes, with attribution | yes, share-alike (the committed table names both pages and revisions) | November 11, 2026 (raw wikitext, values checked by hand) | `reference/wikipedia_capacity.csv` (45 rows) |
| Wikipedia venue capacities for 17 WNBA second venues (a source for one test only: is a second-venue game a move to a larger arena; decision 16, Chester's exception of November 13, 2026). Basketball figure where the page gives one, else the general or hockey figure (marked in the table) | One article per venue, URL in each row of the table | "Creative Commons Attribution-ShareAlike 4.0 License" (page footer; not re-read for this study: unverified) | yes, with attribution | yes, share-alike (the table names each page) | November 13, 2026 (read by an agent with quotes; Strahan Arena and Angel of the Winds Arena re-read) | `reference/venue_capacity.csv` (17 rows) |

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
