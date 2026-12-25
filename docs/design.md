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
games; evidence in working notes, not published):

8. **Attendance comes from `BoxScoreSummaryV3`.** V2 returns None for NBA
   2025-26. NBA values exist back to 1983-84 in the sample. WNBA values
   start in 1998, and 1997, 2002, and 2003 were empty in every sampled
   game, so a WNBA series skips those seasons unless another source fills
   them.

Harvest (November 11, 2026, plan approved by Chester):

9. **One cached V3 response per game**, the full response text exactly as
   returned, gzip-compressed, at
   `data/raw/summary/<league>/<season>/<gameId>.json.gz`
   (`python/01_harvest.py`). Why the full response: later parts can use the
   officials, broadcasters, and arena block with no second harvest. Only an
   HTTP 200 answer that parses is saved, including the null record V3 gives
   for a game it has no data for. One request per game, a 1.5-second pause,
   three attempts, and a fresh process after two failed games in a row.
   One harvest at a time, enforced by a lock; `scripts/harvest_batch.sh`
   runs the queue and retries a crash (added after the collision of
   November 11, 2026, in working notes, not published). The
   first batch is the WNBA (1997 to 2026) and NBA 2023-24 to 2025-26; the
   rest of the NBA waits until the definitions hold on that batch.
10. **A season is named by its start year, taken from the game ID**
    (characters 4 and 5). The NBA game log files are named by the end year
    (`nba_2026_rs.csv` is 2025-26), so the file name is never used as the
    season.
11. **The `Edit(/data/raw/**)` rule stays** (Chester, option 1). Only the
    harvest script writes `data/raw/summary/`. The OS sandbox blocks every
    write under `data/` from Claude's commands, so the harvest runs in
    Chester's shell and Claude only reads the cache.
12. **Neutral-site games** (no home row in the game log: NBA Cup semifinals
    and games abroad) take their home and road teams from V3 and carry
    `neutral = true`. They leave the home-attendance sample. Checked in the
    census (November 11, 2026): V3 `isNeutral` is true for all 10 and false
    for every other game. Off-site games that keep a home team (2023 NBA
    Cup semifinals, Mexico City, Paris, Austin) are not caught by this
    rule; how they are handled is part of the capacity-rule plan.

Capacity rule (proposed November 11, 2026; **approved by Chester the same
day, option 2**: the rule holds for both leagues, and the WNBA uses share
of capacity only in blocks with a repeat or flag estimate, mostly 2022 on;
corrected December 25, 2026: such blocks are the majority only from 2024):

13. **Capacity is estimated per arena block**: one team's home games in one
    season at one `arenaId` (`lib.capacities`, `python/05_capacity.py`).
    Why blocks, not team-seasons: WNBA teams play a few games at a second,
    larger arena, and NBA teams play some "home" games abroad or in Austin
    that the log and V3 do not mark neutral. A block under 8 games is
    `secondary`: no estimate, and its games leave share-of-capacity work.
    In each block, in order:
    1. **Repeat tier:** the most common value seen in 3 or more games
       (ties to the higher value), kept if it is at least 0.95 times the
       block's nearest-rank 90th percentile. Why the guard: a low value
       can repeat by chance in a team that seldom sells out (Lynx 2025,
       8,821 three times). Why not "at or near the maximum": sold-out
       arenas often report above their sellout number (Milwaukee, 17,341 in
       29 games and more in 12).
    2. **Flag tier:** else, with 5 or more V3 sellout flags, the median
       attendance of the flagged games. Why: some teams report a new exact
       count at every sellout (Denver, Chicago). Where both tiers exist,
       they agree within 2% in all 97 census blocks.
    3. **Bound tier:** else the block's maximum, a bound only, out of
       share-of-capacity claims (decision 3).

    A mid-season seat change shows as two repeat values more than 2% apart
    and is flagged for review, not split (no census block has one). Review
    flags: a game more than 5% above capacity, a change of more than 2%
    from the same team and arena's previous estimate, two sellout values.
    COVID seasons (decision 7) get no estimate. Wikipedia test and
    failures: working notes, not published.

Win-attendance model (part 1, plan approved November 11, 2026):

14. **Two models, one row per home game** (`python/06_win_model.py`,
    `R/win_model.R`). Chester's choices of November 11, 2026: **both win
    measures in one model** (the home team's record before the game, and
    last season's final record), and **a second model on log attendance
    for the WNBA** so its seasons with only a bound still enter.
    - Sample: not neutral, not COVID, a non-secondary arena block, 5 or
      more prior games, and a previous season (expansion teams leave in
      their first season). Log games with no W or L leave (the canceled
      Boston game of April 16, 2013 and the Aces forfeit of August 3,
      2018).
    - Model 1, Tobit on share of capacity, censored at 1 (repeat and flag
      blocks, league-seasons with 5 or more such teams), NBA and WNBA
      separately. Team and season fixed effects, Friday, Saturday, and
      Sunday dummies. A team with every game censored has no finite
      fixed effect and leaves (named in the table). Fitted by Newton
      steps on the Olsen parameters in both languages, checked against
      `survival::survreg` and a general optimizer.
    - Model 2, OLS on log attendance, WNBA, every season, same variables.
    - Intervals: cluster-robust by team-season (G / (G - 1)), 95% normal,
      delta method for sigma and the curve. Deterministic, so the tables
      reconcile within 1e-9 (no bootstrap).
    - Beside model 1, the sellout share by win-percentage bin with Wilson
      intervals.

NBA sample start and eras (plan approved November 13, 2026):

15. **The NBA sample starts at 1983-84**, the first season V3 has
    (Chester, option 1, November 13, 2026). Why: every NBA season outside
    COVID has attendance in 98.4% or more of its games, and the model uses
    only blocks with a capacity estimate. The stability check: model 1 for
    the NBA is also fitted separately in three eras, 1983-84 to 1994-95,
    1995-96 to 2008-09, and 2009-10 to 2025-26 (`lib.NBA_ERAS`,
    `output/win_model_era.csv`), with each later era minus the first for
    the two win terms (se from the two eras' se, as the eras share no
    team-season cluster). Why these cut points: 2009-10 is where the
    sellout flag starts, so a change in the capacity measure falls on an
    era boundary; the seasons before it split near their middle; no era
    loses a team to full censoring (decades would lose 1 to 3 teams in 4
    of 5 eras). The cut points were fixed before any era fit was read.

Road draw (part 2, plan approved November 13, 2026):

16. **The road draw is a road team effect per season**
    (`python/07_road_draw.py`, `R/road_draw.R`, `lib.road_frame`), the
    road team's effect minus the mean road effect of that season, with
    home team dummies (so home team-season effects), the home record
    before the game, and the day dummies. Clusters: home team-season.
    - NBA: Tobit on share of capacity, censored at 1, in the seasons of
      model 1. Home teams with every game censored leave. A road team
      with every remaining road game censored has no finite effect;
      **Chester's choice (November 13, 2026): report its 95%
      profile-likelihood lower bound** (`lib.profile_lower`: the other
      terms re-fitted with its effect as an offset, bisection to 1e-11 on
      2 (llSup - ll(d)) = 3.8415), marked `bound` with no upper limit.
      11 NBA road team-seasons get a bound.
    - WNBA: OLS on log attendance, every season with attendance. A share
      model is not possible (a median of 3 road games per team-season
      have a capacity estimate). **Chester's choice (November 13, 2026):
      games moved to a second arena enter**. The first build gave them all
      a `secondArena` dummy, which took most of the move from the road
      team (the Fever: +43% in 2024 with it, +89% without it). **Revised
      the same day (Chester, option 1, and two answers):** a game at a
      second venue is a demand move when the home team's main block that
      season has a repeat or flag estimate (it sells out its usual arena)
      and the venue's capacity is larger than that estimate
      (`lib.venue_moves`). A demand move enters with no dummy, so its
      crowd counts as draw; every other second-venue game (renovation,
      small gym, a home team that does not sell out) stays with an
      `otherVenue` dummy, and no game is dropped. Venue capacity: the
      median NBA repeat or flag estimate for the `arenaId` when there is
      one, else `reference/venue_capacity.csv` (17 venues from Wikipedia,
      Chester's choice: an exception to "Wikipedia is a check only", for
      this test only). 50 of 81 second-venue games are demand moves. Why
      the sellout condition: size alone calls the Fever's 2022
      displacement to Hinkle Fieldhouse (crowds near 1,600) a demand move.
    - Road record: one pooled fit per league with home team-season and
      road franchise dummies and the road team's record this season and
      last season (road teams with 5 or more prior games and a previous
      season).
    - The road draw sample needs no previous season for the home team
      (the part 1 model frame does), so it is a little larger than the
      part 1 sample.

Star absence (part 3, first step; plan approved November 25, 2026):

17. **A star's absence is measured from the play-by-play archive**
    (`python/08_player_games.py`, `python/09_star_absence.py`,
    `R/star_absence.R`). Chester's four choices of November 25, 2026:
    - **Star**: the league's top scorers to date, 25 in the NBA and 10 in
      the WNBA, by points per game over the season's games before the
      date, with 5 or more games played (ties to more points, then the
      lower person ID). Why to date, not last season: a rookie star (the
      Fever's Caitlin Clark, 2024) counts after five games.
    - **Source**: appearance in the family archive
      (`../.pbp-archive/events`, PlayByPlayV3, NBA 1996-97 to 2025-26,
      WNBA 1997 to 2026), so part 3 starts at NBA 1996-97, not 1983-84.
      A player appears with any event row for a team in the game, except a
      technical foul or an ejection alone (players who sit out get those
      from the bench). Points: the largest running "(N PTS)" total. The V3
      inactive list is a check only: it exists for NBA 2002-03 on and is
      empty in most WNBA games, and it misses a dressed star who rests.
    - **Timing**: an absence is **known** when the star also missed the
      team's previous game, a **surprise** when the star played in it.
      **Expectation, written before any fit:** attendance counts tickets
      distributed, mostly sold in advance, so a surprise absence has an
      effect near zero; any effect shows in known absences.
    - **Side**: home and road stars both enter.
    - A star counts for a team when the star appears for it, or is absent:
      the latest appearance before the date was for that team, and the
      next one (if any) is too, so a traded star is not absent for the
      old team.
    - Model: the part 2 frame (`lib.road_frame`, `lib.venue_moves`) with
      home team-season and road team-season fixed effects, the four
      absence counts, the stars on each side, the home record to date, the
      day dummies, and **month dummies** (added after the first fit,
      Chester, November 25, 2026: absences and sellouts both rise from
      November to April, and without month an absent NBA star seemed to add
      fans; the no-month fit stays in the table as the evidence), and
      **three calendar terms** (added after the WNBA check, Chester,
      November 25, 2026): a day game (local start before 3 pm, from V3
      `gameTimeUTC` and `arenaTimezone`, `lib.local_hour`), the home team's
      final home game, and its last three home games
      (`lib.home_games_left`). Why: WNBA day games draw about +28% and the
      final home game about +17%, and stars out for the season miss these
      games more often, so without them a known WNBA home absence seemed to
      add 7.6% to the crowd. Sensitivity rows: month only (`_month_only`)
      and neither (`_no_month`). A game with no local start hour (abroad,
      no record) leaves; none is in a model sample. Road
      team-season dummies drop one base level per season
      (`lib.nested_dummies`), as each season's road dummies sum to its home
      dummies; one pooled fit per league (NBA Tobit on share in the
      model 1 seasons from 1996-97, WNBA OLS on log attendance with
      `otherVenue`). Home and then road team-seasons with every game
      censored leave, repeated until none is left. Clusters: home
      team-season. Beside it, the NBA sellout share by absence group with
      Wilson intervals.
    - Games with no archive events (17 at the end of NBA 2012-13, one WNBA
      1998 game) leave the star sample.
    - **Amendment, November 26, 2026 (Chester, option 1 after the WNBA
      check, working notes, not published):** a fourth sensitivity row,
      `_team_trend`, adds one time slope per home team-season
      (`lib.team_trend`: months since the league-season's first game) to
      the main model, WNBA only. Why: attendance was already high in the
      home games just before a star's season-ending absence, so the known
      WNBA home term picks up each team's own late-season rise. Why WNBA
      only: in 7 NBA home team-seasons the games before a date are all
      uncensored and the games after it all censored (or the reverse), so
      a team-season slope has no finite Tobit maximum. The WNBA absence
      terms are reported with this row beside the main one: no clear effect
      once each team's timing is controlled.

The other drivers (part 3; plan approved November 25, 2026):

18. **One game-level model with the playoff race, a new arena, an
    expansion team, and a relocation** beside the star and calendar terms
    (`python/10_standings.py`, `python/11_drivers.py`, `R/drivers.R`).
    Chester's three choices of November 25, 2026: conference from a paced
    `LeagueStandingsV3` harvest (one request per league-season, cached in
    `data/raw/standings/`, run in Chester's shell); new arenas from a
    Wikipedia openings table (`reference/arena_openings.csv`, a second
    approved exception, with revision IDs); the star seasons as the sample.
    Written before any fit:
    - **Postseason line:** per league-season and seeding group (the
      conference; the whole WNBA from 2016), k = the teams in the playoff or
      play-in logs. Before each game, lineIn and lineOut are the k-th and
      (k + 1)-th largest wins minus losses to date. A team above lineOut is
      (W - L - lineOut) / 2 games inside; any other team
      (lineIn - (W - L)) / 2 games outside (0 in a tie at the line). **In
      the race:** 75% or more of the season played and within 3 games (NBA)
      or 2 (WNBA, about half the schedule). Terms `homeRace`, `roadRace`.
    - **New arena:** the arena opened, or reopened after a rebuild (the
      infobox `reopened` date), at most 365 days before the start of the
      team's first season there (October 1 NBA, May 15 WNBA; an arena that
      opened during that season counts). A renovation with no reopened date
      does not count (Oakland Arena 1997), nor does a late move into an
      older building (the Sparks into Staples Center in 2001). Terms
      `newArena1` (first season) and `newArena23` (second and third). Why
      the table: the V3 arena field lags moves around 2000 (the Mavericks'
      2001-02 games still say Reunion Arena, with crowds of 20,241).
    - **Expansion:** `expansion1` = a team ID's first season, or its first
      after a gap (Charlotte 2004, Portland 2026), except the New Orleans
      Hornets' 2002 ID, a move. **Relocation:** `relocation1` = that 2002
      move, or a city different from the previous season's standings city.
    - An expansion team's missing last season is 0.5; `expansion1` takes
      the difference.
    - Fixed effects: month, home franchise (not team-season: the drivers
      are team-season facts), and road team-season. A term with no games in
      a league's sample has no estimate. Home franchises, then road
      team-seasons, with every game censored leave, repeated.
    - Limit: one franchise effect over 30 seasons treats a market as
      stable; the arena and expansion terms compare a franchise with its
      own other seasons.
    - **After the gates, before reading any effect (November 25, 2026).**
      The first relocation list held two false moves: the Hornets' 2007
      return to New Orleans and the Clippers' 2015 standings city "LA".
      Rule added: a relocation is a city the team ID never had before, after
      the alias LA = Los Angeles. The 2005 Hornets (New Orleans/Oklahoma
      City) count, a new market. Six WNBA standings records differ from the
      logs for source reasons (one game missing from each 2007 and 2009
      pair of logs, and the 2018 Aces forfeit) and are named exceptions in
      the gate. Every row also counts its treated home team-seasons
      (`treatedClusters`): a cluster-robust interval on 1 to 4 clusters is
      not reliable, so any term with fewer than 10 is reported as
      descriptive, with no interval claim.

19. **The arena-boom test of the NBA sigma drop** (`python/12_sigma_arena.py`,
    `R/sigma_arena.R`). Chester's four choices of November 25, 2026: extend
    `reference/arena_openings.csv` back to 1984 (13 NBA rows, same Wikipedia
    exception and revision-ID method); one Tobit with a sigma equation;
    two scales; fixed windows. Written before any fit:
    - **Sample:** the NBA share sample of part 1, repeat tier only (as in
      `sigma-and-capacity-tier`), seasons 1989-93 (pre) and 2000-04 (post).
      The boom seasons 1994-99 leave.
    - **Movers:** one table row from 1989 to 2004, counted under the
      decision 18 rule, with first season 1994 to 1999. **Stayers:** no
      table row from 1989 to 2004. Both: the same team ID in every season
      1989-2004. Every other team leaves (a counted or uncounted move in
      the windows, such as Utah 1991 or Golden State's 1997 rebuild, or a
      team not in the league throughout). The lists are printed before the
      fit.
    - **Model:** a right-censored Tobit with sigma_i = exp(Z_i g), Z =
      intercept, post, mover, mover x post; the mean equation of the era
      model (record terms, day of week, season and home franchise effects).
      Home franchises with every game censored leave. Clusters: home
      team-season. The test is the ratio exp(g for mover x post), with a
      95% interval; the four cell sigmas get delta-method intervals.
    - **Scales:** share of capacity (censored at 1) and attendance in
      thousands (censored at the block's capacity). A drop for the movers
      on share but not on attendance means the larger denominator; a drop
      on both means steadier demand.
    - Limit: the stayers are few franchises, so the clusters (team-seasons)
      overstate the independent units; the lists are printed with the
      result.
    - **Amendment after the first fit (Chester, November 25, 2026).** The
      first fit gave each franchise one effect over both windows, so a
      team's change in demand level between the windows went into sigma
      (Boston sold out 99% of games before and 27% after). The era model
      that the sigma finding used is fit one era at a time, so the main
      model now has a franchise effect per window (`franchise_window`),
      with one base level per window (the full set is collinear with the
      season dummies). The first model stays as a sensitivity row
      (`franchise`). Chester chose this after seeing the first fit's
      ratio (0.77 on share).

20. **The kept-games model and the flag-tier censoring check**
    (`python/06_win_model.py` `kept()`, `R/win_model.R`,
    `output/win_model_kept.csv`). Closes the two "model work remaining"
    parts of review finding AT-4 (November 28, 2026). Chester's choices of
    November 29, 2026, made before any fit: model 1 stays the headline and
    the new fits are robustness rows, with the summary saying so if the
    era pattern changes; the flag check goes in the same change.
    - **Model 3, Tobit on log attendance** (`lib.log_outcome`): the model 1
      design and team-season clusters, with a censoring point per game.
      A repeat or flag block game at or above capacity is censored at log
      capacity; a bound block game is uncensored, as its capacity is
      unknown. `tobit_fit` already took a per-row censoring point.
      Samples: `tobit_log_est` (the model 1 games, so the comparison with
      `tobit_log_all` isolates the selection on one scale),
      `tobit_log_all` (every model game, bound blocks kept), and
      `tobit_log_all_maxcens` (a bound game at its block maximum censored
      there, for unseen sellouts in bound blocks). NBA `est` and `all` also
      by era, with later-minus-first differences in log points.
    - **Flag check, `tobit_share_flagcens`** (`lib.flag_outcome`): model 1
      with a game censored when share >= 1 or the sellout flag is 1, at
      min(share, 1); NBA full sample and 2009-25.
    - `bound_blocks` rows count the bound games (`n`), those at their
      block maximum (`censored`), and their team-seasons (`clusters`):
      NBA 8,696, 256, and 235. One NBA team-season has both a bound and an
      estimated block, so `tobit_log_all` has 234 more clusters, not 235.
    - **Result (November 29, 2026).** NBA this season per +10 points:
      +4.54% (3.76 to 5.33) on the model 1 games, +5.34% (4.60 to 6.07)
      with bound blocks kept, +5.35% with bound maxima censored. These
      equal the review's `m3.R` values. Last season: 3.84% and 3.72%.
      With every game, last minus this is -1.54% (-2.78 to -0.28); on the
      model 1 games it is not distinguishable from zero. The era fall
      holds with the bound games kept: 8.90%, 4.67%, 3.37%, last minus
      first -5.22 log points (-6.80 to -3.63), against -4.30 (-6.16 to
      -2.44) on the model 1 games, so the bound games do not explain it.
      Flag check: 3.48 points (2.91 to 4.04) for the full sample against
      model 1's 3.22, and 2.66 (2.10 to 3.21) for 2009-25 against 2.23;
      the last era still sits below the first era's interval (3.74 to
      6.11). WNBA: +2.84% (1.50 to 4.20) with every game, +0.33% (-1.06
      to +1.74) on the 515 model 1 games.
21. **The within-season split of the two records** (`python/06_win_model.py`
    `phases()`, `R/win_model.R`, `output/win_model_phase.csv`). Chester's
    choice of November 30, 2026 (plan approved, thirds), fixed before any
    fit was read.
    - **Phase** of a home game (`lib.phase_index`): early when fewer than a
      third of the home team's season games came before it
      (`3 * priorGames < seasonGames`), middle when fewer than two thirds,
      late otherwise. Integer arithmetic, so an exact third goes to the
      later phase. The PRIOR_MIN rule still applies, so early starts at
      the sixth game.
    - **Design** (`lib.phase_design`): the model 1 design with
      `winPctToDate` and `lastWinPct` each replaced by one term per phase,
      plus middle and late main effects. Team and season effects and the
      day dummies are unchanged.
    - **Fits:** model 1 (Tobit on share), NBA and WNBA; model 2 (OLS on log
      attendance), WNBA. Team-season clusters. The WNBA model 1 sample is
      515 games, so its phase rows are reported but not read.
    - **Reported:** per phase, the two win terms and last minus this; the
      test is late minus early for each of the three (full covariance).
      The "stand-in" reading predicts last season's term falls and this
      season's rises from early to late. Early records rest on few games,
      so part of a low early this-season term is noise in the record,
      which is that reading's own mechanism, not a separate effect.
    - **Result (November 30, 2026).** NBA, points of capacity per +10
      points: first third, this season 1.83 (1.36 to 2.31) and last
      season 3.52 (2.85 to 4.18); last third, 5.02 (4.29 to 5.75) and
      2.00 (1.30 to 2.70). Last minus this goes from +1.68 to -3.02; late
      minus early -4.70 (-5.77 to -3.63). WNBA model 2: -4.16% (-6.53 to
      -1.72), same direction. Finding: working notes, not published.

## Second review fixes (December 25, 2026)

An outside review and a verifier confirmed four findings and four minor
ones. Each was checked against `output/` before any edit. Wording only:
no model, sample, or table changed.

1. "WNBA capacities are mostly unknown before 2022" was wrong:
   non-secondary WNBA blocks with a repeat or flag estimate number 2 of 12
   in 2022 and 3 of 12 in 2023, then 10 of 12 in 2024
   (`output/capacity.csv`). The story, `CLAUDE.md`, and the approval note
   above decision 13 now say 2024 (the note keeps its original text and
   gains a dated correction).
2. The WNBA Tobit sample of 515 games is only 2024 to 2026, the seasons
   with five or more teams with a capacity estimate (`lib.SHARE_TEAMS_MIN`).
   The story now names the window and the rule.
3. The opening and the first takeaway said last season's record trails
   by the end of a season in both leagues. In the WNBA the late gap is
   -0.70% (-3.92% to +2.63%) in `output/win_model_phase.csv`, so the
   trailing claim is now limited to the NBA, and "about as much" is
   limited to the main models (the kept-games NBA model gives this
   season's record the edge, as the body already said).
4. "Sold out every road game" for a floor team holds only in the model's
   sample (road games in arenas with a capacity estimate). The story, the
   fig3 caption, and the fig3 legend (`python/13_figures.py`) now say so.
5. (minor) "Where no attendance number repeats" became "where the data
   give no capacity estimate": 5 NBA bound blocks have a repeated value
   below the p90 guard.
6. (minor) The fig1 caption now says the model assumes a smooth curve
   instead of presenting "no point where it jumps" as a finding.
7. (minor) The new-arena paragraph named WNBA expansion as too rare, but
   it has 13 treated team-seasons, above decision 18's 10. It now reports
   +13.1% (-6.5% to +36.7%) from `output/drivers.csv`, and names the NBA
   terms (1 and 4) and WNBA relocation (3) as the rare ones.
8. (minor) Player-team attributions have no source: a `DATA_SOURCES.md`
   row now marks them general knowledge, unverified. "Teams curtain off
   seats by season" became a reading of the data (the estimates for the
   same WNBA arena change from season to season).

### Second review fixes, round 2

A checker found three problems in the fixes above. Each was checked
against `output/` first. Wording only, no table changed.

1. Item 8 overgeneralized: of 13 WNBA arenas with two or more seasons
   with a repeat or flag estimate in `output/capacity.csv`, 7 change and
   6 keep one value. The story and `CLAUDE.md` now say "several WNBA
   arenas".
2. "About as much" in the WNBA main model read an interval as
   equivalence: last minus this is +1.93% (-0.90% to +4.85%) in
   `output/win_model.csv`, and the upper end exceeds either effect. The
   opening and the first takeaway now keep "about as much" for the NBA
   (-0.27 points, -1.26 to +0.71) and say only that neither record is
   shown to matter more in the WNBA.
3. The first takeaway implied the WNBA turn is not clear. The late minus
   early change in last minus this is -4.16% (-6.53% to -1.72%) in
   `output/win_model_phase.csv`, so the takeaway now says it turns in both
   leagues, and only the WNBA late level is not distinguishable from zero.

## Open design choices

To settle in plan mode before the step that needs each one:

- None open.

## Data checks

- Harvest cache (`01_harvest.py --check`): every file reads, no stray
  `.part` file.
- Game logs (`lib.log_problems`): two rows per game, at most one home row,
  the season from the game ID equal to the file's `SEASON_ID`.
- Game table (`02_games.py --check`): reproduces; on every non-neutral
  record the V3 home and road teams equal the log's; every game with no
  home row in the log has V3 `isNeutral` true.
- Reconcile (`03_reconcile.py`): `data/games.csv` against R's
  `data/games_r.csv`, cell by cell within 1e-9, and the same for the step
  3 and step 4 tables.
- Capacity (`05_capacity.py --check`): `output/capacity.csv` and
  `output/capacity_wikipedia.csv` reproduce.
- Capacity: a game with no V3 `arenaId` (arena "tbd": the Tokyo openers
  of 1992, 1994, and 1996, and one Toronto game of December 26, 1996) is
  its own block, so it is `secondary` under decision 13. Python once
  failed to sort the missing ID (November 12, 2026); both languages test
  it now.
- Win model (`06_win_model.py --check`): the four model tables reproduce;
  a fit stops on any missing or infinite input (a missing record once
  turned a fit into NaN with no error).
- Road draw (`07_road_draw.py --check`): the two tables reproduce; the
  NBA draws of a season sum to zero over the finite rows; the profile
  bound and the sum-to-zero contrast are tested on hand fixtures in both
  languages.
