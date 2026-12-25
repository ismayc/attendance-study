# Does winning fill the arena, and what else does?

Winning sells tickets, the saying goes. This study measures how much, in
the NBA and the WNBA, and what else moves a game's crowd: the visiting
team, a star's absence, the day and the date, a playoff race, and a new
arena. It covers 55,602 regular-season games, every NBA season from
1983-84 to 2025-26 and every WNBA season from 1997 to 2026, 53,992 of
them with an attendance count. The short answer: winning fills seats.
Over a whole season, last season's record matters about as much as this
season's in the NBA, and in the WNBA neither is shown to matter more. It
leads early in a season in
both leagues; by the end of an NBA season it trails, and in the WNBA the
late gap is not distinguishable from zero. A few visiting teams fill
other teams' arenas, and a playoff race shows no detectable effect
beyond the record that made it.

## How a sold-out arena hides demand

A sellout tells you demand was at least the size of the building, not how
far past it demand went. A team that sells every seat at 40-42 and at
60-22 looks equally popular in the attendance column. So the NBA models
treat a sellout as a floor, not a value: they estimate the share of
capacity a game would have drawn with unlimited seats (a censored
regression, the Tobit model). Effects are in points of capacity, so +3
means demand rose by 3% of the arena's seats.

No public source gives an arena's capacity by season, so the study
derives it from the data: a team that sells out reports the same number
again and again, and that repeated number is the capacity. Seasons where
the data give no capacity estimate give only a lower bound and stay out
of the share models. WNBA capacities are mostly unknown before 2024, and
the estimates for several WNBA arenas change from season to season, so
the WNBA models use the log of attendance and report effects in percent
instead.

Every estimate has a 95% interval that allows for games of the same team
and season to move together. Demand can also carry over from one season
to the next inside a franchise. Clustered by franchise instead, the NBA
effect of this season's record keeps nearly the same interval (2.7 to
3.8), but last season's widens to 2.1 to 3.8 and Saturday's to 7.8 to
11.4. Every table is computed twice, in Python and in R, and the two
agree on every cell.

## Winning fills seats, and last season counts too

In the NBA, each +10 points of win percentage this season (a .500 team
playing .600 ball) adds 3.2 points of capacity (2.7 to 3.8). Last season's record adds almost as much: 2.9
points (2.3 to 3.6) per +10 points. The difference between the two,
-0.3 points (-1.3 to +0.7), is not distinguishable from zero in this
data. One reading: fans buy on reputation as well as form, and many
tickets sell before a season's record exists. Another: early in a
season the record to date rests on a few games, so last season's record
stands in for team quality until this season's settles.

### Early in a season, last season counts more

That season average hides a change inside the season. Split each home
team's season into thirds by the games it has played, and the two
records trade places. Per +10 points, in the first third, last season's
record is worth 3.5 points of capacity (2.9 to 4.2) and this season's
is worth 1.8 (1.4 to 2.3): last season's leads by 1.7 points (0.7
to 2.7). In the last third, this season's record adds 5.0 points (4.3
to 5.8) and last season's adds 2.0 (1.3 to 2.7), so last season's lead
is now -3.0 points (-4.3 to -1.8). From the first third to the last,
that lead changes by -4.7 points (-5.8 to -3.6), a clear change.

This fits the second reading above. A record over a few games says
little about a team, so early demand follows last season. Part of the
low early effect of this season's record is that noise in a short
record, which is the same reading in other words, not a separate cause.
The WNBA log-attendance model shows the same turn: last season's lead
of 3.6% (0.8% to 6.5%) in the first third becomes -0.7% (-3.9% to
+2.6%) in the last, a change of -4.2% (-6.5% to -1.7%). The 515 WNBA
games in the sellout-aware model are too few to split this way.

{{fig:fig5_phase_split_py|The effect of +10 points of each record on NBA demand in each third of the home team's season, with 95% intervals. Last season's record leads in the first third; this season's leads in the last.}}

In sellouts, for a team whose record last season was .500: the model
gives a 29% chance of a sellout at a .200 record, 51% at .500, and 73%
at .800. The day of the week matters more than a modest change in record: a
Saturday game adds 9.6 points over a Monday to Thursday game.

{{fig:fig1_sellout_curve_py|The model's chance of an NBA sellout at each record this season, with last season's record held at .500. The band is the 95% interval. A better record raises the chance steadily. The model assumes a smooth curve, so it cannot show a point where the chance jumps.}}

In the WNBA, each +10 points of this season's record adds 2.3% to
attendance (0.9 to 3.8), and +10 points of last season's record adds
4.3% (2.2 to 6.4). Last season's estimate is the larger one, but the gap
between the two, 1.9% (-0.9% to +4.8%), is not distinguishable from zero
in this data, so neither record is shown to matter more. These WNBA
models use the log of attendance and do not treat a sellout as a floor.
WNBA sellouts are common in recent seasons, which can shrink these
effects. The sellout-aware (Tobit) model is possible only on 515 WNBA
games from 2024 to 2026, the seasons in which five or more teams have a
capacity estimate. It gives +0.6 points of capacity for this season's
record (-0.7 to +1.9).

### The effect shrank, and so did the spread

The NBA effect of this season's record fell across three eras: +4.9
points per +10 in 1983-84 to 1994-95, +3.3 in 1995-96 to 2008-09, and
+2.2 from 2009-10 on. The fall from the first era to the last is 2.7
points (1.4 to 4.0). The eras do not use quite the same capacity rule:
only the last era has arenas whose capacity is the median of the
team's flagged sellouts, which leaves about half of those sellouts
uncensored, below the floor. That can understate the last era's effect.
A check that treats every flagged sellout as a floor at its own share
gives +2.7 points in the last era (2.1 to 3.2) instead of +2.2. The fall
may be a little smaller than shown, but that interval stays below the
first era's (3.7 to 6.1).

But the spread of demand fell with it. The typical game-to-game swing in
demand that the model does not explain went from 19.9 points of capacity
to 14.0 and then 11.3. Measured against that spread, the effect of
winning changes much less: 0.25, 0.24, and 0.20 of a typical swing per
+10 points. The change from the first era to the last, -0.05 (-0.12 to
+0.02), is not distinguishable from zero in this data, though the
interval allows a drop of up to about half. NBA crowds have become
steadier, and winning moves a steadier crowd less in raw seats.

{{fig:fig2_era_effect_py|The effect of this season's record in each NBA era, with its 95% interval, and the era's sigma (the typical unexplained swing in demand) in parentheses. The effect and the spread fall together.}}

### The games the share model leaves out

The share model needs a capacity estimate, so it leaves out 8,696 NBA
games in 235 team-seasons where the data give no capacity estimate. Those
teams had weaker records. A second model, on the log of attendance,
keeps them: where capacity is known, a game at or above it counts as a
floor; the other games count as they are. On the share model's games,
each +10 points of this season's record raises attendance by 4.5% (3.8
to 5.3). With the left-out games kept, it raises attendance by 5.3% (4.6
to 6.1). The two estimates share most of their games, and the study does
not test the gap between them. Leaving the games out, if anything, makes
the published effect smaller, not larger. Counting the
256 left-out games at their arena's highest attendance as floors gives
5.3% (4.6 to 6.1) again.

Last season's record barely moves: 3.8% (3.0 to 4.7) on the share
model's games and 3.7% (2.9 to 4.6) with every game. With every game,
this season's record does matter more: last season's effect minus this
season's is -1.5% (-2.8% to -0.3%). On the share model's games alone,
that gap is not distinguishable from zero.

The left-out games do not explain the fall across eras. With them kept,
this season's effect is +8.9% in 1983-84 to 1994-95, +4.7% in 1995-96
to 2008-09, and +3.4% from 2009-10 on. From the first era to the last,
the effect drops by 5.2 log points (3.6 to 6.8), against 4.3 (2.4 to 6.2) on the
share model's games. A log point is about one percent at this size.

One candidate for the steadier crowds is the arena boom of the 1990s.
The 13 teams that moved into a new arena from 1994 to 1999 saw their
spread fall from 18.8 to 14.6 points (the later value rests on the 10 of
them with games in the later window), while 4 teams that stayed in one
arena went from 15.7 to 16.3. The movers' spread fell about 25% more,
but the interval for that difference (0.52 to 1.07 as a ratio) includes
no difference at all, so the arena boom remains a candidate, not a
finding. Season tickets and changes in how teams count attendance are the
other candidates, and neither can be tested with this data.

{{fig:fig4_sigma_arena_py|Sigma before and after the 1994-99 arena moves, with 95% intervals. The movers' spread falls and the stayers' does not, but the stayer group is small and the intervals overlap.}}

## The road draw: who fills other teams' arenas

Some visitors sell tickets. With each home team's own pull and the day
held fixed, the study measures how much demand each visiting team adds,
season by season, against the league's average visitor.

The list reads like a history of the league's stars. In the NBA:
Magic's 1985-86 Lakers added 48.0 points of capacity on the road, Bird's
1984-85 Celtics 45.8, and Jordan's 1992-93 Bulls 48.0. Jordan's return
with the 2001-02 Wizards added 42.3 points (34.4 to 50.3). Some visitors sold
out every road game in the model's sample, which keeps only road games in
arenas with a capacity estimate, so the study can give only a floor for
them: the 1995-96 Bulls at least 39.8 points. A season whose top visitor has only a floor may hide
a larger draw, and so can a floor team that sits below another team's
estimate in the same season.

Each season's road draws come from a fit on that season alone, so their
intervals rest on that season's home team-seasons as clusters, fewer
than the number of team effects being estimated. Read them as
approximate: for some teams they are narrower than a model-based
interval would be.

{{fig:fig3_road_draw_py|The visiting team that added the most demand in each NBA season, in points of capacity over the average visitor. The orange points, left to right, are Bird's 1984-85 Celtics, Magic's 1985-86 Lakers, Jordan's 1992-93 Bulls and 2001-02 Wizards, LeBron's 2008-09 Cavaliers, Curry's 2016-17 Warriors, and LeBron's 2018-19 Lakers. An open triangle marks a season whose top value is only a floor (that team sold out every road game in the model's sample), so the true peak that season may be higher; several of these fall in the 1990s. The peaks fall as the spread of demand narrows, but the floors make the 1990s look lower than they may have been. Hover for each season's team.}}

In the WNBA, the 2024 Indiana Fever, Caitlin Clark's first season, added
89% to road attendance (29% to 178%), the largest WNBA draw in the
study. Several home teams moved Fever games to larger arenas, and those moves count as part of the draw. The Fever still added
54% in 2025 and 40% in 2026.

A winning visitor helps too, but less than winning at home: each +10
points of the visitor's record adds 1.74 points of NBA capacity (1.60 to
1.89), about half the home team's own effect. In the WNBA the visitor's
record adds 0.82% (0.39 to 1.24).

## Stars, the calendar, and the rest

**A known star absence costs a little.** Stars are the league's 25 top
scorers to date (10 in the WNBA), from 1996-97 on in the NBA, so many
teams have no star on a given night. An absence counts as known when the
star also missed the team's previous game, a stand-in for what buyers
knew, not a measure of it. An NBA home star out with notice costs about
1.0 point of capacity (0.3 to 1.7), and a road star out with notice
about the same, 1.0 (0.5 to 1.5). A surprise absence has no clear
effect. The known-minus-surprise difference is clear for road stars,
-1.2 points (-2.0 to -0.4), but not for home stars, -0.6 (-1.4 to
+0.3). The NBA sign depends on the month-of-season controls, which were
added after the first fit: without them, a known home star absence is
+0.6 points (-0.1 to +1.3). Nothing in the model says why a star sat,
such as rest or a lost season. In the WNBA, a known home star absence at first
seemed to add 4.6% to attendance, but crowds were already high in the
games just before the star sat, late in the season. With each team's own
trend through the season in the model, the effect is 3.4% with an
interval from -0.8% to +7.7%: no clear effect.

**The calendar matters more than the race.** The final home game of the
season adds 4.1 points of NBA capacity and 16.7% of WNBA attendance. A
WNBA day game draws 28.4% more than an evening game. The data have no
promotion field, and some day games are camp or school-day promotions
with group tickets (not checked here), so part of that gap may be the
promotion rather than the start time. A playoff race, by contrast, shows
no detectable effect beyond the record that put the team in it: the NBA
home-race effect is -0.1 points (-1.5 to +1.4), an interval that cannot
rule out an effect the size of a star absence, and the WNBA effect is
near zero (-4.9% to +5.1%).

**A new NBA arena may add a few points of capacity** in its second and
third seasons, compared with the same franchise's other seasons: 3.9
points (0.1 to 7.7). The lower end is close to zero, and this is one of
many driver and star terms tested, so it is the least certain result
here. A new arena also changes the capacity that share is measured
against. The first season is similar but less certain, 3.8 points (-1.8
to 9.4). NBA expansion teams and relocations happen too rarely in this
period (1 and 4 team-seasons) to give a reliable number, and so do WNBA
relocations (3), so the study describes them and does not estimate them.
WNBA expansion teams, with 13 team-seasons, give +13.1% (-6.5% to
+36.7%), not distinguishable from zero.

## Limits

- Attendance is tickets distributed, not people in seats, and each team
  and era counts it its own way.
- Capacity is derived from repeated sellout numbers, not looked up. Team
  and season effects absorb most differences in counting rules, but not
  all of them.
- The share models leave out arena seasons where the data give no
  capacity estimate. Those tend to be weaker teams with fewer sellouts, so the
  record effects come mostly from the upper part of the record range. The
  log-attendance model that keeps those games gives a larger effect of
  this season's record (see "The games the share model leaves out"), so
  the published share effects are likely conservative. That model cannot
  treat a left-out game as a sellout, because its capacity is unknown.
- Ticket prices are not in the data. A team that raises prices after a
  good season trades seats for revenue, and this study sees only seats.
- The pandemic seasons with capped or no crowds (NBA 2020-21, WNBA 2020
  and 2021) are out, as is every game with no attendance count. The WNBA
  has no attendance in 1997, 2002, and 2003.
- These are observational estimates. A team that builds a new arena or
  signs a star also differs in other ways, and the models hold fixed
  only what the data record.

## What a team can use from this

- Averaged over a season, last season's record carries about as much
  weight as this season's in the NBA, and in the WNBA neither is shown to
  weigh more. It weighs most in the first third, and it turns in both
  leagues: in the NBA it trails in the last third, and in the WNBA the
  late gap is not distinguishable from zero. A team coming off a bad year starts
  the next one behind, and a winning start closes the gap as the season
  goes on.
- Promote the visitors and the dates that sell: the star teams, the
  weekend, the final home game, and, in the WNBA, the day games (part of
  their pull may come from group promotions).
- A star's absence known in advance costs about a point of capacity.
  A playoff race shows no detectable bump beyond what the winning
  already brought.
