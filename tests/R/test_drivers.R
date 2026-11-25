# The part 3 driver functions in R/functions.R against the same fixtures as
# tests/python/test_drivers.py (see its docstring).

ATT_ROOT <- file.path("..", "..")
source(file.path("..", "..", "R", "functions.R"))

DAYS <- list(c(1, 1, 2), c(1, 3, 4), c(2, 1, 3), c(2, 2, 4), c(3, 1, 4), c(3, 3, 2), c(4, 1, 2), c(4, 3, 4))

race_records <- function() {
  r <- bind_rows(lapply(seq_along(DAYS), function(i) {
    x <- DAYS[[i]]
    tibble::tibble(gameId = paste0("g", i - 1), teamId = c(x[2], x[3]), day = x[1], win = c(1L, 0L))
  }))
  r |> mutate(league = "wnba", season = 2010L, gameDate = as.Date("2010-05-31") + day) |>
    arrange(teamId, day) |> group_by(teamId) |> mutate(priorGames = row_number() - 1L) |> ungroup() |>
    mutate(seasonGames = 4L) |> select(-day)
}

groups <- function() {
  st <- tibble::tibble(league = "wnba", season = 2010L, teamId = c(1, 2, 3, 4), conference = "East")
  race_groups(st, tibble::tibble(league = "wnba", season = 2010L, teamId = c(1, 3)))
}

test_that("race groups and the league-wide rule", {
  g <- groups()
  expect_equal(g$k, rep(2L, 4)); expect_equal(unique(g$grp), "East")
  st <- tibble::tibble(league = c("wnba", "wnba", "nba"), season = 2016L, teamId = c(1, 2, 3),
                       conference = c("East", "West", "East"))
  g <- race_groups(st, tibble::tibble(league = "wnba", season = 2016L, teamId = c(1, 2))) |> arrange(teamId)
  expect_equal(g$grp, c("League", "League", "East")); expect_equal(g$k, c(2L, 2L, 0L))
})

test_that("race variables by hand", {
  r <- race_records()
  v <- race_vars(r, distinct(r, league, season, gameDate), groups()) |>
    inner_join(r |> select(gameId, teamId, gameDate), by = c("gameId", "teamId"))
  d2 <- v |> filter(gameDate == as.Date("2010-06-02")) |> arrange(teamId)
  expect_equal(d2$gamesFromLine, c(1, 1, 1, 1))
  d4 <- v |> filter(gameDate == as.Date("2010-06-04")) |> arrange(teamId)
  expect_equal(d4$gamesFromLine, c(2, 1, 1, 2))
  expect_equal(d4$inRace, rep(1L, 4))
  expect_equal(sum(v$inRace[v$gameDate < as.Date("2010-06-04")]), 0L)
})

test_that("a tie at the line", {
  r <- tibble::tibble(gameId = c("a", "a", "b", "b", "c", "c"), teamId = c(1, 2, 1, 2, 1, 2),
                      day = c(1, 1, 2, 2, 3, 3), win = c(1L, 0L, 0L, 1L, 1L, 0L)) |>
    mutate(league = "nba", season = 2000L, gameDate = as.Date("2000-10-31") + day, seasonGames = 3L) |>
    arrange(teamId, day) |> group_by(teamId) |> mutate(priorGames = row_number() - 1L) |> ungroup() |> select(-day)
  st <- tibble::tibble(league = "nba", season = 2000L, teamId = c(1, 2), conference = "West")
  g <- race_groups(st, tibble::tibble(league = "nba", season = 2000L, teamId = 1))
  v <- race_vars(r, distinct(r, league, season, gameDate), g) |> filter(gameId == "c")
  expect_equal(v$gamesFromLine, c(0, 0))
  expect_equal(v$inRace, c(0L, 0L))
})

test_that("the new arena rule", {
  o <- tibble::tibble(league = c("nba", "nba", "wnba", "wnba", "nba"), teamId = c(10, 20, 30, 40, 50),
                      opened = c("1999-12-31", "1966-11-09", "1999-10-17", "1962-04-21", "2001-07-17"),
                      reopened = c(NA, NA, NA, "2021-10-19", NA), firstSeason = c(1999, 1997, 2001, 2022, 2001))
  a <- new_arenas(o)
  expect_equal(a$teamId, c(10, 40, 50)); expect_equal(a$firstSeason, c(1999L, 2022L, 2001L))
})

test_that("arena variables", {
  a <- tibble::tibble(league = "nba", teamId = c(7, 7), firstSeason = c(1995L, 2004L))
  f <- tibble::tibble(league = "nba", season = c(1995L, 1996L, 1997L, 1998L, 2004L, 2006L), homeTeamId = 7)
  out <- arena_vars(f, a) |> arrange(season)
  expect_equal(out$newArena1, c(1L, 0L, 0L, 0L, 1L, 0L))
  expect_equal(out$newArena23, c(0L, 1L, 1L, 0L, 0L, 1L))
})

test_that("expansion and relocation", {
  p <- tibble::tibble(league = "nba",
                      teamId = c(1610612766, 1610612766, 1610612740, 1610612740, 1610612760, 1610612760, 1610612760),
                      season = c(2001L, 2004L, 2002L, 2003L, 2007L, 2008L, 2009L),
                      teamCity = c("Charlotte", "Charlotte", "New Orleans", "New Orleans", "Seattle", "Oklahoma City", NA))
  t <- team_seasons(p)
  at <- function(id, s) unlist(t[t$teamId == id & t$season == s, c("expansion1", "relocation1")], use.names = FALSE)
  expect_equal(at(1610612766, 2004L), c(1L, 0L))
  expect_equal(at(1610612740, 2002L), c(0L, 1L))
  expect_equal(at(1610612760, 2008L), c(0L, 1L))
  expect_equal(at(1610612760, 2009L), c(0L, 0L))
  expect_equal(at(1610612740, 2003L), c(0L, 0L))
})

test_that("a return and a city alias are no move", {
  p <- tibble::tibble(league = "nba", teamId = c(rep(1610612740, 4), rep(1610612746, 2)),
                      season = c(2004L, 2005L, 2006L, 2007L, 2014L, 2015L),
                      teamCity = c("New Orleans", "New Orleans/Oklahoma City", "New Orleans/Oklahoma City",
                                   "New Orleans", "Los Angeles", "LA"))
  t <- team_seasons(p)
  at <- function(id, s) t$relocation1[t$teamId == id & t$season == s]
  expect_equal(at(1610612740, 2005L), 1L)
  expect_equal(at(1610612740, 2007L), 0L)
  expect_equal(at(1610612746, 2015L), 0L)
})
