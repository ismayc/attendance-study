# The star absence functions in R/functions.R against the same fixtures as
# tests/python/test_star.py (see its docstring for the season fixture).
# Day 7 has a known and a surprise absence on one side: it caught the
# summarise masking bug of November 25, 2026.

ATT_ROOT <- file.path("..", "..")
source(file.path("..", "..", "R", "functions.R"))

DAYS <- 1:9
gid <- function(d) sprintf("10224000%02d", d)

season_games <- function() {
  tibble::tibble(gameId = gid(DAYS), league = "wnba", season = 2024L,
                 gameDate = sprintf("2024-06-%02d", DAYS),
                 homeTeamId = ifelse(DAYS %% 2 == 1, 1, 2), roadTeamId = ifelse(DAYS %% 2 == 1, 2, 1))
}

season_events <- function() {
  rows <- list()
  ev <- function(d, team, person, action, desc) {
    home <- if (d %% 2 == 1) 1 else 2
    rows[[length(rows) + 1]] <<- tibble::tibble(gameId = gid(d), actionType = action, personId = person,
                                                teamId = team, description = desc, home_id = home,
                                                away_id = 3 - home)
  }
  for (d in DAYS) {
    if (d %in% c(1:5, 8)) {
      ev(d, 1, 10, "Made Shot", "Ten Jump Shot (18 PTS)")
      ev(d, 1, 10, "Free Throw", "Ten Free Throw 1 of 2 (20 PTS)")
      ev(d, 1, 10, "Free Throw", "MISS Ten Free Throw 2 of 2")
    }
    if (d == 9) ev(d, 1, 10, "Foul", "Ten T.FOUL (P0.T1)")
    if (d <= 5) ev(d, 1, 30, "Made Shot", "Thirty Layup (12 PTS)")
    if (d >= 7) ev(d, 2, 30, "Made Shot", "Thirty Layup (12 PTS)")
    if (d <= 4) ev(d, 2, 40, "Made Shot", "Forty Dunk (30 PTS)")
    ev(d, 2, 50, "Rebound", "Fifty REBOUND (Off:0 Def:1)")
    if (d != 7) ev(d, 1, 60, "Made Shot", "Sixty Layup (2 PTS)")
    ev(d, 0, 287, "Foul", "Staff foul")
  }
  bind_rows(rows)
}

test_that("player games: points and filters", {
  pg <- player_games(season_events())
  expect_false(287 %in% pg$personId)
  ten <- pg |> filter(personId == 10)
  expect_equal(ten$gameId, gid(c(1:5, 8)))
  expect_equal(ten$pts, rep(20L, 6))
  expect_equal(pg$pts[pg$personId == 50], rep(0L, 9))
})

test_that("pts takes the first running total", {
  e <- tibble::tibble(gameId = "g", actionType = "Made Shot", personId = 7, teamId = 1,
                      description = "Seven Dunk (4 PTS) (Other 9 PTS)", home_id = 1, away_id = 2)
  expect_equal(player_games(e)$pts, 4L)
})

test_that("team games: previous date", {
  pg <- player_games(season_events())
  tg <- team_games(season_games(), unique(pg$gameId))
  a <- tg |> filter(teamId == 1) |> arrange(gameDate)
  expect_true(is.na(a$prevDate[1]))
  expect_equal(a$prevDate[7], as.Date("2024-06-06"))
})

test_that("star game variables by hand", {
  pg <- player_games(season_events())
  tg <- team_games(season_games(), unique(pg$gameId))
  v <- star_game_vars(pg, tg)
  want <- list(`6` = c(1, 2, 0, 0, 0, 1), `7` = c(2, 2, 1, 1, 0, 0), `8` = c(2, 2, 0, 0, 0, 0),
               `9` = c(2, 2, 0, 1, 0, 0))
  for (d in DAYS) {
    got <- as.numeric(unlist(v[v$gameId == gid(d), STAR_VARS]))
    exp <- if (is.null(want[[as.character(d)]])) rep(0, 6) else want[[as.character(d)]]
    expect_equal(got, exp, label = paste("day", d))
  }
})

test_that("stars to date: floor, ties, and cutoff", {
  rows <- list()
  for (d in 1:6) {
    rows[[length(rows) + 1]] <- tibble::tibble(day = d, personId = c(5, 7), pts = 10)
    if (d <= 5) rows[[length(rows) + 1]] <- tibble::tibble(day = d, personId = 3, pts = 10)
    if (d <= 4) rows[[length(rows) + 1]] <- tibble::tibble(day = d, personId = 1, pts = 40)
  }
  apps <- bind_rows(rows) |>
    transmute(league = "wnba", season = 2024L, gameDate = as.Date("2024-05-31") + day, personId, pts)
  dates <- tibble::tibble(league = "wnba", season = 2024L, gameDate = as.Date("2024-06-07"))
  expect_equal(stars_to_date(apps, dates)$personId, c(5, 7, 3))
  old <- STAR_TOP
  STAR_TOP[["wnba"]] <<- 2L
  on.exit(STAR_TOP <<- old)
  expect_equal(stars_to_date(apps, dates)$personId, c(5, 7))
})

test_that("nested dummies drop one level per season", {
  f <- tibble::tibble(season = c(1, 1, 1, 2, 2), r = c(11, 12, 13, 21, 22))
  D <- nested_dummies(f, "r", "season")
  expect_equal(colnames(D), c("r_12", "r_13", "r_22"))
  expect_equal(unname(D), rbind(c(0, 0, 0), c(1, 0, 0), c(0, 1, 0), c(0, 0, 0), c(0, 0, 1)))
  expect_equal(qr(cbind(1, D))$rank, 4)
})

test_that("team trend: one slope per unit", {
  f <- tibble::tibble(league = c(rep("wnba", 4), "nba"), season = c(2024, 2024, 2024, 2025, 2024),
                      gameDate = c("2024-05-15", "2024-06-14", "2024-07-14", "2025-05-20", "2024-10-22"),
                      u = c(1, 2, 1, 3, 4))
  D <- team_trend(f, "u")
  expect_equal(colnames(D), c("trend_1", "trend_2", "trend_3", "trend_4"))
  expect_equal(unname(D), rbind(c(0, 0, 0, 0), c(0, 1, 0, 0), c(2, 0, 0, 0), c(0, 0, 0, 0), c(0, 0, 0, 0)))
})

resp <- function(utc, zone, state = "") {
  list(boxScoreSummary = list(gameTimeUTC = utc, arena = list(arenaTimezone = zone, arenaState = state)))
}

test_that("local hour: zones and daylight saving", {
  expect_equal(local_hour(resp("2024-07-10T02:00:00Z", "Mountain", "AZ")), 19L)
  expect_equal(local_hour(resp("2024-07-10T02:00:00Z", "Mountain", "CO")), 20L)
  expect_equal(local_hour(resp("2024-01-10T00:30:00Z", "Eastern")), 19L)
  expect_equal(local_hour(resp("2024-07-14T19:00:00Z", "Pacific")), 12L)
  expect_true(is.na(local_hour(resp("2024-01-11T20:00:00Z", ""))))
  expect_true(is.na(local_hour(list(boxScoreSummary = NULL))))
})

test_that("home games left", {
  g <- tibble::tibble(gameId = c("a", "b", "c", "d", "e"), league = "wnba", season = 2024L,
                      gameDate = c("2024-06-01", "2024-06-03", "2024-06-02", "2024-06-04", "2024-06-05"),
                      homeTeamId = c(1, 1, 1, 2, 1), neutral = c(FALSE, FALSE, FALSE, FALSE, TRUE))
  left <- home_games_left(g)
  expect_equal(setNames(left$homeGamesLeft, left$gameId)[c("a", "c", "b", "d")], c(a = 2L, c = 1L, b = 0L, d = 0L))
  expect_false("e" %in% left$gameId)
})
