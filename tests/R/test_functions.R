# R/functions.R against the same fixtures as tests/python/test_lib.py.
# Run from tests/R:  Rscript -e 'testthat::test_dir(".")'

ATT_ROOT <- file.path("..", "..")
source(file.path("..", "..", "R", "functions.R"))

BOS <- 1610612738; NYK <- 1610612752; ORL <- 1610612753; MEM <- 1610612763

logs <- function() {
  tibble::tribble(
    ~SEASON_ID, ~TEAM_ID, ~TEAM_ABBREVIATION, ~GAME_ID, ~GAME_DATE, ~MATCHUP, ~WL,
    "22024", as.character(BOS), "BOS", "0022400001", "2024-10-22", "BOS vs. NYK", "W",
    "22024", as.character(NYK), "NYK", "0022400001", "2024-10-22", "NYK @ BOS", "L",
    "22025", as.character(ORL), "ORL", "0022500578", "2026-01-15", "ORL @ MEM", "W",
    "22025", as.character(MEM), "MEM", "0022500578", "2026-01-15", "MEM @ ORL", "L"
  )
}

v3 <- function(...) {
  base <- list(gameId = "0022400001", homeTeamId = BOS, awayTeamId = NYK, isNeutral = FALSE,
               attendance = 19156L, sellout = 1L, gameTimeUTC = "2024-10-22T23:30:00Z",
               arena = list(arenaId = 17L, arenaName = "TD Garden"))
  over <- list(...)
  for (k in names(over)) base[k] <- list(over[[k]])
  list(meta = list(version = 1L), boxScoreSummary = base)
}

test_that("league and season come from the game ID", {
  expect_equal(league_from_game_id("0022400001"), "nba")
  expect_equal(league_from_game_id("1022400001"), "wnba")
  expect_equal(season_from_game_id("0022500147"), 2025L)
  expect_equal(season_from_game_id("1029700001"), 1997L)
  expect_equal(season_from_game_id("1029900001"), 1999L)
  expect_equal(season_from_game_id("0028300001"), 1983L)
  expect_equal(season_from_game_id("0020500001"), 2005L)
  expect_equal(season_from_game_id("0024600001"), 1946L)
  expect_error(league_from_game_id("2022400001"))
})

test_that("log_path names the file by its end year for the NBA", {
  expect_equal(basename(log_path("nba", 2025)), "nba_2026_rs.csv")
  expect_equal(basename(log_path("wnba", 2024)), "wnba_2024_rs.csv")
})

test_that("games_from_logs finds home, road, and neutral games", {
  g <- games_from_logs(logs())
  expect_equal(g$gameId, c("0022400001", "0022500578"))
  expect_equal(g$season, c(2024L, 2025L))
  expect_equal(g$homeTeamId, c(BOS, NA))
  expect_equal(g$roadTeamId, c(NYK, NA))
  expect_equal(g$logNeutral, c(FALSE, TRUE))
  expect_equal(g$gameDate, c("2024-10-22", "2026-01-15"))
})

test_that("log_problems flags row counts and seasons", {
  expect_length(log_problems(logs()), 0)
  expect_equal(log_problems(logs()[1:3, ]), "0022500578: 1 log rows")
  wrong <- logs() |> mutate(SEASON_ID = "22023")
  expect_length(log_problems(wrong), 2)
})

test_that("parse_summary reads the fields", {
  p <- parse_summary(v3())
  expect_equal(p, list(status = "ok", v3HomeTeamId = BOS, v3RoadTeamId = NYK, isNeutral = FALSE,
                       attendance = 19156, sellout = 1, arenaId = 17, arenaName = "TD Garden",
                       gameTimeUTC = "2024-10-22T23:30:00Z"))
  zero <- parse_summary(v3(attendance = 0L, sellout = 0L))
  expect_true(is.na(zero$attendance)); expect_equal(zero$sellout, 0)
  no_arena <- parse_summary(v3(arena = NULL, isNeutral = TRUE))
  expect_true(is.na(no_arena$arenaId)); expect_true(is.na(no_arena$arenaName))
  expect_true(no_arena$isNeutral)
  none <- parse_summary(v3(gameId = NULL, homeTeamId = 0L, awayTeamId = 0L, attendance = 0L))
  expect_equal(none$status, "no_record")
  expect_true(is.na(none$attendance)); expect_true(is.na(none$v3HomeTeamId))
})

games_fixture <- function() {
  tibble::tribble(
    ~league, ~season, ~homeTeamId, ~neutral, ~attendance, ~sellout, ~status,
    "nba", 2024L, 1, FALSE, 100, 1, "ok", "nba", 2024L, 1, FALSE, 100, 1, "ok",
    "nba", 2024L, 1, FALSE, 100, 0, "ok", "nba", 2024L, 1, FALSE, 90, 0, "ok",
    "nba", 2024L, 1, FALSE, 90, 0, "ok", "nba", 2024L, 1, FALSE, 90, 1, "ok",
    "nba", 2024L, 1, FALSE, 80, 0, "ok", "nba", 2024L, 1, FALSE, NA, 0, "ok",
    "nba", 2024L, 2, FALSE, 50, 1, "ok", "nba", 2024L, 2, FALSE, 60, 0, "ok",
    "nba", 2024L, 2, TRUE, 70, 1, "ok",
    "nba", 2024L, 2, FALSE, NA, NA, "no_record",
    "nba", 2024L, 2, FALSE, NA, NA, "missing"
  )
}

test_that("repeat_value takes the most common value seen 3+ times", {
  expect_equal(repeat_value(c(100, 100, 100, 90, 90, 90, 80, NA)), 100)
  expect_equal(repeat_value(c(90, 90, 90, 90, 100, 100, 100)), 90)
  expect_true(is.na(repeat_value(c(50, 60, 60))))
  expect_true(is.na(repeat_value(numeric())))
})

test_that("coverage counts per league-season", {
  c <- coverage(games_fixture())
  expect_equal(as.list(c), list(league = "nba", season = 2024L, games = 12L, harvested = 11L,
                                no_record = 1L, filled = 9L, sellout_flags = 4L, filled_share = 0.75))
})

test_that("sellout_agreement compares the flag with the repeat value", {
  a <- sellout_agreement(games_fixture())
  expect_equal(as.list(a), list(league = "nba", season = 2024L, games = 7L, both = 2L, flag_only = 1L,
                                repeat_only = 1L, neither = 3L, agreement = 5 / 7))
})

test_that("read_summary reads a gzip file", {
  p <- tempfile(fileext = ".json.gz")
  con <- gzfile(p, "w"); writeLines(jsonlite::toJSON(v3(), auto_unbox = TRUE), con); close(con)
  expect_equal(parse_summary(read_summary(p))$attendance, 19156)
})
