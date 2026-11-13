# The capacity rule in R/functions.R against the same fixtures as
# tests/python/test_capacity.py.

ATT_ROOT <- file.path("..", "..")
source(file.path("..", "..", "R", "functions.R"))

BOS <- 1610612738
REPEAT <- c(rep(100, 4), 101, 102, 98, 97, 103, 99)
TARGET <- c(rep(8821, 3), 12000, 13000, 14000, 15000, 16000, 16421, 11000, 10000)
TARGET_FLAGS5 <- c(0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0)
TARGET_FLAGS4 <- c(0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0)

test_that("p90 is the nearest rank", {
  expect_equal(p90(5), 5)
  expect_equal(p90(c(2, 1)), 2)
  expect_equal(p90(1:10), 9)
  expect_equal(p90(1:41), 37)
})

test_that("repeat_values orders by count, then value", {
  r <- repeat_values(c(rep(100, 3), rep(200, 3), 190, 195))
  expect_equal(r$value, c(200, 100)); expect_equal(r$count, c(3L, 3L))
  expect_equal(nrow(repeat_values(c(1, 2, 2))), 0L)
})

test_that("repeat tier", {
  b <- block_capacity(REPEAT, rep(0, 10))
  expect_equal(c(b$tier, b$capacity, b$repeatCount, b$p90), c("repeat", 100, 4, 102))
  expect_equal(b$overGames, 0L); expect_false(b$twoValues); expect_true(is.na(b$flagMedian))
})

test_that("a tie goes high, and two far values are flagged", {
  b <- block_capacity(c(rep(100, 3), rep(200, 3), 190, 195), rep(0, 8))
  expect_equal(b$tier, "repeat"); expect_equal(b$capacity, 200)
  expect_equal(b$secondRepeat, 100); expect_true(b$twoValues)
})

test_that("two values within 2% are not flagged", {
  b <- block_capacity(c(rep(19600, 4), rep(19700, 3), 19650), rep(1, 8))
  expect_equal(b$capacity, 19600); expect_equal(b$secondRepeat, 19700); expect_false(b$twoValues)
})

test_that("the guard rejects a low repeat, then the flag tier", {
  b <- block_capacity(TARGET, TARGET_FLAGS5)
  expect_equal(b$repeatValue, 8821); expect_equal(b$p90, 16000)
  expect_equal(b$tier, "flag"); expect_equal(b$capacity, 14000)
  expect_equal(b$flagGames, 5L); expect_equal(b$overGames, 3L)
})

test_that("four flags give the bound tier", {
  b <- block_capacity(TARGET, TARGET_FLAGS4)
  expect_equal(b$tier, "bound"); expect_equal(b$capacity, 16421)
  expect_equal(b$flagMedian, 13500); expect_equal(b$overGames, 0L)
})

test_that("a block under 8 games is secondary", {
  b <- block_capacity(rep(100, 7), rep(1, 7))
  expect_equal(b$tier, "secondary"); expect_true(is.na(b$capacity)); expect_true(is.na(b$overGames))
  expect_equal(b$games, 7L)
})

games_fixture <- function() {
  add <- function(league, season, arena, att, sell, neutral = FALSE, status = "ok")
    tibble::tibble(gameId = sprintf("%s%d%d%03d", league, season, arena, seq_along(att) - 1L),
                   league = league, season = season, homeTeamId = BOS, neutral = neutral,
                   attendance = att, sellout = sell, arenaId = arena,
                   arenaName = paste("Arena", arena), status = status)
  bind_rows(
    add("nba", 2023, 1, REPEAT, rep(0, 10)),
    add("nba", 2024, 1, c(rep(110, 4), 111, 112, 108, 107, 113, 109), rep(0, 10)),
    add("nba", 2024, 2, c(500, 600), c(0, 0)),
    add("nba", 2024, 3, rep(900, 3), rep(0, 3), neutral = TRUE),
    add("wnba", 2020, 1, REPEAT, rep(0, 10)),
    add("nba", 2025, 1, rep(NA_real_, 3), rep(NA_real_, 3), status = "no_record")
  )
}

test_that("capacities builds one row per arena block", {
  c <- capacities(games_fixture())
  expect_equal(names(c), c("league", "season", "homeTeamId", "arenaId", "arenaName", "games",
                           "maxAttendance", "p90", "repeatValue", "repeatCount", "secondRepeat",
                           "flagGames", "flagMedian", "tier", "capacity", "overGames",
                           "prevCapacity", "review"))
  expect_equal(c$season, c(2023, 2024, 2024)); expect_equal(c$arenaId, c(1, 1, 2))
  expect_equal(c$tier, c("repeat", "repeat", "secondary"))
  expect_equal(c$capacity, c(100, 110, NA))
  expect_equal(c$prevCapacity, c(NA, 100, NA))
  expect_equal(c$review, c("", "capacity change", ""))
})

test_that("capacity_wikipedia compares and flags", {
  c <- capacities(games_fixture())
  wiki <- tibble::tibble(league = c("nba", "nba"), v3Arena = c("Arena 1", "Arena 2"),
                         wikiCapacity = c(104, 500))
  w <- capacity_wikipedia(c, wiki)
  expect_equal(w$season, c(2023, 2024)); expect_equal(w$capacity, c(100, 110))
  expect_equal(w$diff, c(-4 / 104, 6 / 104)); expect_equal(w$fail, c(FALSE, TRUE))
})

test_that("a missing arena ID is its own secondary block", {
  g <- games_fixture()
  tokyo <- g[1, ] |> mutate(gameId = "nba2024x000", season = 2024, arenaId = NA, arenaName = "tbd")
  c <- capacities(bind_rows(g, tokyo))
  expect_equal(nrow(c), 4L)
  t <- c[is.na(c$arenaId), ]
  expect_equal(t$season, 2024); expect_equal(t$games, 1L); expect_equal(t$tier, "secondary")
  expect_equal(c$prevCapacity[!is.na(c$arenaId)], c(NA, 100, NA))
})
