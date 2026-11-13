# The road draw functions in R/functions.R against the same fixtures as
# tests/python/test_road.py.

ATT_ROOT <- file.path("..", "..")
source(file.path("..", "..", "R", "functions.R"))

X1 <- 0:9
Y_CENS <- c(0.40, 0.55, 0.62, 0.70, 1.00, 0.85, 1.00, 0.93, 1.00, 1.00)
CL <- c("a", "a", "b", "b", "c", "c", "d", "d", "e", "e")
BOUND <- 0.2442616991887917   # tests/python/test_road.py pins the same value

test_that("centered by hand", {
  ce <- centered(c(1, 2), diag(2))
  expect_equal(ce$est, c(-1, 0, 1))
  expect_equal(ce$se, sqrt(c(2 / 9, 5 / 9, 5 / 9)))
})

test_that("a per-row censoring point equals the scalar one", {
  X <- cbind(1, X1); cens <- Y_CENS >= 1
  a <- tobit_fit(Y_CENS, cens, X, CL); b <- tobit_fit(Y_CENS, cens, X, CL, c = rep(1, 10))
  expect_identical(a$b, b$b); expect_identical(a$ll, b$ll)
})

test_that("the profile-likelihood lower bound", {
  X <- cbind(1, X1)
  Xa <- rbind(X, cbind(1, c(2, 4, 6, 8)))
  ya <- c(Y_CENS, rep(1, 4)); ca <- ya >= 1; dk <- c(rep(0, 10), rep(1, 4))
  cla <- c(CL, "a", "b", "c", "d")
  sup <- tobit_fit(Y_CENS, Y_CENS >= 1, X, CL)$ll
  pr <- profile_lower(ya, ca, Xa, cla, dk, sup)
  expect_equal(pr$d, BOUND, tolerance = 1e-9)
  expect_equal(2 * (sup - pr$fit$ll), PROFILE_CRIT, tolerance = 1e-8)
  expect_equal(tobit_ll_offset(ya, ca, Xa, cla, 5 * dk)$ll, sup, tolerance = 1e-9)
  lo <- tobit_ll_offset(ya, ca, Xa, cla, (pr$d - 0.01) * dk)$ll
  hi <- tobit_ll_offset(ya, ca, Xa, cla, (pr$d + 0.01) * dk)$ll
  expect_gt(2 * (sup - lo), PROFILE_CRIT); expect_lt(2 * (sup - hi), PROFILE_CRIT)
})

test_that("road_frame", {
  games <- tibble::tibble(
    gameId = c("0022400100", "0022400101", "0022400102"), league = "nba", season = 2024L,
    gameDate = c("2024-11-01", "2024-11-02", "2024-11-03"), homeTeamId = c(1, 1, 1), roadTeamId = c(2, 2, 3),
    neutral = FALSE, attendance = c(18000, 30000, 17000), sellout = 0, arenaId = c(10, 20, 10),
    arenaName = c("A", "Dome", "A"), status = "ok")
  cap <- tibble::tibble(league = "nba", season = 2024L, homeTeamId = c(1, 1), arenaId = c(10, 20),
                        tier = c("repeat", "secondary"), capacity = c(19000, NA))
  rec <- tibble::tibble(
    gameId = c("0022400100", "0022400100", "0022400101", "0022400101", "0022400102", "0022400102", "x"),
    teamId = c(1, 2, 1, 2, 1, 3, 2), league = "nba", season = c(rep(2024L, 6), 2023L),
    priorGames = c(5L, 3L, 6L, 4L, 4L, 0L, 0L), priorWins = c(2L, 2L, 3L, 2L, 2L, 0L, 0L),
    seasonGames = 82L, seasonWins = c(rep(40L, 6), 41L))
  r <- road_frame(games, cap, rec)
  expect_equal(r$gameId, c("0022400100", "0022400101"))
  expect_equal(r$secondArena, c(0L, 1L))
  expect_equal(r$share, c(18000 / 19000, NA))
  expect_equal(r$roadWinPctToDate, c(2 / 3, 0.5))
  expect_equal(r$roadLastWinPct, c(41 / 82, 41 / 82))
  expect_equal(r$winPctToDate, c(0.4, 0.5))
  expect_equal(names(r), ROAD_COLS)
})

test_that("dummy_design takes the smallest level as base", {
  X <- dummy_design(tibble::tibble(x = c(0.5, 1.5, 2.5), g = c(30, 10, 20)), "x", "g")
  expect_equal(colnames(X), c("intercept", "x", "g_20", "g_30"))
  expect_equal(unname(X[, 3]), c(0, 0, 1)); expect_equal(unname(X[, 4]), c(1, 0, 0))
})

test_that("venue_moves rule", {
  cap <- tibble::tibble(league = c("wnba", "wnba", "wnba", "wnba", "nba"), season = 2024L,
                        homeTeamId = c(1, 1, 1, 2, 9), arenaId = c(10, 20, 30, 40, 20), games = c(18, 1, 1, 18, 41),
                        tier = c("repeat", "secondary", "secondary", "bound", "repeat"),
                        capacity = c(10000, NA, NA, 5000, 18000))
  venues <- tibble::tibble(arenaId = c(20, 30), capacity = c(5000, 8000))
  frame <- tibble::tibble(league = "wnba", season = 2024L, homeTeamId = c(1, 1, 1, 2, 1),
                          arenaId = c(10, 20, 30, 20, 50), secondArena = c(0L, 1L, 1L, 1L, 1L))
  r <- venue_moves(frame, cap, venues)
  expect_equal(r$demandMove, c(0L, 1L, 0L, 0L, 0L))
  expect_equal(r$otherVenue, c(0L, 0L, 1L, 1L, 1L))
  expect_equal(names(r), c(names(frame), "demandMove", "otherVenue"))
})
