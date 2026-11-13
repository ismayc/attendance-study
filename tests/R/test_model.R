# The win-attendance model functions in R/functions.R against the same
# fixtures as tests/python/test_model.py, plus survival::survreg as an
# independent Tobit fitter.

ATT_ROOT <- file.path("..", "..")
source(file.path("..", "..", "R", "functions.R"))

X1 <- 0:9
Y_OPEN <- c(0.10, 0.35, 0.42, 0.68, 0.71, 0.95, 0.80, 0.97, 0.90, 0.99)
Y_CENS <- c(0.40, 0.55, 0.62, 0.70, 1.00, 0.85, 1.00, 0.93, 1.00, 1.00)
CL <- c("a", "a", "b", "b", "c", "c", "d", "d", "e", "e")
design <- function() cbind(1, X1)

test_that("Tobit with no censoring is OLS", {
  fit <- tobit_fit(Y_OPEN, rep(FALSE, 10), design(), CL)
  ols <- lm(Y_OPEN ~ X1)
  expect_equal(unname(fit$b), unname(coef(ols)), tolerance = 1e-10)
  expect_equal(fit$s, sqrt(mean(resid(ols)^2)), tolerance = 1e-10)
  expect_equal(fit$censored, 0L)
})

test_that("the gradient and Hessian match finite differences", {
  X <- design(); cens <- Y_CENS >= 1
  theta <- c(2.0, 0.6, 4.0)
  pt <- tobit_parts(theta, Y_CENS, cens, X, 1)
  h <- 1e-6
  for (j in 1:3) {
    e <- rep(0, 3); e[j] <- h
    up <- tobit_parts(theta + e, Y_CENS, cens, X, 1); dn <- tobit_parts(theta - e, Y_CENS, cens, X, 1)
    expect_equal(colSums(pt$scores)[j], (up$ll - dn$ll) / (2 * h), tolerance = 1e-6)
    expect_equal(pt$hess[, j], (colSums(up$scores) - colSums(dn$scores)) / (2 * h), tolerance = 1e-5)
  }
})

test_that("tobit_fit matches survival::survreg", {
  cens <- Y_CENS >= 1
  fit <- tobit_fit(Y_CENS, cens, design(), CL)
  sr <- survival::survreg(survival::Surv(Y_CENS, !cens) ~ X1, dist = "gaussian")
  expect_equal(unname(fit$b), unname(coef(sr)), tolerance = 1e-6)
  expect_equal(fit$s, sr$scale, tolerance = 1e-6)
  expect_equal(fit$censored, 4L)
})

test_that("cluster_cov matches the hand computation", {
  fit <- ols_fit(c(1, 2, 3, 4), matrix(1, 4, 1), c("a", "a", "b", "b"))
  expect_equal(fit$b[1], 2.5)
  expect_equal(fit$cov[1, 1], 1.0)
})

test_that("a fit refuses missing values", {
  expect_error(ols_fit(c(1, NA), matrix(1, 2, 1), c("a", "b")))
})

test_that("wilson gives the known values", {
  expect_equal(wilson(5, 10), c(0.2366, 0.7634), tolerance = 1e-4)
  expect_equal(wilson(0, 10), c(0, 0.2775), tolerance = 1e-4)
})

test_that("win_records counts prior games and drops games with no result", {
  logs <- tibble::tibble(
    SEASON_ID = rep("22024", 5), TEAM_ID = c("1", "2", "1", "1", "1"),
    GAME_ID = c("0022400003", "0022400003", "0022400001", "0022400002", "0022400009"),
    GAME_DATE = c("2024-11-02", "2024-11-02", "2024-11-01", "2024-11-01", "2024-11-03"),
    WL = c("W", "L", "L", "W", NA))
  r <- win_records(logs) |> arrange(teamId, gameId)
  expect_equal(r$gameId, c("0022400001", "0022400002", "0022400003", "0022400003"))
  expect_equal(r$teamId, c(1, 1, 1, 2))
  expect_equal(r$priorGames, c(0L, 1L, 2L, 0L))
  expect_equal(r$priorWins, c(0L, 0L, 1L, 0L))
  expect_equal(r$seasonGames, c(3L, 3L, 3L, 1L))
  expect_equal(r$seasonWins, c(2L, 2L, 2L, 0L))
})

test_that("era_of maps the boundaries and refuses seasons outside", {
  expect_equal(era_of(c(1983, 1994, 1995, 2008, 2009, 2025)),
               c("1983-1994", "1983-1994", "1995-2008", "1995-2008", "2009-2025", "2009-2025"))
  expect_error(era_of(1982)); expect_error(era_of(2026))
})

test_that("diff_interval gives the difference and its interval", {
  v <- diff_interval(0.02, 0.003, 0.05, 0.004)
  expect_equal(v, c(0.03, 0.005, 0.03 - Z95 * 0.005, 0.03 + Z95 * 0.005), tolerance = 1e-12)
})
