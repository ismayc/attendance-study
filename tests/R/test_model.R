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

# Decision 20: per-row censoring points (rows 4, 6, 8, and 9 censored).
C_ROW <- c(1, 1, 1, 0.6, 1, 0.9, 1, 0.9, 0.85, 1)

test_that("a censoring point per row matches survival::survreg", {
  cens <- Y_OPEN >= C_ROW
  y <- pmin(Y_OPEN, C_ROW)
  fit <- tobit_fit(y, cens, design(), CL, c = C_ROW)
  sr <- survival::survreg(survival::Surv(y, !cens) ~ X1, dist = "gaussian")
  expect_equal(fit$censored, 4L)
  expect_equal(unname(fit$b), unname(coef(sr)), tolerance = 1e-6)
  expect_equal(fit$s, sr$scale, tolerance = 1e-6)
})

outcome_frame <- function() tibble::tibble(
  tier = c("repeat", "repeat", "flag", "bound", "bound"),
  attendance = c(100L, 90L, 105L, 80L, 70L), capacity = c(100, 100, 100, 80, 80))

test_that("log_outcome censors estimated blocks only", {
  o <- log_outcome(outcome_frame())
  expect_equal(o$cens, c(TRUE, FALSE, TRUE, FALSE, FALSE))
  expect_equal(o$y, log(c(100, 90, 100, 80, 70)))
  expect_equal(o$c, log(c(100, 100, 100, 80, 80)))
})

test_that("log_outcome with max_censored censors a bound game at its block maximum", {
  o <- log_outcome(outcome_frame(), max_censored = TRUE)
  expect_equal(o$cens, c(TRUE, FALSE, TRUE, TRUE, FALSE))
  expect_equal(o$y, log(c(100, 90, 100, 80, 70)))
})

test_that("flag_outcome censors a flagged game at its own share", {
  o <- flag_outcome(tibble::tibble(share = c(1, 0.97, 0.90, 1.04), sellout = c(0L, 1L, 0L, NA)))
  expect_equal(o$cens, c(TRUE, TRUE, FALSE, TRUE))
  expect_equal(o$c, c(1, 0.97, 0.90, 1))
  expect_equal(o$y, c(1, 0.97, 0.90, 1))
})

# Decision 21: thirds of the season.
test_that("phase_index puts an exact third in the later phase", {
  expect_equal(phase_index(c(5, 11, 12, 23, 24, 27, 28, 54, 55), c(36, 36, 36, 36, 36, 82, 82, 82, 82)),
               c(0, 0, 1, 1, 2, 0, 1, 1, 2))
})

test_that("phase_design splits each win term by phase", {
  f <- data.frame(season = c(2000, 2000, 2000, 2001, 2001, 2001), homeTeamId = c(1, 1, 2, 1, 2, 2),
                  winPctToDate = c(0.2, 0.4, 0.6, 0.5, 0.7, 0.9), lastWinPct = c(0.3, 0.3, 0.5, 0.6, 0.4, 0.4),
                  fri = c(0, 1, 0, 0, 0, 1), sat = c(0, 0, 1, 0, 1, 0), sun = c(1, 0, 0, 0, 0, 0),
                  priorGames = c(5, 30, 60, 10, 40, 70), seasonGames = rep(82, 6))
  X <- phase_design(f)
  expect_equal(colnames(X), c("intercept", "winPctToDate_early", "winPctToDate_middle", "winPctToDate_late",
                              "lastWinPct_early", "lastWinPct_middle", "lastWinPct_late", "phase_middle",
                              "phase_late", "fri", "sat", "sun", "season_2001", "team_2"))
  expect_equal(unname(X[, 2]), c(0.2, 0, 0, 0.5, 0, 0))
  expect_equal(unname(X[, 4]), c(0, 0, 0.6, 0, 0, 0.9))
  expect_equal(unname(X[, 6]), c(0, 0.3, 0, 0, 0.4, 0))
  expect_equal(unname(X[, 8]), c(0, 1, 0, 0, 1, 0))
  expect_equal(unname(X[, 9]), c(0, 0, 1, 0, 0, 1))
  X0 <- design_matrix(f)
  expect_equal(unname(rowSums(X[, 2:4])), unname(X0[, "winPctToDate"]))
  expect_equal(unname(rowSums(X[, 5:7])), unname(X0[, "lastWinPct"]))
})

test_that("phase_design recovers a split that changes by phase", {
  set.seed(21)
  n <- 3000
  day <- sample(0:3, n, TRUE)
  f <- data.frame(season = sample(2000:2003, n, TRUE), homeTeamId = sample(1:5, n, TRUE),
                  winPctToDate = runif(n, 0.2, 0.8), lastWinPct = runif(n, 0.2, 0.8),
                  fri = as.numeric(day == 1), sat = as.numeric(day == 2), sun = as.numeric(day == 3),
                  priorGames = sample(5:81, n, TRUE), seasonGames = 82)
  X <- phase_design(f)
  truth <- setNames(numeric(ncol(X)), colnames(X))
  truth["intercept"] <- 0.5
  truth[paste0("winPctToDate_", PHASES)] <- c(0.1, 0.3, 0.5)
  truth[paste0("lastWinPct_", PHASES)] <- c(0.4, 0.3, 0.2)
  y <- drop(X %*% truth) + rnorm(n, 0, 0.01)
  fit <- ols_fit(y, X, as.character(seq_len(n) %% 50))
  for (nm in c(paste0("winPctToDate_", PHASES), paste0("lastWinPct_", PHASES)))
    expect_equal(unname(fit$b[match(nm, colnames(X))]), unname(truth[nm]), tolerance = 0.01)
})
