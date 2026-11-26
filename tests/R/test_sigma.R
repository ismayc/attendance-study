# The sigma-equation Tobit and the mover and stayer rule in R/functions.R
# against the same fixtures as tests/python/test_sigma.py (see its
# docstring for the simulated data).

ATT_ROOT <- file.path("..", "..")
source(file.path("..", "..", "R", "functions.R"))

G_TRUE <- c(log(0.3), -0.2, 0.1, -0.4)

sim <- function() {
  i <- 1:4000
  x <- cos(1.3 * i)
  grp <- i %% 2; post <- (i %/% 2) %% 2
  e <- qnorm((i * 0.6180339887498949) %% 1)
  X <- cbind(1, x)
  Z <- cbind(1, post, grp, grp * post)
  ystar <- 0.8 + 0.2 * x + exp((Z %*% G_TRUE)[, 1]) * e
  list(y = pmin(ystar, 1), cens = ystar >= 1, X = X, Z = Z, cl = as.character((i - 1) %/% 10))
}

test_that("intercept only equals tobit_fit", {
  s <- sim()
  a <- tobit_fit(s$y, s$cens, s$X, s$cl)
  b <- tobit_het_fit(s$y, s$cens, s$X, s$Z[, 1, drop = FALSE], s$cl)
  expect_equal(unname(a$b), b$b, tolerance = 1e-9)
  expect_equal(a$s, exp(b$g[1]), tolerance = 1e-9)
})

test_that("the sigma equation is recovered", {
  s <- sim()
  f <- tobit_het_fit(s$y, s$cens, s$X, s$Z, s$cl)
  expect_true(mean(s$cens) > 0.2 && mean(s$cens) < 0.4)
  expect_true(all(abs(f$g - G_TRUE) < 0.08))
  expect_true(all(abs(f$b - c(0.8, 0.2)) < 0.02))
})

test_that("score and Hessian match finite differences", {
  s <- sim()
  cc <- ifelse((seq_along(s$y) - 1) %% 3 == 0, 1, 1.1)
  th <- c(0.75, 0.25, -1.1, -0.1, 0.05, -0.3)
  pt <- tobit_het_parts(th[1:2], th[3:6], s$y, s$cens, cc, s$X, s$Z)
  sc <- colSums(pt$scores)
  for (j in seq_along(th)) {
    e <- replace(rep(0, 6), j, 1e-6)
    p <- tobit_het_parts((th + e)[1:2], (th + e)[3:6], s$y, s$cens, cc, s$X, s$Z)
    m <- tobit_het_parts((th - e)[1:2], (th - e)[3:6], s$y, s$cens, cc, s$X, s$Z)
    expect_lt(abs((p$ll - m$ll) / 2e-6 - sc[j]), 1e-5 * (1 + abs(sc[j])))
    expect_equal((colSums(p$scores) - colSums(m$scores)) / 2e-6, pt$hess[j, ], tolerance = 1e-5)
  }
})

test_that("mover and stayer groups", {
  o <- tibble::tibble(league = c(rep("nba", 7), "wnba"), teamId = c(1, 2, 3, 4, 6, 6, 7, 8),
                      opened = c("1996-09-01", "1985-01-01", "2001-07-01", "1966-11-09", "1995-01-01", "1999-01-01",
                                 "1996-09-01", "1996-09-01"),
                      reopened = NA_character_, firstSeason = c(1996, 1985, 2001, 1997, 1995, 1999, 1996, 1996))
  s <- 1989:2004
  pres <- tibble::tibble(league = "nba", season = c(rep(s, 7), s[-1]),
                         teamId = c(rep(c(1, 2, 3, 4, 6, 9, 10), each = 16), rep(7, 15)))
  g <- arena_groups(o, pres) |> arrange(teamId)
  expect_equal(g$teamId, c(1, 2, 9, 10))
  expect_equal(g$group, c("mover", "stayer", "stayer", "stayer"))
})
