# The R twins of python/lib.py, written from its docstrings. tests/R pins
# them to the same fixtures as tests/python.

suppressPackageStartupMessages(library(dplyr))

ROOT <- normalizePath(file.path(
  if (exists("ATT_ROOT")) ATT_ROOT else {
    f <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
    if (is.null(f)) "." else file.path(dirname(f), "..")
  }
), mustWork = FALSE)
GAMELOGS <- file.path(ROOT, "..", "playoff-series-study", "data", "raw", "gamelogs")
SUMMARY <- file.path(ROOT, "data", "raw", "summary")

# 'nba' for a game ID that starts with 0, 'wnba' for one that starts with 1.
league_from_game_id <- function(game_id) {
  out <- c("0" = "nba", "1" = "wnba")[substr(game_id, 1, 1)]
  if (anyNA(out)) stop("unknown league prefix")
  unname(out)
}

# Season start year from characters 4 and 5; 46 to 99 are the 1900s.
season_from_game_id <- function(game_id) {
  yy <- as.integer(substr(game_id, 4, 5))
  ifelse(yy >= 46L, 1900L + yy, 2000L + yy)
}

# The playoff-series-study log file that holds this season's regular season.
log_path <- function(league, season) {
  year <- if (league == "nba") season + 1L else season
  file.path(GAMELOGS, sprintf("%s_%d_rs.csv", league, year))
}

read_log <- function(league, season) {
  readr::read_csv(log_path(league, season), col_types = readr::cols(.default = "c"),
                  progress = FALSE) |>
    select(SEASON_ID, TEAM_ID, TEAM_ABBREVIATION, GAME_ID, GAME_DATE, MATCHUP, WL)
}

# One row per game from team-game log rows (all text columns). A neutral
# game (no " vs. " row) has both team IDs missing.
games_from_logs <- function(logs) {
  rows <- logs |> mutate(is_home = grepl(" vs. ", MATCHUP, fixed = TRUE))
  home <- rows |> filter(is_home) |> transmute(GAME_ID, homeTeamId = as.numeric(TEAM_ID))
  road <- rows |> filter(!is_home, GAME_ID %in% home$GAME_ID) |>
    transmute(GAME_ID, roadTeamId = as.numeric(TEAM_ID))
  rows |>
    group_by(GAME_ID) |>
    summarise(gameDate = first(GAME_DATE), .groups = "drop") |>
    mutate(league = league_from_game_id(GAME_ID), season = season_from_game_id(GAME_ID)) |>
    left_join(home, by = "GAME_ID") |>
    left_join(road, by = "GAME_ID") |>
    mutate(logNeutral = is.na(homeTeamId)) |>
    rename(gameId = GAME_ID) |>
    select(gameId, league, season, gameDate, homeTeamId, roadTeamId, logNeutral) |>
    arrange(gameId)
}

# Gate on the raw log rows: two rows per game, at most one home row, and the
# season from the game ID equal to the file's SEASON_ID.
log_problems <- function(logs) {
  per <- logs |>
    group_by(GAME_ID) |>
    summarise(n = n(), home = sum(grepl(" vs. ", MATCHUP, fixed = TRUE)),
              SEASON_ID = first(SEASON_ID), .groups = "drop")
  c(
    with(per[per$n != 2, ], sprintf("%s: %d log rows", GAME_ID, n)),
    with(per[per$home > 1, ], sprintf("%s: %d home rows", GAME_ID, home)),
    with(per[season_from_game_id(per$GAME_ID) != as.integer(substring(per$SEASON_ID, 2)), ],
         sprintf("%s: SEASON_ID %s", GAME_ID, SEASON_ID))
  )
}

REPEAT_MIN <- 3L  # games that make a repeated value (step 3 and the capacity rule)

# Every attendance value seen min_count or more times, as a data frame of
# value and count, most common first, ties to the higher value.
repeat_values <- function(attendance, min_count = REPEAT_MIN) {
  a <- attendance[!is.na(attendance)]
  if (!length(a)) return(data.frame(value = numeric(), count = integer()))
  tab <- table(a)
  d <- data.frame(value = as.numeric(names(tab)), count = as.integer(tab))
  d <- d[d$count >= min_count, , drop = FALSE]
  d[order(-d$count, -d$value), , drop = FALSE]
}

# The most common attendance value that occurs min_count or more times (ties
# go to the higher value); NA when no value repeats that often.
repeat_value <- function(attendance, min_count = REPEAT_MIN) {
  r <- repeat_values(attendance, min_count)
  if (nrow(r)) r$value[1] else NA_real_
}

# The capacity rule (decision 13; see python/lib.py for the full text).
BLOCK_MIN <- 8L
GUARD <- 0.95
FLAG_MIN <- 5L
SEAT_CHANGE <- 0.02
OVER <- 0.05
COVID_SEASONS <- list(nba = 2020L, wnba = c(2020L, 2021L))
WIKI_FAIL <- 0.05

# Nearest-rank 90th percentile: the sorted value at 0-based index
# floor(0.9 * (n - 1) + 0.5).
p90 <- function(values) {
  s <- sort(values)
  s[floor(0.9 * (length(s) - 1) + 0.5) + 1]
}

# The capacity estimate for one arena block (attendance all present).
block_capacity <- function(attendance, sellout) {
  n <- length(attendance)
  reps <- repeat_values(attendance)
  flagged <- attendance[!is.na(sellout) & sellout == 1]
  out <- list(
    games = n, maxAttendance = max(attendance), p90 = p90(attendance),
    repeatValue = if (nrow(reps)) reps$value[1] else NA_real_,
    repeatCount = if (nrow(reps)) reps$count[1] else NA_integer_,
    secondRepeat = if (nrow(reps) > 1) reps$value[2] else NA_real_,
    flagGames = length(flagged),
    flagMedian = if (length(flagged)) as.numeric(median(flagged)) else NA_real_,
    tier = NA_character_, capacity = NA_real_, overGames = NA_integer_, twoValues = FALSE
  )
  if (n < BLOCK_MIN) {
    out$tier <- "secondary"
    return(out)
  }
  if (nrow(reps) && reps$value[1] >= GUARD * out$p90) {
    out$tier <- "repeat"; out$capacity <- reps$value[1]
    if (nrow(reps) > 1 && abs(reps$value[2] - reps$value[1]) / reps$value[1] > SEAT_CHANGE)
      out$twoValues <- TRUE
  } else if (length(flagged) >= FLAG_MIN) {
    out$tier <- "flag"; out$capacity <- out$flagMedian
  } else {
    out$tier <- "bound"; out$capacity <- as.numeric(out$maxAttendance)
  }
  out$overGames <- sum(attendance > out$capacity * (1 + OVER))
  out
}

# One row per arena block, from the game table (see python/lib.py).
capacities <- function(games) {
  covid <- rep(FALSE, nrow(games))
  for (lg in names(COVID_SEASONS))
    covid <- covid | (games$league == lg & games$season %in% COVID_SEASONS[[lg]])
  g <- games[games$status == "ok" & !games$neutral & !is.na(games$attendance) & !covid, ] |>
    arrange(gameId)
  rows <- g |>
    group_by(league, season, homeTeamId, arenaId) |>
    group_modify(function(d, key) {
      tibble::as_tibble(c(list(arenaName = d$arenaName[1]),
                          block_capacity(d$attendance, d$sellout)))
    }) |>
    ungroup() |>
    arrange(league, homeTeamId, arenaId, season)
  est <- rows$tier %in% c("repeat", "flag")
  prevCapacity <- rep(NA_real_, nrow(rows))
  last <- list()
  for (i in seq_len(nrow(rows))) {
    k <- paste(rows$league[i], rows$homeTeamId[i], rows$arenaId[i])
    if (est[i]) {
      if (!is.null(last[[k]])) prevCapacity[i] <- last[[k]]
      last[[k]] <- rows$capacity[i]
    }
  }
  rows$prevCapacity <- prevCapacity
  change <- !is.na(prevCapacity) & abs(rows$capacity - prevCapacity) / prevCapacity > SEAT_CHANGE
  rows$review <- purrr::pmap_chr(
    list(coalesce(rows$overGames, 0L) > 0, rows$twoValues, change),
    function(a, b, c) paste(c("over capacity", "two sellout values", "capacity change")[c(a, b, c)],
                            collapse = "; "))
  rows |>
    select(league, season, homeTeamId, arenaId, arenaName, games, maxAttendance, p90, repeatValue,
           repeatCount, secondRepeat, flagGames, flagMedian, tier, capacity, overGames, prevCapacity,
           review) |>
    arrange(league, season, homeTeamId, arenaId)
}

# Every non-secondary block at an arena in the Wikipedia table.
capacity_wikipedia <- function(cap, wiki) {
  w <- wiki |> transmute(league, arenaName = v3Arena, wikiCapacity)
  cap |>
    filter(tier != "secondary") |>
    inner_join(w, by = c("league", "arenaName")) |>
    select(league, season, homeTeamId, arenaName, tier, capacity, wikiCapacity) |>
    mutate(diff = (capacity - wikiCapacity) / wikiCapacity, fail = abs(diff) > WIKI_FAIL) |>
    arrange(league, season, homeTeamId, arenaName)
}

# Per league-season, over games that are not neutral.
coverage <- function(games) {
  games |>
    filter(!neutral) |>
    group_by(league, season) |>
    summarise(games = n(), harvested = sum(status != "missing"),
              no_record = sum(status == "no_record"), filled = sum(!is.na(attendance)),
              sellout_flags = sum(sellout == 1, na.rm = TRUE), .groups = "drop") |>
    mutate(filled_share = filled / games) |>
    arrange(league, season)
}

# Per league-season: the V3 sellout flag against "at or above the
# team-season's repeat value".
sellout_agreement <- function(games) {
  games |>
    filter(!neutral, !is.na(attendance), !is.na(sellout)) |>
    group_by(league, season, homeTeamId) |>
    mutate(rep = repeat_value(attendance)) |>
    ungroup() |>
    filter(!is.na(rep)) |>
    mutate(at = attendance >= rep, flag = sellout == 1) |>
    group_by(league, season) |>
    summarise(games = n(), both = sum(flag & at), flag_only = sum(flag & !at),
              repeat_only = sum(!flag & at), neither = sum(!flag & !at), .groups = "drop") |>
    mutate(agreement = (both + neither) / games) |>
    arrange(league, season)
}

# The win-attendance model (decision 14; see python/lib.py for the full text).
PRIOR_MIN <- 5L
SHARE_TEAMS_MIN <- 5L
WIN_STEP <- 0.1
Z95 <- 1.959963984540054
WIN_BINS <- list(c(0.0, 0.3), c(0.3, 0.4), c(0.4, 0.5), c(0.5, 0.6), c(0.6, 0.7), c(0.7, 1.01))
WIN_BIN_LABELS <- c("under .300", ".300 to .399", ".400 to .499", ".500 to .599", ".600 to .699",
                    ".700 and up")
# NBA eras for the stability check (decision 15).
NBA_ERAS <- list(c(1983L, 1994L), c(1995L, 2008L), c(2009L, 2025L))

# Per team-game: prior games and wins before this game (by date, then game
# ID), and the full-season record. Rows with no W or L leave first.
win_records <- function(logs) {
  logs |>
    filter(WL %in% c("W", "L")) |>
    transmute(gameId = GAME_ID, teamId = as.numeric(TEAM_ID), gameDate = GAME_DATE,
              win = as.integer(WL == "W"), league = league_from_game_id(GAME_ID),
              season = season_from_game_id(GAME_ID)) |>
    arrange(league, season, teamId, gameDate, gameId) |>
    group_by(league, season, teamId) |>
    mutate(priorGames = row_number() - 1L, priorWins = cumsum(win) - win,
           seasonGames = n(), seasonWins = sum(win)) |>
    ungroup() |>
    select(gameId, teamId, league, season, priorGames, priorWins, seasonGames, seasonWins)
}

# One row per home game for the models (see python/lib.py model_frame).
model_frame <- function(games, cap, records) {
  covid <- rep(FALSE, nrow(games))
  for (lg in names(COVID_SEASONS))
    covid <- covid | (games$league == lg & games$season %in% COVID_SEASONS[[lg]])
  g <- games[games$status == "ok" & !games$neutral & !is.na(games$attendance) & !covid, ]
  blocks <- cap |> filter(tier != "secondary") |>
    select(league, season, homeTeamId, arenaId, tier, capacity)
  rec <- records |> select(gameId, homeTeamId = teamId, priorGames, priorWins, seasonGames)
  last <- records |>
    distinct(league, season, teamId, seasonWins, seasonGames) |>
    transmute(league, season = season + 1L, homeTeamId = teamId, lastWinPct = seasonWins / seasonGames)
  g |>
    inner_join(blocks, by = c("league", "season", "homeTeamId", "arenaId")) |>
    inner_join(rec, by = c("gameId", "homeTeamId")) |>
    left_join(last, by = c("league", "season", "homeTeamId")) |>
    filter(priorGames >= PRIOR_MIN, !is.na(lastWinPct)) |>
    mutate(est = tier %in% c("repeat", "flag"),
           share = if_else(est, attendance / capacity, NA_real_),
           censored = if_else(est, attendance / capacity >= 1, NA),
           winPctToDate = priorWins / priorGames,
           wday = as.POSIXlt(as.Date(gameDate))$wday,
           fri = as.integer(wday == 5), sat = as.integer(wday == 6), sun = as.integer(wday == 0)) |>
    select(gameId, league, season, homeTeamId, gameDate, attendance, tier, capacity, share, censored,
           winPctToDate, lastWinPct, fri, sat, sun, sellout, priorGames, seasonGames) |>
    arrange(gameId)
}

# Model 3 (decision 20): log attendance with a per-game censoring point
# (see python/lib.py log_outcome).
log_outcome <- function(frame, max_censored = FALSE) {
  att <- as.numeric(frame$attendance); cap <- as.numeric(frame$capacity)
  est <- frame$tier %in% c("repeat", "flag")
  cens <- est & att >= cap
  if (max_censored) cens <- cens | (frame$tier == "bound" & att >= cap)
  c <- log(cap)
  list(y = ifelse(cens, c, log(att)), cens = cens, c = c)
}

# The flag sensitivity of model 1 (decision 20, review AT-4b): censored when
# share >= 1 or the sellout flag is 1, at min(share, 1).
flag_outcome <- function(frame) {
  flag <- !is.na(frame$sellout) & frame$sellout == 1
  c <- pmin(frame$share, 1)
  list(y = c, cens = frame$share >= 1 | flag, c = c)
}

# Intercept, winPctToDate, lastWinPct, fri, sat, sun, then season and team
# dummies (the smallest of each is the base level).
design_matrix <- function(frame) {
  X <- cbind(intercept = 1, winPctToDate = frame$winPctToDate, lastWinPct = frame$lastWinPct,
             fri = frame$fri, sat = frame$sat, sun = frame$sun)
  for (v in list(c("season", "season_"), c("homeTeamId", "team_"))) {
    x <- frame[[v[1]]]
    for (lev in sort(unique(x))[-1]) {
      X <- cbind(X, as.numeric(x == lev))
      colnames(X)[ncol(X)] <- paste0(v[2], format(lev, scientific = FALSE))
    }
  }
  X
}

# Decision 21: thirds of the home team's season (see python/lib.py
# phase_index). 0 early, 1 middle, 2 late; an exact third goes later.
PHASES <- c("early", "middle", "late")
phase_index <- function(prior_games, season_games) {
  p <- as.numeric(prior_games); s <- as.numeric(season_games)
  as.integer(3 * p >= s) + as.integer(3 * p >= 2 * s)
}

# design_matrix with winPctToDate and lastWinPct each split by phase, then
# phase_middle and phase_late, then the rest (see python/lib.py phase_design).
phase_design <- function(frame) {
  X <- design_matrix(frame)
  ph <- phase_index(frame$priorGames, frame$seasonGames)
  out <- cbind(intercept = X[, "intercept"])
  for (term in c("winPctToDate", "lastWinPct")) for (k in seq_along(PHASES)) {
    out <- cbind(out, X[, term] * (ph == k - 1))
    colnames(out)[ncol(out)] <- paste0(term, "_", PHASES[k])
  }
  for (k in 2:3) {
    out <- cbind(out, as.numeric(ph == k - 1))
    colnames(out)[ncol(out)] <- paste0("phase_", PHASES[k])
  }
  rest <- setdiff(colnames(X), c("intercept", "winPctToDate", "lastWinPct"))
  cbind(out, X[, rest, drop = FALSE])
}

require_finite <- function(y, X) {
  if (!all(is.finite(y)) || !all(is.finite(X))) stop("model input has a missing or infinite value")
}

cluster_cov <- function(bread, scores, cluster) {
  sums <- rowsum(scores, cluster, reorder = TRUE)
  g <- nrow(sums)
  bread %*% crossprod(sums) %*% bread * g / (g - 1)
}

ols_fit <- function(y, X, cluster) {
  require_finite(y, X)
  xtx <- crossprod(X)
  b <- solve(xtx, crossprod(X, y))[, 1]
  e <- y - X %*% b
  list(b = b, cov = cluster_cov(solve(xtx), X * e[, 1], cluster), n = length(y))
}

tobit_parts <- function(theta, y, cens, X, c) {
  p <- length(theta)
  g <- theta[-p]; t <- theta[p]
  xg <- (X %*% g)[, 1]
  scores <- matrix(0, length(y), p)
  hess <- matrix(0, p, p)
  u <- !cens
  cc <- rep_len(c, length(y))[cens]
  z <- t * y[u] - xg[u]
  Xu <- X[u, , drop = FALSE]
  ll <- sum(log(t) - 0.5 * log(2 * pi) - 0.5 * z^2)
  scores[u, -p] <- Xu * z
  scores[u, p] <- 1 / t - z * y[u]
  hess[-p, -p] <- hess[-p, -p] - crossprod(Xu)
  hess[-p, p] <- hess[-p, p] + crossprod(Xu, y[u])[, 1]
  hess[p, p] <- hess[p, p] - sum(1 / t^2 + y[u]^2)
  a <- xg[cens] - t * cc
  lam <- exp(dnorm(a, log = TRUE) - pnorm(a, log.p = TRUE))
  w <- lam * (a + lam)
  Xc <- X[cens, , drop = FALSE]
  ll <- ll + sum(pnorm(a, log.p = TRUE))
  scores[cens, -p] <- Xc * lam
  scores[cens, p] <- -lam * cc
  hess[-p, -p] <- hess[-p, -p] - crossprod(Xc * w, Xc)
  hess[-p, p] <- hess[-p, p] + crossprod(Xc, cc * w)[, 1]
  hess[p, p] <- hess[p, p] - sum(cc^2 * w)
  hess[p, -p] <- hess[-p, p]
  list(ll = ll, scores = scores, hess = hess)
}

# Right-censored (at c, one value or one per row) Tobit by Newton steps on
# the Olsen parameters.
tobit_fit <- function(y, cens, X, cluster, c = 1) {
  require_finite(y, X)
  b0 <- solve(crossprod(X), crossprod(X, y))[, 1]
  s0 <- sqrt(mean((y - X %*% b0)^2))
  theta <- unname(c(b0 / s0, 1 / s0))
  done <- FALSE
  for (it in 1:200) {
    pt <- tobit_parts(theta, y, cens, X, c)
    step <- -solve(pt$hess, colSums(pt$scores))
    theta <- theta + step
    if (max(abs(step)) < 1e-10 * (1 + max(abs(theta)))) { done <- TRUE; break }
  }
  if (!done) stop("tobit_fit did not converge in 200 Newton steps")
  pt <- tobit_parts(theta, y, cens, X, c)
  p <- length(theta)
  g <- theta[-p]; tt <- theta[p]
  cov_theta <- cluster_cov(solve(-pt$hess), pt$scores, cluster)
  J <- matrix(0, p, p)
  J[-p, -p] <- diag(p - 1) / tt
  J[-p, p] <- -g / tt^2
  J[p, p] <- -1 / tt^2
  list(b = g / tt, s = 1 / tt, cov = J %*% cov_theta %*% t(J), ll = pt$ll, iterations = it,
       n = length(y), censored = sum(cens))
}

# The right-censored Tobit with sigma_i = exp(Z_i g): log-likelihood,
# per-row scores, and Hessian in (b, g).
tobit_het_parts <- function(b, g, y, cens, c, X, Z) {
  mu <- (X %*% b)[, 1]; s <- exp((Z %*% g)[, 1])
  cc <- rep_len(c, length(y))
  p <- ncol(X); q <- ncol(Z); jb <- seq_len(p); jg <- p + seq_len(q)
  scores <- matrix(0, length(y), p + q)
  hess <- matrix(0, p + q, p + q)
  u <- !cens
  z <- (y[u] - mu[u]) / s[u]
  Xu <- X[u, , drop = FALSE]; Zu <- Z[u, , drop = FALSE]; su <- s[u]
  ll <- sum(-log(su) - 0.5 * log(2 * pi) - 0.5 * z^2)
  scores[u, jb] <- Xu * (z / su)
  scores[u, jg] <- Zu * (z^2 - 1)
  hess[jb, jb] <- hess[jb, jb] - crossprod(Xu / su^2, Xu)
  hess[jb, jg] <- hess[jb, jg] - 2 * crossprod(Xu * (z / su), Zu)
  hess[jg, jg] <- hess[jg, jg] - 2 * crossprod(Zu * z^2, Zu)
  a <- (mu[cens] - cc[cens]) / s[cens]
  lam <- exp(dnorm(a, log = TRUE) - pnorm(a, log.p = TRUE))
  w <- lam * (a + lam)
  Xc <- X[cens, , drop = FALSE]; Zc <- Z[cens, , drop = FALSE]; sc <- s[cens]
  ll <- ll + sum(pnorm(a, log.p = TRUE))
  scores[cens, jb] <- Xc * (lam / sc)
  scores[cens, jg] <- Zc * (-lam * a)
  hess[jb, jb] <- hess[jb, jb] - crossprod(Xc * (w / sc^2), Xc)
  hess[jb, jg] <- hess[jb, jg] + crossprod(Xc * ((w * a - lam) / sc), Zc)
  hess[jg, jg] <- hess[jg, jg] - crossprod(Zc * (w * a^2 - lam * a), Zc)
  hess[jg, jb] <- t(hess[jb, jg])
  list(ll = ll, scores = scores, hess = hess)
}

# The Tobit with a sigma equation, log sigma_i = Z_i g (Z's first column is
# the intercept): Newton steps on (b, g) from the tobit_fit solution,
# halved while the log-likelihood falls.
tobit_het_fit <- function(y, cens, X, Z, cluster, c = 1) {
  require_finite(y, X)
  require_finite(y, Z)
  start <- tobit_fit(y, cens, X, cluster, c)
  b <- unname(start$b)
  g <- c(log(start$s), rep(0, ncol(Z) - 1))
  p <- ncol(X)
  pt <- tobit_het_parts(b, g, y, cens, c, X, Z)
  done <- FALSE
  for (it in 1:200) {
    step <- -solve(pt$hess, colSums(pt$scores))
    k <- 1
    repeat {
      nb <- b + k * step[seq_len(p)]; ng <- g + k * step[-seq_len(p)]
      np_ <- tobit_het_parts(nb, ng, y, cens, c, X, Z)
      if (np_$ll >= pt$ll - 1e-12 * abs(pt$ll) || k < 1e-8) break
      k <- k / 2
    }
    b <- nb; g <- ng; pt <- np_
    if (max(abs(k * step)) < 1e-10 * (1 + max(abs(c(b, g))))) { done <- TRUE; break }
  }
  if (!done) stop("tobit_het_fit did not converge in 200 Newton steps")
  list(b = b, g = g, cov = cluster_cov(solve(-pt$hess), pt$scores, cluster), ll = pt$ll, iterations = it,
       n = length(y), censored = sum(cens))
}

# Wilson score 95% interval for k successes in n trials.
wilson <- function(k, n) {
  p <- k / n
  den <- 1 + Z95^2 / n
  mid <- (p + Z95^2 / (2 * n)) / den
  half <- Z95 * sqrt(p * (1 - p) / n + Z95^2 / (4 * n^2)) / den
  c(mid - half, mid + half)
}

# The NBA_ERAS label ("1983-1994") holding each season start year.
era_of <- function(season) {
  vapply(season, function(s) {
    for (e in NBA_ERAS) if (s >= e[1] && s <= e[2]) return(paste0(e[1], "-", e[2]))
    stop(sprintf("season %s is outside NBA_ERAS", s))
  }, character(1))
}

# est2 - est1 with se sqrt(se1^2 + se2^2) and a 95% normal interval
# (fits on disjoint, independent clusters).
diff_interval <- function(est1, se1, est2, se2) {
  d <- est2 - est1; se <- sqrt(se1^2 + se2^2)
  c(d, se, d - Z95 * se, d + Z95 * se)
}

# The road draw (part 2, decision 16; see python/lib.py road_frame).
ROAD_COLS <- c("gameId", "league", "season", "homeTeamId", "roadTeamId", "gameDate", "arenaId", "attendance", "tier",
               "capacity", "share", "censored", "secondArena", "winPctToDate", "roadPriorGames",
               "roadWinPctToDate", "roadLastWinPct", "fri", "sat", "sun")
PROFILE_CRIT <- Z95^2

road_frame <- function(games, cap, records) {
  covid <- rep(FALSE, nrow(games))
  for (lg in names(COVID_SEASONS))
    covid <- covid | (games$league == lg & games$season %in% COVID_SEASONS[[lg]])
  g <- games[games$status == "ok" & !games$neutral & !is.na(games$attendance) & !covid, ]
  blocks <- cap |> select(league, season, homeTeamId, arenaId, tier, capacity)
  home <- records |> select(gameId, homeTeamId = teamId, priorGames, priorWins)
  road <- records |> select(gameId, roadTeamId = teamId, roadPriorGames = priorGames, roadPriorWins = priorWins)
  last <- records |>
    distinct(league, season, teamId, seasonWins, seasonGames) |>
    transmute(league, season = season + 1L, roadTeamId = teamId, roadLastWinPct = seasonWins / seasonGames)
  g |>
    left_join(blocks, by = c("league", "season", "homeTeamId", "arenaId")) |>
    inner_join(home, by = c("gameId", "homeTeamId")) |>
    inner_join(road, by = c("gameId", "roadTeamId")) |>
    left_join(last, by = c("league", "season", "roadTeamId")) |>
    filter(priorGames >= PRIOR_MIN) |>
    mutate(est = tier %in% c("repeat", "flag"),
           share = if_else(est, attendance / capacity, NA_real_),
           censored = if_else(est, attendance / capacity >= 1, NA),
           secondArena = as.integer(tier %in% "secondary"),
           winPctToDate = priorWins / priorGames,
           roadWinPctToDate = if_else(roadPriorGames > 0, roadPriorWins / roadPriorGames, NA_real_),
           wday = as.POSIXlt(as.Date(gameDate))$wday,
           fri = as.integer(wday == 5), sat = as.integer(wday == 6), sun = as.integer(wday == 0)) |>
    select(all_of(ROAD_COLS)) |>
    arrange(gameId)
}

# demandMove and otherVenue (see python/lib.py venue_moves).
venue_moves <- function(frame, cap, venues) {
  main <- cap |> filter(tier != "secondary") |> arrange(desc(games), arenaId) |>
    distinct(league, season, homeTeamId, .keep_all = TRUE) |>
    transmute(league, season, homeTeamId, mainEst = if_else(tier %in% c("repeat", "flag"), capacity, NA_real_))
  nba <- cap |> filter(league == "nba", tier %in% c("repeat", "flag")) |> group_by(arenaId) |>
    summarise(nbaCap = median(capacity), .groups = "drop")
  vc <- venues |> transmute(arenaId, wikiCap = as.numeric(capacity)) |>
    full_join(nba, by = "arenaId") |> transmute(arenaId, venueCap = coalesce(nbaCap, wikiCap))
  frame |>
    left_join(main, by = c("league", "season", "homeTeamId")) |>
    left_join(vc, by = "arenaId") |>
    mutate(demandMove = as.integer(coalesce(secondArena == 1 & !is.na(mainEst) & venueCap > mainEst, FALSE)),
           otherVenue = as.integer(secondArena == 1 & demandMove == 0L)) |>
    select(-mainEst, -venueCap)
}

# Intercept, the covars, then one dummy per level of each factor column
# after its smallest (the base level), named factor_level.
dummy_design <- function(frame, covars, factors) {
  X <- cbind(intercept = rep(1, nrow(frame)))
  for (v in covars) { X <- cbind(X, as.numeric(frame[[v]])); colnames(X)[ncol(X)] <- v }
  for (v in factors) {
    x <- frame[[v]]
    levs <- sort(unique(x))[-1]
    D <- vapply(levs, function(l) as.numeric(x == l), numeric(length(x)))
    if (length(levs)) {
      D <- matrix(D, nrow = length(x))
      colnames(D) <- paste0(v, "_", format(levs, scientific = FALSE, trim = TRUE))
      X <- cbind(X, D)
    }
  }
  X
}

# Effects of k levels from the k - 1 non-base coefficients b (base 0), each
# minus the mean of all k, with delta-method se.
centered <- function(b, cov) {
  k <- length(b) + 1
  A <- rbind(rep(0, k - 1), diag(k - 1)) - 1 / k
  list(est = (A %*% b)[, 1], se = sqrt(rowSums((A %*% cov) * A)))
}

tobit_ll_offset <- function(y, cens, X, cluster, o) tobit_fit(y - o, cens, X, cluster, c = 1 - o)

# The 95% profile-likelihood lower bound for the coefficient of the 0/1
# column dk when every row with dk = 1 is censored (see python/lib.py).
profile_lower <- function(y, cens, X, cluster, dk, ll_sup, tol = 1e-11) {
  deficit <- function(d) {
    fit <- tobit_ll_offset(y, cens, X, cluster, d * dk)
    list(v = 2 * (ll_sup - fit$ll) - PROFILE_CRIT, fit = fit)
  }
  lo <- 0; hi <- 0; step <- 0.1
  while (deficit(hi)$v > 0) { hi <- hi + step; step <- step * 2 }
  step <- 0.1
  while (deficit(lo)$v <= 0) { lo <- lo - step; step <- step * 2 }
  while (hi - lo > tol) {
    mid <- (lo + hi) / 2
    if (deficit(mid)$v > 0) lo <- mid else hi <- mid
  }
  d <- (lo + hi) / 2
  list(d = d, fit = deficit(d)$fit)
}

summary_path <- function(game_id) {
  file.path(SUMMARY, league_from_game_id(game_id), season_from_game_id(game_id),
            paste0(game_id, ".json.gz"))
}

# file() reads gzip transparently.
read_summary <- function(path) jsonlite::read_json(path, simplifyVector = FALSE)

nz <- function(x) if (is.null(x) || identical(x, 0L) || identical(x, 0) || identical(x, "")) NA else x

# The fields this study uses from one V3 response (see python/lib.py).
parse_summary <- function(response) {
  s <- response$boxScoreSummary
  if (is.null(s) || is.null(s$gameId)) {
    return(list(status = "no_record", v3HomeTeamId = NA_real_, v3RoadTeamId = NA_real_,
                isNeutral = NA, attendance = NA_real_, sellout = NA_real_, arenaId = NA_real_,
                arenaName = NA_character_, gameTimeUTC = NA_character_))
  }
  arena <- if (is.null(s$arena)) list() else s$arena
  list(
    status = "ok",
    v3HomeTeamId = as.numeric(nz(s$homeTeamId)),
    v3RoadTeamId = as.numeric(nz(s$awayTeamId)),
    isNeutral = if (is.null(s$isNeutral)) NA else as.logical(s$isNeutral),
    attendance = as.numeric(nz(s$attendance)),
    sellout = if (is.null(s$sellout) || identical(s$sellout, "")) NA_real_ else as.numeric(s$sellout),
    arenaId = as.numeric(nz(arena$arenaId)),
    arenaName = as.character(nz(arena$arenaName)),
    gameTimeUTC = if (is.null(s$gameTimeUTC)) NA_character_ else s$gameTimeUTC
  )
}

# Part 3: star absence (decision 17; see python/lib.py for each rule).
ARCHIVE <- file.path(ROOT, "..", ".pbp-archive", "events")
STAR_SEASONS <- list(nba = 1996:2025, wnba = 1997:2026)
STAR_TOP <- c(nba = 25L, wnba = 10L)
STAR_MIN_GAMES <- 5L
PERSON_MAX <- 1e9
BENCH_FOUL_RE <- "T\\.FOUL|[Tt]echnical|Unsportsmanlike"
EVENT_COLS <- c("gameId", "actionType", "personId", "teamId", "description", "home_id", "away_id")
STAR_VARS <- c("homeStars", "roadStars", "homeOutKnown", "homeOutSurprise", "roadOutKnown", "roadOutSurprise")

archive_path <- function(league, season) file.path(ARCHIVE, sprintf("%s_%d_rs.parquet", league, season))

read_events <- function(league, season) {
  nanoparquet::read_parquet(archive_path(league, season), col_select = EVENT_COLS)
}

# One row per game, team, and player who appears, with points: the first
# "(N PTS)" on each made shot or free throw, the player's largest.
player_games <- function(events) {
  d <- coalesce(events$description, "")
  scoring <- events$actionType %in% c("Made Shot", "Free Throw") & grepl("\\(\\d+ PTS\\)", d)
  pts <- rep(NA_integer_, nrow(events))
  pts[scoring] <- as.integer(sub("^.*?\\((\\d+) PTS\\).*$", "\\1", d[scoring], perl = TRUE))
  bench <- events$actionType %in% "Ejection" | (events$actionType %in% "Foul" & grepl(BENCH_FOUL_RE, d))
  # A missing ID makes the test NA; it counts as false, as in polars.
  keep <- coalesce(events$personId > 0 & events$personId < PERSON_MAX &
                     (events$teamId == events$home_id | events$teamId == events$away_id) & !bench, FALSE)
  tibble::tibble(gameId = events$gameId[keep], teamId = events$teamId[keep], personId = events$personId[keep],
                 pts = pts[keep]) |>
    group_by(gameId, teamId, personId) |>
    summarise(pts = if (all(is.na(pts))) 0L else max(pts, na.rm = TRUE), .groups = "drop") |>
    mutate(teamId = as.numeric(teamId), personId = as.numeric(personId), pts = as.integer(pts)) |>
    arrange(gameId, teamId, personId)
}

# One row per game and side for games in played, with the team's previous
# such game's date that season.
team_games <- function(games, played) {
  g <- games |> filter(gameId %in% played, !is.na(homeTeamId))
  bind_rows(
    g |> transmute(gameId, league, season, gameDate, teamId = homeTeamId, home = 1L),
    g |> transmute(gameId, league, season, gameDate, teamId = roadTeamId, home = 0L)
  ) |>
    mutate(gameDate = as.Date(gameDate), teamId = as.numeric(teamId)) |>
    arrange(league, season, teamId, gameDate, gameId) |>
    group_by(league, season, teamId) |>
    mutate(prevDate = lag(gameDate)) |>
    ungroup()
}

# The stars before each date: the top STAR_TOP[league] by points per game
# over appearances strictly before it, with STAR_MIN_GAMES or more.
stars_to_date <- function(apps, dates) {
  cum <- apps |>
    arrange(league, season, personId, gameDate) |>
    group_by(league, season, personId) |>
    mutate(cpts = cumsum(pts), cgp = row_number()) |>
    ungroup() |>
    select(league, season, personId, cumDate = gameDate, cpts, cgp)
  players <- apps |> distinct(league, season, personId)
  distinct(dates) |>
    inner_join(players, by = c("league", "season"), relationship = "many-to-many") |>
    inner_join(cum, by = join_by(league, season, personId, closest(gameDate > cumDate))) |>
    filter(cgp >= STAR_MIN_GAMES) |>
    mutate(ppg = cpts / cgp) |>
    arrange(league, season, gameDate, desc(ppg), desc(cpts), personId) |>
    group_by(league, season, gameDate) |>
    mutate(rank = row_number()) |>
    ungroup() |>
    filter(rank <= STAR_TOP[league]) |>
    select(league, season, gameDate, personId, rank)
}

# One row per game, team, and star who counts for that team (present or
# absent), with absent and known.
star_rows <- function(pg, tg) {
  side <- tg |> select(gameId, league, season, gameDate, teamId)
  apps <- pg |> inner_join(side, by = c("gameId", "teamId"))
  stars <- stars_to_date(apps, tg |> distinct(league, season, gameDate))
  a <- apps |> select(league, season, personId, appDate = gameDate, t = teamId)
  cand <- stars |>
    left_join(a |> rename(lastDate = appDate, lastTeam = t),
              by = join_by(league, season, personId, closest(gameDate > lastDate))) |>
    left_join(a |> rename(nextDate = appDate, nextTeam = t),
              by = join_by(league, season, personId, closest(gameDate <= nextDate))) |>
    inner_join(tg, by = c("league", "season", "gameDate"), relationship = "many-to-many") |>
    left_join(pg |> select(gameId, personId, appTeam = teamId), by = c("gameId", "personId"))
  cand |>
    mutate(present = coalesce(appTeam == teamId, FALSE),
           absent = coalesce(is.na(appTeam) & lastTeam == teamId & (is.na(nextTeam) | nextTeam == teamId), FALSE)) |>
    filter(present | absent) |>
    mutate(known = absent & coalesce(lastDate < prevDate, FALSE)) |>
    select(gameId, league, teamId, home, personId, absent, known) |>
    arrange(gameId, teamId, personId)
}

# Per game of tg: the six star variables.
star_game_vars <- function(pg, tg) {
  counts <- star_rows(pg, tg) |>
    group_by(gameId, home) |>
    # New names: a summary that reuses a column name shadows it for the
    # later arguments of the same call (dplyr-summarise-sequential-masking).
    summarise(stars = n(), nKnown = sum(known), nSurprise = sum(absent & !known), .groups = "drop") |>
    rename(known = nKnown, surprise = nSurprise)
  out <- tg |> distinct(gameId)
  for (h in c(1L, 0L)) {
    pre <- if (h == 1L) "home" else "road"
    c <- counts |> filter(home == h) |> select(gameId, stars, known, surprise)
    names(c) <- c("gameId", paste0(pre, c("Stars", "OutKnown", "OutSurprise")))
    out <- out |> left_join(c, by = "gameId")
  }
  out |> mutate(across(all_of(STAR_VARS), ~ as.integer(coalesce(.x, 0L)))) |>
    select(gameId, all_of(STAR_VARS)) |> arrange(gameId)
}

# One 0/1 column per level of var except the smallest inside each value of
# within (see python/lib.py nested_dummies).
# One column per level of unit: months since the league-season's first
# game date on the unit's rows, else 0 (see python/lib.py team_trend).
team_trend <- function(frame, unit) {
  d <- as.Date(as.character(frame$gameDate))
  first <- ave(as.numeric(d), frame$league, frame$season, FUN = min)
  t <- (as.numeric(d) - first) / 30
  x <- frame[[unit]]
  levs <- sort(unique(x))
  D <- matrix(vapply(levs, function(l) ifelse(x == l, t, 0), numeric(length(x))), nrow = length(x))
  colnames(D) <- paste0("trend_", format(levs, scientific = FALSE, trim = TRUE))
  D
}

nested_dummies <- function(frame, var, within) {
  p <- distinct(tibble::tibble(w = frame[[within]], v = frame[[var]])) |> arrange(w, v)
  keep <- sort(p$v[duplicated(p$w)])
  x <- frame[[var]]
  D <- matrix(vapply(keep, function(l) as.numeric(x == l), numeric(length(x))), nrow = length(x))
  colnames(D) <- paste0(var, "_", format(keep, scientific = FALSE, trim = TRUE))
  D
}

ARENA_TZ <- c(Eastern = "America/New_York", Central = "America/Chicago", Mountain = "America/Denver",
              Pacific = "America/Los_Angeles")
DAY_GAME_HOUR <- 15L

# The local start hour from a V3 response (see python/lib.py local_hour).
local_hour <- function(response) {
  s <- response$boxScoreSummary
  zone <- s$arena$arenaTimezone; utc <- s$gameTimeUTC
  if (is.null(zone) || !zone %in% names(ARENA_TZ) || is.null(utc) || identical(utc, "")) return(NA_integer_)
  name <- if (zone == "Mountain" && identical(s$arena$arenaState, "AZ")) "America/Phoenix" else ARENA_TZ[[zone]]
  t <- as.POSIXct(substr(utc, 1, 19), format = "%Y-%m-%dT%H:%M:%S", tz = "UTC")
  as.integer(format(t, "%H", tz = name))
}

# gameId and homeGamesLeft: the home team's home games after this one that
# season, over games that are not neutral (see python/lib.py).
home_games_left <- function(games) {
  games |>
    filter(!neutral, !is.na(homeTeamId)) |>
    arrange(league, season, homeTeamId, gameDate, gameId) |>
    group_by(league, season, homeTeamId) |>
    mutate(homeGamesLeft = as.integer(n() - row_number())) |>
    ungroup() |>
    select(gameId, homeGamesLeft)
}

# Part 3, the other drivers (decision 18; see python/lib.py for each rule).
STANDINGS <- file.path(ROOT, "data", "raw", "standings")
RACE_GAMES <- c(nba = 3, wnba = 2)
RACE_LATE <- 0.75
WNBA_LEAGUE_WIDE <- 2016L
NEW_ARENA_DAYS <- 365
SEASON_START <- list(nba = c(10L, 1L), wnba = c(5L, 15L))
RELOCATED_IDS <- c("nba 1610612740 2002")

standings_path <- function(league, season) file.path(STANDINGS, sprintf("%s_%d.json.gz", league, season))

parse_standings <- function(response) {
  rs <- response$resultSets[[1]]
  h <- unlist(rs$headers)
  col <- function(name) vapply(rs$rowSet, function(r) r[[match(name, h)]], FUN.VALUE = if (name %in% c("Conference", "TeamCity")) character(1) else numeric(1))
  tibble::tibble(teamId = col("TeamID"), conference = col("Conference"), teamCity = col("TeamCity"),
                 wins = as.integer(col("WINS")), losses = as.integer(col("LOSSES"))) |>
    arrange(teamId)
}

read_standings <- function(league, season) parse_standings(jsonlite::read_json(standings_path(league, season)))

postseason_path <- function(league, season, kind) {
  year <- if (league == "nba") season + 1L else season
  file.path(GAMELOGS, sprintf("%s_%d_%s.csv", league, year, kind))
}

postseason_teams <- function(league, season) {
  ids <- numeric()
  for (kind in c("po", "pi")) {
    p <- postseason_path(league, season, kind)
    if (file.exists(p)) ids <- c(ids, as.numeric(readr::read_csv(p, col_types = readr::cols(.default = "c"),
                                                                 progress = FALSE)$TEAM_ID))
  }
  sort(unique(ids))
}

race_groups <- function(standings, post) {
  g <- standings |>
    mutate(grp = if_else(league == "wnba" & season >= WNBA_LEAGUE_WIDE, "League", conference))
  k <- g |> inner_join(post, by = c("league", "season", "teamId")) |>
    count(league, season, grp, name = "k")
  g |> left_join(k, by = c("league", "season", "grp")) |>
    mutate(k = as.integer(coalesce(k, 0L))) |>
    select(league, season, teamId, grp, k)
}

race_vars <- function(records, dates, groups) {
  r <- records |> inner_join(groups, by = c("league", "season", "teamId"))
  cum <- r |> arrange(gameDate) |> group_by(league, season, teamId) |>
    mutate(diff = cumsum(2L * win - 1L)) |> ungroup() |>
    select(league, season, teamId, d = gameDate, diff)
  grid <- dates |>
    inner_join(groups, by = c("league", "season"), relationship = "many-to-many") |>
    left_join(cum, by = join_by(league, season, teamId, closest(gameDate > d))) |>
    mutate(diff = coalesce(as.numeric(diff), 0))
  nth_or_na <- function(v, i) if (i >= 1 && i <= length(v)) v[i] else NA_real_
  lines <- grid |>
    group_by(league, season, gameDate, grp) |>
    summarise(lineIn = nth_or_na(sort(diff, decreasing = TRUE), first(k)),
              lineOut = nth_or_na(sort(diff, decreasing = TRUE), first(k) + 1L), .groups = "drop")
  own <- grid |>
    inner_join(lines, by = c("league", "season", "gameDate", "grp")) |>
    mutate(gamesFromLine = if_else(coalesce(diff > lineOut, FALSE), (diff - lineOut) / 2, (lineIn - diff) / 2))
  r |>
    left_join(own |> select(league, season, gameDate, teamId, gamesFromLine),
              by = c("league", "season", "gameDate", "teamId")) |>
    mutate(inRace = as.integer(coalesce(priorGames >= RACE_LATE * seasonGames &
                                          gamesFromLine <= RACE_GAMES[league], FALSE))) |>
    select(gameId, teamId, gamesFromLine, inRace) |>
    arrange(gameId, teamId)
}

new_arenas <- function(openings) {
  o <- as.Date(ifelse(is.na(openings$reopened) | openings$reopened == "", openings$opened, openings$reopened))
  start <- as.Date(vapply(seq_len(nrow(openings)), function(i) {
    md <- SEASON_START[[openings$league[i]]]
    sprintf("%d-%02d-%02d", as.integer(openings$firstSeason[i]), md[1], md[2])
  }, character(1)))
  keep <- as.numeric(start - o) <= NEW_ARENA_DAYS
  tibble::tibble(league = openings$league[keep], teamId = as.numeric(openings$teamId[keep]),
                 firstSeason = as.integer(openings$firstSeason[keep]))
}

SIGMA_PRE <- c(1989L, 1993L); SIGMA_BOOM <- c(1994L, 1999L); SIGMA_POST <- c(2000L, 2004L)

# teamId, group ("mover" or "stayer") for decision 19, NBA only; see
# python/lib.py arena_groups.
arena_groups <- function(openings, presence) {
  lo <- SIGMA_PRE[1]; hi <- SIGMA_POST[2]
  o <- openings |> filter(league == "nba")
  counted <- new_arenas(o)
  key <- paste(counted$teamId, counted$firstSeason)
  full <- presence |> filter(league == "nba", season >= lo, season <= hi) |> group_by(teamId) |>
    summarise(n = n_distinct(season)) |> filter(n == hi - lo + 1) |> pull(teamId) |> sort()
  rows <- lapply(full, function(t) {
    moves <- o$firstSeason[o$teamId == t & o$firstSeason >= lo & o$firstSeason <= hi]
    if (length(moves) == 0) return(tibble::tibble(teamId = t, group = "stayer"))
    if (length(moves) == 1 && paste(t, moves) %in% key && moves >= SIGMA_BOOM[1] && moves <= SIGMA_BOOM[2])
      return(tibble::tibble(teamId = t, group = "mover"))
    NULL
  })
  out <- bind_rows(rows)
  if (nrow(out) == 0) tibble::tibble(teamId = numeric(), group = character()) else out
}

arena_vars <- function(frame, arenas) {
  j <- frame |> distinct(league, season, homeTeamId) |>
    left_join(arenas |> rename(homeTeamId = teamId), by = c("league", "homeTeamId"), relationship = "many-to-many") |>
    mutate(age = season - firstSeason) |>
    group_by(league, season, homeTeamId) |>
    summarise(newArena1 = as.integer(sum(age == 0, na.rm = TRUE)),
              newArena23 = as.integer(sum(age >= 1 & age <= 2, na.rm = TRUE)), .groups = "drop")
  frame |> left_join(j, by = c("league", "season", "homeTeamId"))
}

CITY_ALIASES <- c(LA = "Los Angeles")

team_seasons <- function(presence) {
  presence |>
    mutate(teamCity = ifelse(!is.na(teamCity) & teamCity %in% names(CITY_ALIASES),
                             unname(CITY_ALIASES[teamCity]), teamCity)) |>
    arrange(league, teamId, season) |>
    group_by(league, teamId) |>
    mutate(prev = lag(season), prevCity = lag(teamCity)) |>
    group_by(league, teamId, teamCity) |>
    mutate(cityFirst = min(season)) |>
    ungroup() |>
    mutate(moved = paste(league, format(teamId, scientific = FALSE), season) %in% RELOCATED_IDS,
           fresh = is.na(prev) | season - prev > 1,
           city = coalesce(prev == season - 1 & teamCity != prevCity & cityFirst == season, FALSE)) |>
    transmute(league, teamId, season, expansion1 = as.integer(fresh & !moved),
              relocation1 = as.integer(moved | city))
}
