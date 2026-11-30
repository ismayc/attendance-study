# Part 1 in R: the same tables as python/06_win_model.py, from R's
# own game and capacity tables (data/games_r.csv, data/capacity_r.csv),
# written to data/*_r.csv for python/03_reconcile.py.
# Run from the repo root after R/attendance.R:  Rscript R/win_model.R

ATT_ROOT <- "."
source(file.path("R", "functions.R"))

REPORT <- c("winPctToDate", "lastWinPct", "fri", "sat", "sun")
GRID <- round(0.2 + 0.05 * (0:12), 2)

games <- readr::read_csv(file.path(ROOT, "data", "games_r.csv"),
                         col_types = readr::cols(gameId = "c", .default = readr::col_guess()))
cap <- readr::read_csv(file.path(ROOT, "data", "capacity_r.csv"), show_col_types = FALSE)
pairs <- distinct(games, league, season)
pairs <- distinct(bind_rows(pairs, mutate(pairs, season = season - 1L)))
logs <- bind_rows(lapply(seq_len(nrow(pairs)), function(i) {
  if (file.exists(log_path(pairs$league[i], pairs$season[i]))) read_log(pairs$league[i], pairs$season[i])
}))
frame <- model_frame(games, cap, win_records(logs))

clusters <- function(d) paste(format(d$homeTeamId, scientific = FALSE), d$season, sep = "-")

term_rows <- function(league, model, names, b, cov, scale, extra) {
  bind_rows(lapply(REPORT, function(term) {
    j <- match(term, names)
    k <- if (startsWith(term, "win") || startsWith(term, "last")) WIN_STEP else 1
    est <- k * b[j]; se <- k * sqrt(cov[j, j])
    v <- c(est, est - Z95 * se, est + Z95 * se)
    if (scale == "percent") v <- 100 * (exp(v) - 1)
    tibble::tibble(league = league, model = model, term = term, scale = scale,
                   estimate = v[1], se = se, lo = v[2], hi = v[3], !!!extra)
  })) |>
    bind_rows(contrast_row(league, model, names, b, cov, scale, extra))
}

# Last season's effect minus this season's, per +10 points, from the full
# covariance: the test behind any claim that one record matters more.
contrast_row <- function(league, model, names, b, cov, scale, extra) {
  a <- numeric(nrow(cov))
  a[match("lastWinPct", names)] <- WIN_STEP
  a[match("winPctToDate", names)] <- -WIN_STEP
  est <- sum(a[seq_along(b)] * b)
  se <- sqrt(drop(t(a) %*% cov %*% a))
  v <- c(est, est - Z95 * se, est + Z95 * se)
  if (scale == "percent") v <- 100 * (exp(v) - 1)
  tibble::tibble(league = league, model = model, term = "lastMinusThis", scale = scale,
                 estimate = v[1], se = se, lo = v[2], hi = v[3], !!!extra)
}

share_sample <- function(frame, lg) {
  d <- frame |> filter(league == lg, !is.na(share))
  keep <- d |> group_by(season) |> summarise(teams = n_distinct(homeTeamId)) |>
    filter(teams >= SHARE_TEAMS_MIN)
  d |> filter(season %in% keep$season)
}

# by_franchise: the same fit with standard errors clustered by franchise
# instead of team-season (model "tobit_share_franchise_se").
fit_tobit <- function(d, lg, model = "tobit_share", by_franchise = FALSE) {
  dropped <- d |> group_by(homeTeamId) |> summarise(all = all(censored)) |> filter(all)
  dropped <- sort(dropped$homeTeamId)
  m <- d |> filter(!homeTeamId %in% dropped)
  X <- design_matrix(m)
  y <- pmin(m$share, 1)
  cl <- if (by_franchise) format(m$homeTeamId, scientific = FALSE) else clusters(m)
  fit <- tobit_fit(y, m$censored, X, cl)
  extra <- list(n = fit$n, censored = fit$censored, clusters = length(unique(cl)),
                droppedTeams = paste(format(dropped, scientific = FALSE), collapse = " "))
  p <- ncol(X)
  se_s <- sqrt(fit$cov[p + 1, p + 1])
  # This season's effect per +10 points as a share of sigma (delta method).
  j <- match("winPctToDate", colnames(X))
  r <- WIN_STEP * fit$b[j] / fit$s
  gr <- numeric(p + 1)
  gr[j] <- WIN_STEP / fit$s
  gr[p + 1] <- -WIN_STEP * fit$b[j] / fit$s^2
  se_r <- sqrt(drop(t(gr) %*% fit$cov %*% gr))
  rows <- bind_rows(
    term_rows(lg, model, colnames(X), fit$b, fit$cov, "share", extra),
    tibble::tibble(league = lg, model = model, term = "sigma", scale = "share",
                   estimate = fit$s, se = se_s, lo = fit$s - Z95 * se_s, hi = fit$s + Z95 * se_s,
                   !!!extra),
    tibble::tibble(league = lg, model = model, term = "winPerSigma", scale = "ratio",
                   estimate = unname(r), se = se_r, lo = unname(r) - Z95 * se_r, hi = unname(r) + Z95 * se_r,
                   !!!extra))
  xbar <- colMeans(X)
  xbar["lastWinPct"] <- 0.5
  curve <- bind_rows(lapply(GRID, function(w) {
    x <- xbar; x["winPctToDate"] <- w
    mu <- sum(x * fit$b); s <- fit$s
    q <- (mu - 1) / s; d_ <- (1 - mu) / s
    ps <- pnorm(q)
    es <- mu * pnorm(d_) - s * dnorm(d_) + (1 - pnorm(d_))
    gp <- c(dnorm(q) * x / s, -dnorm(q) * (mu - 1) / s^2)
    ge <- c(pnorm(d_) * x, -dnorm(d_))
    sp <- sqrt(sum(gp * (fit$cov %*% gp))); se_ <- sqrt(sum(ge * (fit$cov %*% ge)))
    tibble::tibble(league = lg, winPct = w, pSellout = ps, pLo = ps - Z95 * sp, pHi = ps + Z95 * sp,
                   expShare = es, eLo = es - Z95 * se_, eHi = es + Z95 * se_)
  }))
  list(rows = rows, curve = curve)
}

fit_ols <- function(d, lg) {
  X <- design_matrix(d)
  fit <- ols_fit(log(d$attendance), X, clusters(d))
  extra <- list(n = fit$n, censored = NA_integer_, clusters = length(unique(clusters(d))),
                droppedTeams = "")
  term_rows(lg, "ols_log_attendance", colnames(X), fit$b, fit$cov, "percent", extra)
}

bins <- function(d, lg) {
  bind_rows(lapply(seq_along(WIN_BINS), function(i) {
    b <- d |> filter(winPctToDate >= WIN_BINS[[i]][1], winPctToDate < WIN_BINS[[i]][2])
    n <- nrow(b); k <- sum(b$censored)
    w <- if (n) wilson(k, n) else c(NA_real_, NA_real_)
    tibble::tibble(league = lg, bin = WIN_BIN_LABELS[i], games = n, sellouts = k,
                   selloutShare = if (n) k / n else NA_real_, lo = w[1], hi = w[2])
  }))
}

ERA_TERMS <- c("winPctToDate", "lastWinPct", "winPerSigma")

# Model 1 on the NBA share sample, one fit per era, then each later era
# minus the first for ERA_TERMS.
eras <- function(d) {
  rows <- bind_rows(lapply(NBA_ERAS, function(e) {
    fit_tobit(d |> filter(season >= e[1], season <= e[2]), "nba")$rows |>
      mutate(era = paste0(e[1], "-", e[2]))
  }))
  first <- paste0(NBA_ERAS[[1]][1], "-", NBA_ERAS[[1]][2])
  diffs <- bind_rows(lapply(NBA_ERAS[-1], function(e) {
    label <- paste0(e[1], "-", e[2])
    bind_rows(lapply(ERA_TERMS, function(term) {
      a <- rows[rows$era == first & rows$term == term, ]
      b <- rows[rows$era == label & rows$term == term, ]
      v <- diff_interval(a$estimate, a$se, b$estimate, b$se)
      tibble::tibble(league = "nba", era = paste(label, "minus", first), term = term,
                     estimate = v[1], se = v[2], lo = v[3], hi = v[4], n = NA_integer_,
                     censored = NA_integer_, clusters = NA_integer_, droppedTeams = "")
    }))
  }))
  bind_rows(rows, diffs) |>
    select(league, era, term, estimate, se, lo, hi, n, censored, clusters, droppedTeams)
}

# Decision 20: a Tobit with a per-game censoring point from outcome
# (log_outcome or flag_outcome), the model 1 design, team-season clusters
# (see fit_censored in python/06_win_model.py).
fit_censored <- function(d, lg, model, era, outcome, scale) {
  o <- outcome(d)
  dropped <- tibble::tibble(homeTeamId = d$homeTeamId, c = o$cens) |> group_by(homeTeamId) |>
    summarise(all = all(c)) |> filter(all)
  dropped <- sort(dropped$homeTeamId)
  m <- d |> filter(!homeTeamId %in% dropped)
  o <- outcome(m)
  X <- design_matrix(m)
  rk <- qr(X)$rank
  if (rk < ncol(X)) stop(sprintf("%s %s %s: design rank %d of %d columns", model, lg, era, rk, ncol(X)))
  cl <- clusters(m)
  fit <- tobit_fit(o$y, o$cens, X, cl, c = o$c)
  extra <- list(n = fit$n, censored = fit$censored, clusters = length(unique(cl)),
                droppedTeams = paste(format(dropped, scientific = FALSE), collapse = " "))
  p <- ncol(X)
  se_s <- sqrt(fit$cov[p + 1, p + 1])
  lin <- bind_rows(lapply(c("winPctToDate", "lastWinPct"), function(term) {
    j <- match(term, colnames(X)); se <- WIN_STEP * sqrt(fit$cov[j, j]); est <- WIN_STEP * fit$b[j]
    tibble::tibble(league = lg, model = model, term = paste0(term, "Linear"), scale = "linear",
                   estimate = unname(est), se = se, lo = unname(est) - Z95 * se, hi = unname(est) + Z95 * se,
                   !!!extra)
  }))
  bind_rows(
    term_rows(lg, model, colnames(X), fit$b, fit$cov, scale, extra),
    tibble::tibble(league = lg, model = model, term = "sigma", scale = if (scale == "percent") "log" else scale,
                   estimate = fit$s, se = se_s, lo = fit$s - Z95 * se_s, hi = fit$s + Z95 * se_s, !!!extra),
    lin) |>
    mutate(era = era)
}

kept <- function(frame) {
  rows <- list()
  add <- function(x) rows[[length(rows) + 1]] <<- x
  maxc <- function(f) log_outcome(f, max_censored = TRUE)
  for (lg in c("nba", "wnba")) {
    est <- share_sample(frame, lg); every <- frame |> filter(league == lg)
    # The bound-block games model 1 leaves out: games (n), games at their
    # block maximum (censored), and team-seasons (clusters).
    b <- every |> filter(tier == "bound")
    add(tibble::tibble(league = lg, model = "bound_blocks", era = "all", term = "count", scale = "count",
                       estimate = NA_real_, se = NA_real_, lo = NA_real_, hi = NA_real_, n = nrow(b),
                       censored = sum(b$attendance >= b$capacity),
                       clusters = nrow(distinct(b, season, homeTeamId)), droppedTeams = ""))
    add(fit_censored(est, lg, "tobit_log_est", "all", log_outcome, "percent"))
    add(fit_censored(every, lg, "tobit_log_all", "all", log_outcome, "percent"))
    add(fit_censored(every, lg, "tobit_log_all_maxcens", "all", maxc, "percent"))
  }
  nba_est <- share_sample(frame, "nba"); nba_all <- frame |> filter(league == "nba")
  for (e in NBA_ERAS) {
    era <- paste0(e[1], "-", e[2])
    add(fit_censored(nba_est |> filter(season >= e[1], season <= e[2]), "nba", "tobit_log_est", era,
                     log_outcome, "percent"))
    add(fit_censored(nba_all |> filter(season >= e[1], season <= e[2]), "nba", "tobit_log_all", era,
                     log_outcome, "percent"))
  }
  add(fit_censored(nba_est, "nba", "tobit_share_flagcens", "all", flag_outcome, "share"))
  e <- NBA_ERAS[[length(NBA_ERAS)]]
  add(fit_censored(nba_est |> filter(season >= e[1], season <= e[2]), "nba", "tobit_share_flagcens",
                   paste0(e[1], "-", e[2]), flag_outcome, "share"))
  out <- bind_rows(rows)
  first <- paste0(NBA_ERAS[[1]][1], "-", NBA_ERAS[[1]][2])
  diffs <- list()
  for (model in c("tobit_log_est", "tobit_log_all")) for (e in NBA_ERAS[-1]) {
    label <- paste0(e[1], "-", e[2])
    for (term in c("winPctToDate", "lastWinPct")) {
      a <- out[out$model == model & out$era == first & out$term == paste0(term, "Linear"), ]
      b <- out[out$model == model & out$era == label & out$term == paste0(term, "Linear"), ]
      v <- diff_interval(a$estimate, a$se, b$estimate, b$se)
      diffs[[length(diffs) + 1]] <- tibble::tibble(
        league = "nba", model = model, era = paste(label, "minus", first), term = term, scale = "logPoints",
        estimate = 100 * v[1], se = 100 * v[2], lo = 100 * v[3], hi = 100 * v[4], n = NA_integer_,
        censored = NA_integer_, clusters = NA_integer_, droppedTeams = "")
    }
  }
  bind_rows(out, bind_rows(diffs)) |>
    select(league, model, era, term, scale, estimate, se, lo, hi, n, censored, clusters, droppedTeams)
}

# Decision 21: model 1 or model 2 with phase_design (see fit_phase in
# python/06_win_model.py).
combo <- function(a, b, cov, scale) {
  est <- sum(a[seq_along(b)] * b); se <- sqrt(drop(t(a) %*% cov %*% a))
  v <- c(est, est - Z95 * se, est + Z95 * se)
  if (scale == "percent") v <- 100 * (exp(v) - 1)
  c(v[1], se, v[2], v[3])
}

fit_phase <- function(d, lg, model) {
  dropped <- numeric(0)
  if (model == "tobit_share") {
    dropped <- d |> group_by(homeTeamId) |> summarise(all = all(censored)) |> filter(all)
    dropped <- sort(dropped$homeTeamId)
  }
  m <- d |> filter(!homeTeamId %in% dropped)
  X <- phase_design(m)
  rk <- qr(X)$rank
  if (rk < ncol(X)) stop(sprintf("phase %s %s: design rank %d of %d columns", model, lg, rk, ncol(X)))
  cl <- clusters(m)
  if (model == "tobit_share") {
    fit <- tobit_fit(pmin(m$share, 1), m$censored, X, cl)
    scale <- "share"; ncens <- fit$censored
  } else {
    fit <- ols_fit(log(m$attendance), X, cl)
    scale <- "percent"; ncens <- NA_integer_
  }
  extra <- list(n = fit$n, censored = ncens, clusters = length(unique(cl)),
                droppedTeams = paste(format(dropped, scientific = FALSE), collapse = " "))
  size <- nrow(fit$cov); nm <- colnames(X)
  ph <- phase_index(m$priorGames, m$seasonGames)
  vec <- function(term, phase) {
    a <- numeric(size)
    if (term == "lastMinusThis") {
      a[match(paste0("lastWinPct_", phase), nm)] <- WIN_STEP
      a[match(paste0("winPctToDate_", phase), nm)] <- -WIN_STEP
    } else a[match(paste0(term, "_", phase), nm)] <- WIN_STEP
    a
  }
  row <- function(phase, term, a) {
    v <- combo(a, fit$b, fit$cov, scale)
    tibble::tibble(league = lg, model = model, phase = phase, term = term, scale = scale,
                   estimate = v[1], se = v[2], lo = v[3], hi = v[4], !!!extra)
  }
  rows <- list()
  for (k in seq_along(PHASES)) {
    phase <- PHASES[k]; sel <- ph == k - 1
    rows[[length(rows) + 1]] <- tibble::tibble(
      league = lg, model = model, phase = phase, term = "games", scale = "count", estimate = NA_real_,
      se = NA_real_, lo = NA_real_, hi = NA_real_, n = sum(sel),
      censored = if (model == "tobit_share") sum(m$censored[sel]) else NA_integer_,
      clusters = length(unique(cl[sel])), droppedTeams = "")
    for (term in c("winPctToDate", "lastWinPct", "lastMinusThis"))
      rows[[length(rows) + 1]] <- row(phase, term, vec(term, phase))
    if (k > 1) {
      a <- numeric(size); a[match(paste0("phase_", phase), nm)] <- 1
      rows[[length(rows) + 1]] <- row(phase, "phaseShift", a)
    }
  }
  for (term in c("winPctToDate", "lastWinPct", "lastMinusThis"))
    rows[[length(rows) + 1]] <- row("late minus early", term, vec(term, "late") - vec(term, "early"))
  bind_rows(rows)
}

phases <- function(frame) {
  bind_rows(fit_phase(share_sample(frame, "nba"), "nba", "tobit_share"),
            fit_phase(share_sample(frame, "wnba"), "wnba", "tobit_share"),
            fit_phase(frame |> filter(league == "wnba"), "wnba", "ols_log_attendance")) |>
    select(league, model, phase, term, scale, estimate, se, lo, hi, n, censored, clusters, droppedTeams)
}

model <- list(); curve <- list(); sell <- list()
for (lg in c("nba", "wnba")) {
  d <- share_sample(frame, lg)
  f <- fit_tobit(d, lg)
  model[[length(model) + 1]] <- f$rows
  curve[[length(curve) + 1]] <- f$curve
  sell[[length(sell) + 1]] <- bins(d, lg)
  if (lg == "nba") model[[length(model) + 1]] <- fit_tobit(d, lg, "tobit_share_franchise_se", TRUE)$rows
}
model[[length(model) + 1]] <- fit_ols(frame |> filter(league == "wnba"), "wnba")

readr::write_csv(bind_rows(model), file.path(ROOT, "data", "win_model_r.csv"), na = "")
readr::write_csv(bind_rows(curve) |> arrange(league, winPct), file.path(ROOT, "data", "win_curve_r.csv"), na = "")
readr::write_csv(eras(share_sample(frame, "nba")), file.path(ROOT, "data", "win_model_era_r.csv"), na = "")
readr::write_csv(bind_rows(sell), file.path(ROOT, "data", "sellout_by_win_r.csv"), na = "")
readr::write_csv(kept(frame), file.path(ROOT, "data", "win_model_kept_r.csv"), na = "")
readr::write_csv(phases(frame), file.path(ROOT, "data", "win_model_phase_r.csv"), na = "")
cat(sprintf("win model (R): %d model rows, %d games in the model table\n", nrow(bind_rows(model)), nrow(frame)))
