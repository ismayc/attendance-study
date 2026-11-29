# The arena-boom test of the NBA sigma drop in R (decision 19): the same
# tables as python/12_sigma_arena.py, from R's own game and capacity tables
# (data/games_r.csv, data/capacity_r.csv), written to data/*_r.csv for
# python/03_reconcile.py.
# Run from the repo root after R/attendance.R:  Rscript R/sigma_arena.R

ATT_ROOT <- "."
source(file.path("R", "functions.R"))

games <- readr::read_csv(file.path(ROOT, "data", "games_r.csv"),
                         col_types = readr::cols(gameId = "c", .default = readr::col_guess()))
cap <- readr::read_csv(file.path(ROOT, "data", "capacity_r.csv"), show_col_types = FALSE)
pairs <- distinct(games, league, season)
pairs <- distinct(bind_rows(pairs, mutate(pairs, season = season - 1L)))
logs <- bind_rows(lapply(seq_len(nrow(pairs)), function(i) {
  if (file.exists(log_path(pairs$league[i], pairs$season[i]))) read_log(pairs$league[i], pairs$season[i])
}))
frame <- model_frame(games, cap, win_records(logs))

presence <- logs |>
  transmute(league = league_from_game_id(GAME_ID), season = season_from_game_id(GAME_ID),
            teamId = as.numeric(TEAM_ID)) |>
  filter(league == "nba", season >= SIGMA_PRE[1], season <= SIGMA_POST[2]) |> distinct()
groups <- arena_groups(readr::read_csv(file.path(ROOT, "reference", "arena_openings.csv"),
                                       col_types = readr::cols(reopened = "c", opened = "c")), presence)

share <- frame |> filter(league == "nba", !is.na(share))
keep <- share |> group_by(season) |> summarise(teams = n_distinct(homeTeamId)) |> filter(teams >= SHARE_TEAMS_MIN)
d <- share |>
  filter(season %in% keep$season, tier == "repeat") |>
  mutate(window = case_when(season >= SIGMA_PRE[1] & season <= SIGMA_PRE[2] ~ "pre",
                            season >= SIGMA_POST[1] & season <= SIGMA_POST[2] ~ "post")) |>
  filter(!is.na(window)) |>
  inner_join(groups |> rename(homeTeamId = teamId), by = "homeTeamId") |>
  arrange(gameId)

clusters <- function(d) paste(format(d$homeTeamId, scientific = FALSE), d$season, sep = "-")
CELLS <- list(c("stayer", "pre"), c("stayer", "post"), c("mover", "pre"), c("mover", "post"))
RATIOS <- c(post = 2, mover = 3, moverPost = 4)

# The era model's design; for franchise_window, franchise-window dummies
# less one base per window (see python/12_sigma_arena.py design).
design <- function(m, model) {
  X <- design_matrix(m)
  if (model == "franchise") return(X)
  cbind(X[, !startsWith(colnames(X), "team_"), drop = FALSE], nested_dummies(m, "unit", "window"))
}

fit_scale <- function(m, model, scale, dropped) {
  X <- design(m, model)
  if (qr(X)$rank < ncol(X)) stop(sprintf("%s: design rank %d of %d columns", model, qr(X)$rank, ncol(X)))
  post <- as.numeric(m$window == "post"); mover <- as.numeric(m$group == "mover")
  Z <- cbind(1, post, mover, mover * post)
  if (scale == "share") {
    y <- pmin(m$share, 1); cc <- 1
  } else {
    capk <- m$capacity / 1000
    y <- pmin(m$attendance / 1000, capk); cc <- capk
  }
  cl <- clusters(m)
  fit <- tobit_het_fit(y, m$censored, X, Z, cl, cc)
  p <- ncol(X)
  V <- fit$cov[p + 1:4, p + 1:4]
  extra <- list(n = fit$n, censored = fit$censored, clusters = length(unique(cl)),
                movers = n_distinct(m$homeTeamId[m$group == "mover"]),
                stayers = n_distinct(m$homeTeamId[m$group == "stayer"]),
                moversPost = n_distinct(m$homeTeamId[m$group == "mover" & m$window == "post"]),
                droppedTeams = dropped)
  row <- function(term, est, se, lo, hi) tibble::tibble(model = model, scale = scale, term = term, estimate = est,
                                                         se = se, lo = lo, hi = hi, !!!extra)
  rows <- lapply(CELLS, function(cell) {
    z <- c(1, cell[2] == "post", cell[1] == "mover", cell[1] == "mover" && cell[2] == "post")
    lg <- sum(z * fit$g); se <- sqrt((t(z) %*% V %*% z)[1, 1])
    row(paste("sigma", cell[1], cell[2], sep = "_"), exp(lg), se, exp(lg - Z95 * se), exp(lg + Z95 * se))
  })
  rows <- c(rows, lapply(names(RATIOS), function(term) {
    j <- RATIOS[[term]]; g <- fit$g[j]; se <- sqrt(V[j, j])
    row(paste0("ratio_", term), exp(g), se, exp(g - Z95 * se), exp(g + Z95 * se))
  }))
  rows <- c(rows, lapply(c("winPctToDate", "lastWinPct"), function(term) {
    j <- match(term, colnames(X)); est <- WIN_STEP * fit$b[j]; se <- WIN_STEP * sqrt(fit$cov[j, j])
    row(term, est, se, est - Z95 * se, est + Z95 * se)
  }))
  bind_rows(rows)
}

out <- bind_rows(lapply(c(TRUE, FALSE), function(split) {
  model <- if (split) "franchise_window" else "franchise"
  u <- d |> mutate(unit = if (split) homeTeamId * 10 + as.numeric(window == "post") else homeTeamId)
  allc <- u |> group_by(unit) |> summarise(a = all(censored)) |> filter(a) |> pull(unit) |> sort()
  m <- u |> filter(!unit %in% allc)
  label <- if (split) {
    vapply(allc, function(x) sprintf("%s-%s", format(x %/% 10, scientific = FALSE),
                                     if (x %% 10 == 1) "post" else "pre"), character(1))
  } else format(allc, scientific = FALSE)
  dropped <- paste(label, collapse = " ")
  bind_rows(fit_scale(m, model, "share", dropped), fit_scale(m, model, "attendance", dropped))
}))

teams <- d |> group_by(homeTeamId, group, window) |>
  summarise(games = n(), capacity = mean(capacity), censoredShare = mean(censored), .groups = "drop") |>
  tidyr::pivot_wider(names_from = window, values_from = c(games, capacity, censoredShare), names_sep = "_")
for (col in c("games_pre", "games_post", "capacity_pre", "capacity_post", "censoredShare_pre", "censoredShare_post"))
  if (!col %in% names(teams)) teams[[col]] <- NA_real_
teams <- teams |>
  select(homeTeamId, group, games_pre, games_post, capacity_pre, capacity_post, censoredShare_pre,
         censoredShare_post) |>
  arrange(group, homeTeamId)

readr::write_csv(out, file.path(ROOT, "data", "sigma_arena_r.csv"), na = "")
readr::write_csv(teams, file.path(ROOT, "data", "sigma_arena_teams_r.csv"), na = "")
cat(sprintf("sigma arena (R): %d rows, %d teams\n", nrow(out), nrow(teams)))
