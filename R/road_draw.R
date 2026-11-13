# Part 2 in R: the same two tables as python/07_road_draw.py, from R's own
# game and capacity tables (data/games_r.csv, data/capacity_r.csv),
# written to data/*_r.csv for python/03_reconcile.py.
# Run from the repo root after R/attendance.R:  Rscript R/road_draw.R
# The pooled NBA record fit takes a few minutes (dense design, about 800
# columns on 27,000 rows).

ATT_ROOT <- "."
source(file.path("R", "functions.R"))

COVARS <- c("winPctToDate", "fri", "sat", "sun")
RECORD_TERMS <- c("roadWinPctToDate", "roadLastWinPct")

games <- readr::read_csv(file.path(ROOT, "data", "games_r.csv"),
                         col_types = readr::cols(gameId = "c", .default = readr::col_guess()))
cap <- readr::read_csv(file.path(ROOT, "data", "capacity_r.csv"), show_col_types = FALSE)
pairs <- distinct(games, league, season)
pairs <- distinct(bind_rows(pairs, mutate(pairs, season = season - 1L)))
logs <- bind_rows(lapply(seq_len(nrow(pairs)), function(i) {
  if (file.exists(log_path(pairs$league[i], pairs$season[i]))) read_log(pairs$league[i], pairs$season[i])
}))
venues <- readr::read_csv(file.path(ROOT, "reference", "venue_capacity.csv"), show_col_types = FALSE)
frame <- venue_moves(road_frame(games, cap, win_records(logs)), cap, venues)
abbr <- logs |>
  transmute(league = league_from_game_id(GAME_ID), season = season_from_game_id(GAME_ID),
            roadTeamId = as.numeric(TEAM_ID), team = TEAM_ABBREVIATION) |>
  distinct(league, season, roadTeamId, .keep_all = TRUE)

clusters <- function(d) paste(format(d$homeTeamId, scientific = FALSE), d$season, sep = "-")

nba_seasons <- function(frame) {
  frame |> filter(league == "nba", !is.na(share)) |> group_by(season) |>
    summarise(n = n_distinct(homeTeamId)) |> filter(n >= SHARE_TEAMS_MIN) |> pull(season) |> sort()
}

draw_rows <- function(lg, s, teams, scale, games, cens, est, se, lo, hi, bound, dropped) {
  tibble::tibble(league = lg, season = as.integer(s), roadTeamId = teams, scale = scale,
                 games = as.integer(games), censored = as.integer(cens), estimate = est, se = se,
                 lo = lo, hi = hi, bound = bound, droppedHomeTeams = dropped)
}

nba_season <- function(frame, s) {
  d <- frame |> filter(league == "nba", season == s, !is.na(share))
  allc <- d |> group_by(homeTeamId) |> summarise(a = all(censored)) |> filter(a) |> pull(homeTeamId) |> sort()
  d <- d |> filter(!homeTeamId %in% allc)
  dropped <- paste(format(allc, scientific = FALSE), collapse = " ")
  full <- d |> group_by(roadTeamId) |> summarise(a = all(censored)) |> filter(a) |> pull(roadTeamId) |> sort()
  m <- d |> filter(!roadTeamId %in% full)
  X <- dummy_design(m, COVARS, c("homeTeamId", "roadTeamId"))
  fit <- tobit_fit(pmin(m$share, 1), m$censored, X, clusters(m))
  rj <- which(startsWith(colnames(X), "roadTeamId_"))
  ce <- centered(fit$b[rj], fit$cov[rj, rj, drop = FALSE])
  roads <- sort(unique(m$roadTeamId))
  cnt <- m |> group_by(roadTeamId) |> summarise(n = n(), c = sum(censored)) |> arrange(roadTeamId)
  rows <- draw_rows("nba", s, roads, "share", cnt$n, cnt$c, ce$est, ce$se,
                    ce$est - Z95 * ce$se, ce$est + Z95 * ce$se, FALSE, dropped)
  for (k in full) {
    dkf <- d |> filter(roadTeamId %in% c(roads, k))
    Xh <- dummy_design(dkf, COVARS, "homeTeamId")
    Xk <- cbind(Xh, vapply(roads[-1], function(t) as.numeric(dkf$roadTeamId == t), numeric(nrow(dkf))))
    dk <- as.numeric(dkf$roadTeamId == k)
    pr <- profile_lower(pmin(dkf$share, 1), dkf$censored, Xk, clusters(dkf), dk, fit$ll)
    lower <- pr$d - sum(pr$fit$b[(ncol(Xh) + 1):ncol(Xk)]) / length(roads)
    rows <- bind_rows(rows, draw_rows("nba", s, k, "share", sum(dk), sum(dk), lower, NA_real_, lower,
                                      NA_real_, TRUE, dropped))
  }
  rows
}

wnba_season <- function(frame, s) {
  d <- frame |> filter(league == "wnba", season == s)
  covars <- c(COVARS, if (sum(d$otherVenue) > 0) "otherVenue")
  X <- dummy_design(d, covars, c("homeTeamId", "roadTeamId"))
  fit <- ols_fit(log(d$attendance), X, clusters(d))
  rj <- which(startsWith(colnames(X), "roadTeamId_"))
  ce <- centered(fit$b[rj], fit$cov[rj, rj, drop = FALSE])
  cnt <- d |> count(roadTeamId) |> arrange(roadTeamId)
  pct <- function(v) 100 * (exp(v) - 1)
  draw_rows("wnba", s, cnt$roadTeamId, "percent", cnt$n, NA_integer_, pct(ce$est), ce$se,
            pct(ce$est - Z95 * ce$se), pct(ce$est + Z95 * ce$se), FALSE, "")
}

record_sample <- function(frame, lg) {
  d <- frame |> filter(league == lg, roadPriorGames >= PRIOR_MIN, !is.na(roadLastWinPct))
  if (lg == "nba") d <- d |> filter(!is.na(share), season %in% nba_seasons(frame))
  d |> mutate(homeTeamSeason = homeTeamId * 10000 + season)
}

record_rows <- function(lg, model, scale, X, b, cov, extra) {
  bind_rows(lapply(RECORD_TERMS, function(term) {
    j <- match(term, colnames(X))
    est <- WIN_STEP * b[j]; se <- WIN_STEP * sqrt(cov[j, j])
    v <- c(est, est - Z95 * se, est + Z95 * se)
    if (scale == "percent") v <- 100 * (exp(v) - 1)
    tibble::tibble(league = lg, model = model, term = term, scale = scale, estimate = v[1], se = se,
                   lo = v[2], hi = v[3], !!!extra)
  }))
}

draw <- bind_rows(
  bind_rows(lapply(nba_seasons(frame), function(s) nba_season(frame, s))),
  bind_rows(lapply(sort(unique(frame$season[frame$league == "wnba"])), function(s) wnba_season(frame, s)))
) |>
  left_join(abbr, by = c("league", "season", "roadTeamId")) |>
  mutate(team = coalesce(team, "")) |>
  select(league, season, roadTeamId, team, scale, games, censored, estimate, se, lo, hi, bound,
         droppedHomeTeams) |>
  arrange(league, season, roadTeamId)

d <- record_sample(frame, "nba")
allc <- d |> group_by(homeTeamSeason) |> summarise(a = all(censored)) |> filter(a) |> pull(homeTeamSeason)
m <- d |> filter(!homeTeamSeason %in% allc)
X <- dummy_design(m, c("winPctToDate", RECORD_TERMS, "fri", "sat", "sun"), c("homeTeamSeason", "roadTeamId"))
fit <- tobit_fit(pmin(m$share, 1), m$censored, X, clusters(m))
rec <- record_rows("nba", "tobit_share", "share", X, fit$b, fit$cov,
                   list(n = fit$n, censored = fit$censored, clusters = length(unique(clusters(m))),
                        droppedTeams = sprintf("%d home team-seasons with every game censored", length(allc))))
w <- record_sample(frame, "wnba")
X <- dummy_design(w, c("winPctToDate", RECORD_TERMS, "fri", "sat", "sun", "otherVenue"),
                  c("homeTeamSeason", "roadTeamId"))
fit <- ols_fit(log(w$attendance), X, clusters(w))
rec <- bind_rows(rec, record_rows("wnba", "ols_log_attendance", "percent", X, fit$b, fit$cov,
                                  list(n = fit$n, censored = NA_integer_, clusters = length(unique(clusters(w))),
                                       droppedTeams = "")))

readr::write_csv(draw, file.path(ROOT, "data", "road_draw_r.csv"), na = "")
readr::write_csv(rec, file.path(ROOT, "data", "road_record_r.csv"), na = "")
cat(sprintf("road draw (R): %d draw rows, %d record rows, %d games\n", nrow(draw), nrow(rec), nrow(frame)))
