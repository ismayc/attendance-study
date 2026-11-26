# Part 3 in R: the same tables as python/08_player_games.py and
# python/09_star_absence.py, from the archive and R's own game and capacity
# tables (data/games_r.csv, data/capacity_r.csv), written to data/*_r.csv
# for python/03_reconcile.py.
# Run from the repo root after R/attendance.R:  Rscript R/star_absence.R
# The pooled NBA fits take a few minutes each (dense design, about 1,400
# columns on 20,000 rows).

ATT_ROOT <- "."
source(file.path("R", "functions.R"))

OUT_TERMS <- c("homeOutKnown", "homeOutSurprise", "roadOutKnown", "roadOutSurprise")
STAR_TERMS <- c("homeStars", "roadStars")
CAL_TERMS <- c("dayGame", "lastHome", "last3")
VARIANTS <- list(list("", TRUE, TRUE, FALSE), list("_month_only", TRUE, FALSE, FALSE),
                 list("_no_month", FALSE, FALSE, FALSE), list("_team_trend", TRUE, TRUE, TRUE))
BASE <- c("winPctToDate", "fri", "sat", "sun")
CONTRASTS <- list(c("homeKnownMinusSurprise", "homeOutKnown", "homeOutSurprise"),
                  c("roadKnownMinusSurprise", "roadOutKnown", "roadOutSurprise"))

games <- readr::read_csv(file.path(ROOT, "data", "games_r.csv"),
                         col_types = readr::cols(gameId = "c", .default = readr::col_guess()))
cap <- readr::read_csv(file.path(ROOT, "data", "capacity_r.csv"), show_col_types = FALSE)

# Step 8: player games and the star variables.
pg <- bind_rows(lapply(names(STAR_SEASONS), function(lg)
  bind_rows(lapply(STAR_SEASONS[[lg]], function(s) player_games(read_events(lg, s))))))
tg <- team_games(games, unique(pg$gameId))
sg <- star_game_vars(pg, tg)
sg$localHour <- vapply(sg$gameId, function(g) {
  p <- summary_path(g)
  if (file.exists(p)) local_hour(read_summary(p)) else NA_integer_
}, integer(1), USE.NAMES = FALSE)
counts <- sg |>
  inner_join(distinct(tg, gameId, league, season), by = "gameId") |>
  group_by(league, season) |>
  summarise(games = n(), across(all_of(STAR_VARS), sum), .groups = "drop") |>
  arrange(league, season)
readr::write_csv(pg, file.path(ROOT, "data", "player_games_r.csv"), na = "")
readr::write_csv(sg, file.path(ROOT, "data", "star_games_r.csv"), na = "")
readr::write_csv(counts, file.path(ROOT, "data", "star_counts_r.csv"), na = "")
cat(sprintf("player games (R): %d rows, star games %d\n", nrow(pg), nrow(sg)))

# Step 9: the star absence models.
pairs <- distinct(games, league, season)
pairs <- distinct(bind_rows(pairs, mutate(pairs, season = season - 1L)))
logs <- bind_rows(lapply(seq_len(nrow(pairs)), function(i) {
  if (file.exists(log_path(pairs$league[i], pairs$season[i]))) read_log(pairs$league[i], pairs$season[i])
}))
venues <- readr::read_csv(file.path(ROOT, "reference", "venue_capacity.csv"), show_col_types = FALSE)
frame <- venue_moves(road_frame(games, cap, win_records(logs)), cap, venues)
in_star <- rep(FALSE, nrow(frame))
for (lg in names(STAR_SEASONS)) in_star <- in_star | (frame$league == lg & frame$season %in% STAR_SEASONS[[lg]])
frame <- frame[in_star, ] |>
  inner_join(sg, by = "gameId") |>
  filter(!is.na(localHour)) |>
  inner_join(home_games_left(games), by = "gameId") |>
  mutate(homeTeamSeason = homeTeamId * 10000 + season, roadTeamSeason = roadTeamId * 10000 + season,
         month = as.integer(format(as.Date(gameDate), "%m")),
         dayGame = as.integer(localHour < DAY_GAME_HOUR), lastHome = as.integer(homeGamesLeft == 0L),
         last3 = as.integer(homeGamesLeft <= 2L))

clusters <- function(d) paste(format(d$homeTeamId, scientific = FALSE), d$season, sep = "-")

nba_seasons <- function(frame) {
  frame |> filter(league == "nba", !is.na(share)) |> group_by(season) |>
    summarise(n = n_distinct(homeTeamId)) |> filter(n >= SHARE_TEAMS_MIN) |> pull(season) |> sort()
}

drop_censored <- function(d) {
  nh <- 0L; nr <- 0L
  repeat {
    h <- d |> group_by(homeTeamSeason) |> summarise(a = all(censored)) |> filter(a) |> pull(homeTeamSeason)
    d <- d |> filter(!homeTeamSeason %in% h)
    r <- d |> group_by(roadTeamSeason) |> summarise(a = all(censored)) |> filter(a) |> pull(roadTeamSeason)
    d <- d |> filter(!roadTeamSeason %in% r)
    nh <- nh + length(h); nr <- nr + length(r)
    if (length(h) == 0 && length(r) == 0) return(list(d = d, nh = nh, nr = nr))
  }
}

design <- function(d, covars, month, trend = FALSE) {
  X <- dummy_design(d, covars, c(if (month) "month", "homeTeamSeason"))
  X <- cbind(X, nested_dummies(d, "roadTeamSeason", "season"))
  if (trend) {
    X <- cbind(X, team_trend(d, "homeTeamSeason"))
    r <- qr(X)$rank
    if (r < ncol(X)) stop(sprintf("trend design rank %d of %d columns", r, ncol(X)))
  }
  X
}

effect_rows <- function(lg, model, scale, X, b, cov, m, extra) {
  row <- function(term, est, se, events) {
    v <- c(est, est - Z95 * se, est + Z95 * se)
    if (scale == "percent") v <- 100 * (exp(v) - 1)
    tibble::tibble(league = lg, model = model, term = term, scale = scale, estimate = v[1], se = se,
                   lo = v[2], hi = v[3], !!!extra, events = events)
  }
  out <- lapply(c(OUT_TERMS, STAR_TERMS, intersect(CAL_TERMS, colnames(X))), function(t) {
    j <- match(t, colnames(X)); row(t, b[j], sqrt(cov[j, j]), as.integer(sum(m[[t]])))
  })
  out <- c(out, lapply(CONTRASTS, function(cc) {
    i <- match(cc[2], colnames(X)); j <- match(cc[3], colnames(X))
    row(cc[1], b[i] - b[j], sqrt(cov[i, i] + cov[j, j] - 2 * cov[i, j]), NA_integer_)
  }))
  bind_rows(out)
}

d <- frame |> filter(league == "nba", !is.na(share), season %in% nba_seasons(frame))
dc <- drop_censored(d)
m <- dc$d
w <- frame |> filter(league == "wnba")
eff <- list()
for (v in VARIANTS) {
  tag <- v[[1]]; month <- v[[2]]
  covars <- c(OUT_TERMS, STAR_TERMS, BASE, if (v[[3]]) CAL_TERMS)
  # The trend variant is WNBA only (no finite NBA Tobit maximum with a
  # slope per team-season; see python/09_star_absence.py).
  if (!v[[4]]) {
    X <- design(m, covars, month, v[[4]])
    fit <- tobit_fit(pmin(m$share, 1), m$censored, X, clusters(m))
    eff[[length(eff) + 1]] <- effect_rows(
      "nba", paste0("tobit_share", tag), "share", X, fit$b, fit$cov, m,
      list(n = fit$n, censored = fit$censored, clusters = length(unique(clusters(m))),
           dropped = sprintf("%d home and %d road team-seasons with every game censored", dc$nh, dc$nr)))
  }
  X <- design(w, c(covars, "otherVenue"), month, v[[4]])
  fit <- ols_fit(log(w$attendance), X, clusters(w))
  eff[[length(eff) + 1]] <- effect_rows(
    "wnba", paste0("ols_log_attendance", tag), "percent", X, fit$b, fit$cov, w,
    list(n = fit$n, censored = NA_integer_, clusters = length(unique(clusters(w))), dropped = ""))
}
eff <- bind_rows(eff) |>
  select(league, model, term, scale, estimate, se, lo, hi, n, censored, clusters, events, dropped)

sell <- bind_rows(lapply(c("home", "road"), function(side) {
  k <- m[[paste0(side, "OutKnown")]]; s <- m[[paste0(side, "OutSurprise")]]
  grp <- ifelse(k > 0, "known", ifelse(s > 0, "surprise", "none"))
  bind_rows(lapply(c("none", "known", "surprise"), function(g) {
    n <- sum(grp == g); c <- sum(m$censored[grp == g]); ci <- wilson(c, n)
    tibble::tibble(side = side, group = g, games = n, sellouts = c, share = c / n, lo = ci[1], hi = ci[2])
  }))
}))

readr::write_csv(eff, file.path(ROOT, "data", "star_absence_r.csv"), na = "")
readr::write_csv(sell, file.path(ROOT, "data", "star_sellout_r.csv"), na = "")
cat(sprintf("star absence (R): %d effect rows, %d sellout rows, %d games\n", nrow(eff), nrow(sell), nrow(frame)))
