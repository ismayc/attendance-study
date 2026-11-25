# Part 3 in R, the other drivers: the same tables as python/11_drivers.py,
# from R's own game, capacity, and star tables (data/games_r.csv,
# data/capacity_r.csv, data/star_games_r.csv), written to data/*_r.csv for
# python/03_reconcile.py. The gates and the review lists are printed by the
# Python step only.
# Run from the repo root after R/star_absence.R:  Rscript R/drivers.R

ATT_ROOT <- "."
source(file.path("R", "functions.R"))

OUT_TERMS <- c("homeOutKnown", "homeOutSurprise", "roadOutKnown", "roadOutSurprise")
STAR_TERMS <- c("homeStars", "roadStars")
CAL_TERMS <- c("dayGame", "lastHome", "last3")
RECORD_TERMS <- c("winPctToDate", "lastWinPct")
DRIVER_TERMS <- c("homeRace", "roadRace", "newArena1", "newArena23", "expansion1", "relocation1")
TERMS <- c(OUT_TERMS, STAR_TERMS, RECORD_TERMS, "fri", "sat", "sun", CAL_TERMS, DRIVER_TERMS)

games <- readr::read_csv(file.path(ROOT, "data", "games_r.csv"),
                         col_types = readr::cols(gameId = "c", .default = readr::col_guess()))
cap <- readr::read_csv(file.path(ROOT, "data", "capacity_r.csv"), show_col_types = FALSE)
sg <- readr::read_csv(file.path(ROOT, "data", "star_games_r.csv"), col_types = readr::cols(gameId = "c"))
logs <- bind_rows(lapply(c("nba", "wnba"), function(lg) {
  s <- if (lg == "nba") 1946:2025 else 1997:2026
  bind_rows(lapply(s, function(x) if (file.exists(log_path(lg, x))) read_log(lg, x)))
}))
records <- win_records(logs)
venues <- readr::read_csv(file.path(ROOT, "reference", "venue_capacity.csv"), show_col_types = FALSE)

# The step 9 frame (R/star_absence.R).
frame <- venue_moves(road_frame(games, cap, records), cap, venues)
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

# The driver terms.
st <- bind_rows(lapply(names(STAR_SEASONS), function(lg) bind_rows(lapply(STAR_SEASONS[[lg]], function(s)
  read_standings(lg, s) |> mutate(league = lg, season = as.integer(s))))))
post <- bind_rows(lapply(names(STAR_SEASONS), function(lg) bind_rows(lapply(STAR_SEASONS[[lg]], function(s)
  tibble::tibble(league = lg, season = as.integer(s), teamId = postseason_teams(lg, s))))))
grp <- race_groups(st |> select(league, season, teamId, conference), post)
wl <- logs |> filter(WL %in% c("W", "L")) |>
  transmute(gameId = GAME_ID, teamId = as.numeric(TEAM_ID), gameDate = as.Date(GAME_DATE), win = as.integer(WL == "W"))
rec <- records |> inner_join(wl, by = c("gameId", "teamId"))
race <- race_vars(rec, frame |> distinct(league, season, gameDate = as.Date(gameDate)), grp)
presence <- logs |>
  transmute(league = league_from_game_id(GAME_ID), season = season_from_game_id(GAME_ID), teamId = as.numeric(TEAM_ID)) |>
  distinct() |>
  left_join(st |> select(league, season, teamId, teamCity), by = c("league", "season", "teamId"))
ts <- team_seasons(presence)
arenas <- new_arenas(readr::read_csv(file.path(ROOT, "reference", "arena_openings.csv"),
                                     col_types = readr::cols(reopened = "c", opened = "c")))
last <- records |> distinct(league, season, teamId, seasonWins, seasonGames) |>
  transmute(league, season = season + 1L, homeTeamId = teamId, lastWinPct = seasonWins / seasonGames)
frame <- arena_vars(frame, arenas) |>
  left_join(race |> select(gameId, homeTeamId = teamId, homeRace = inRace), by = c("gameId", "homeTeamId")) |>
  left_join(race |> select(gameId, roadTeamId = teamId, roadRace = inRace), by = c("gameId", "roadTeamId")) |>
  left_join(ts |> rename(homeTeamId = teamId), by = c("league", "season", "homeTeamId")) |>
  left_join(last, by = c("league", "season", "homeTeamId")) |>
  mutate(lastWinPct = coalesce(lastWinPct, 0.5), across(all_of(DRIVER_TERMS), ~ as.integer(coalesce(.x, 0L))))

clusters <- function(d) paste(format(d$homeTeamId, scientific = FALSE), d$season, sep = "-")

nba_seasons <- function(frame) {
  frame |> filter(league == "nba", !is.na(share)) |> group_by(season) |>
    summarise(n = n_distinct(homeTeamId)) |> filter(n >= SHARE_TEAMS_MIN) |> pull(season) |> sort()
}

drop_censored <- function(d) {
  nh <- 0L; nr <- 0L
  repeat {
    h <- d |> group_by(homeTeamId) |> summarise(a = all(censored)) |> filter(a) |> pull(homeTeamId)
    d <- d |> filter(!homeTeamId %in% h)
    r <- d |> group_by(roadTeamSeason) |> summarise(a = all(censored)) |> filter(a) |> pull(roadTeamSeason)
    d <- d |> filter(!roadTeamSeason %in% r)
    nh <- nh + length(h); nr <- nr + length(r)
    if (length(h) == 0 && length(r) == 0) return(list(d = d, nh = nh, nr = nr))
  }
}

fit_rows <- function(lg, model, scale, d, terms, fit_fn, extra) {
  live <- terms[vapply(terms, function(t) isTRUE(sd(as.numeric(d[[t]])) > 0), logical(1))]
  X <- dummy_design(d, live, c("month", "homeTeamId", "roadTeamSeason"))
  if (qr(X)$rank < ncol(X)) stop(sprintf("%s: design rank %d of %d columns", lg, qr(X)$rank, ncol(X)))
  fit <- fit_fn(X)
  ex <- extra(fit)
  cl <- clusters(d)
  bind_rows(lapply(terms, function(t) {
    events <- if (t %in% RECORD_TERMS) NA_integer_ else as.integer(sum(d[[t]]))
    treated <- if (t %in% RECORD_TERMS) NA_integer_ else length(unique(cl[d[[t]] != 0]))
    v <- c(NA_real_, NA_real_, NA_real_); se <- NA_real_
    j <- match(t, colnames(X))
    if (!is.na(j)) {
      step <- if (t %in% RECORD_TERMS) WIN_STEP else 1
      est <- step * fit$b[j]; se <- step * sqrt(fit$cov[j, j])
      v <- c(est, est - Z95 * se, est + Z95 * se)
      if (scale == "percent") v <- 100 * (exp(v) - 1)
    }
    tibble::tibble(league = lg, model = model, term = t, scale = scale, estimate = v[1], se = se, lo = v[2],
                   hi = v[3], n = ex$n, censored = ex$censored, clusters = ex$clusters, events = events,
                   treatedClusters = treated, dropped = ex$dropped)
  }))
}

d <- frame |> filter(league == "nba", !is.na(share), season %in% nba_seasons(frame))
dc <- drop_censored(d)
m <- dc$d
out <- fit_rows("nba", "tobit_share", "share", m, TERMS,
                function(X) tobit_fit(pmin(m$share, 1), m$censored, X, clusters(m)),
                function(f) list(n = f$n, censored = f$censored, clusters = length(unique(clusters(m))),
                                 dropped = sprintf("%d home franchises and %d road team-seasons with every game censored",
                                                   dc$nh, dc$nr)))
w <- frame |> filter(league == "wnba")
out <- bind_rows(out, fit_rows("wnba", "ols_log_attendance", "percent", w, c(TERMS, "otherVenue"),
                               function(X) ols_fit(log(w$attendance), X, clusters(w)),
                               function(f) list(n = f$n, censored = NA_integer_,
                                                clusters = length(unique(clusters(w))), dropped = "")))
counts <- frame |> group_by(league, season) |>
  summarise(games = n(), homeRace = sum(homeRace), roadRace = sum(roadRace), .groups = "drop") |>
  arrange(league, season)

readr::write_csv(out, file.path(ROOT, "data", "drivers_r.csv"), na = "")
readr::write_csv(counts, file.path(ROOT, "data", "race_counts_r.csv"), na = "")
cat(sprintf("drivers (R): %d rows, %d games\n", nrow(out), nrow(frame)))
