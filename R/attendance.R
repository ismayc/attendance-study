# The R pipeline. Builds the game table from the game logs and the cached
# V3 responses, the same way as python/02_games.py, and writes
# data/games_r.csv for python/03_reconcile.py.
# Run from the repo root:  Rscript R/attendance.R

ATT_ROOT <- "."
source(file.path("R", "functions.R"))

COLS <- c("gameId", "league", "season", "gameDate", "homeTeamId", "roadTeamId", "neutral",
          "attendance", "sellout", "arenaId", "arenaName", "status")

harvested <- list()
for (lg in c("nba", "wnba")) {
  d <- file.path(SUMMARY, lg)
  if (dir.exists(d)) {
    s <- list.dirs(d, full.names = FALSE, recursive = FALSE)
    s <- s[grepl("^[0-9]+$", s)]
    harvested <- c(harvested, lapply(sort(as.integer(s)), function(x) list(lg, x)))
  }
}
if (length(harvested) == 0) stop("no harvested seasons")

problems <- character()
frames <- list()
for (h in harvested) {
  logs <- read_log(h[[1]], h[[2]])
  lp <- log_problems(logs)
  if (length(lp)) problems <- c(problems, paste(h[[1]], h[[2]], "log:", lp))
  games <- games_from_logs(logs)
  recs <- lapply(games$gameId, function(g) {
    p <- summary_path(g)
    r <- if (file.exists(p)) parse_summary(read_summary(p)) else
      modifyList(parse_summary(list()), list(status = "missing"))
    tibble::as_tibble(c(list(gameId = g), r))
  })
  frames[[length(frames) + 1]] <- left_join(games, bind_rows(recs), by = "gameId")
}
g <- bind_rows(frames)

ok <- g |> filter(status == "ok")
clash <- ok |> filter(!logNeutral, !coalesce(isNeutral, FALSE),
                      homeTeamId != v3HomeTeamId | roadTeamId != v3RoadTeamId)
unflagged <- ok |> filter(logNeutral, !coalesce(isNeutral, FALSE))
problems <- c(problems, sprintf("%s: log home %s vs V3 %s", clash$gameId, clash$homeTeamId, clash$v3HomeTeamId),
              sprintf("%s: no home row in the log but V3 isNeutral is not true", unflagged$gameId))

out <- g |>
  mutate(homeTeamId = if_else(logNeutral, v3HomeTeamId, homeTeamId),
         roadTeamId = if_else(logNeutral, v3RoadTeamId, roadTeamId),
         neutral = logNeutral | coalesce(isNeutral, FALSE)) |>
  select(all_of(COLS)) |>
  arrange(gameId)

readr::write_csv(out, file.path(ROOT, "data", "games_r.csv"), na = "")

# Step 3 tables (python/04_coverage.py), from R's own game table.
cov <- coverage(out) |>
  mutate(review = purrr::pmap_chr(
    list(harvested < games, no_record > 0, filled_share < 0.95),
    function(a, b, c) paste(c("not fully harvested", "no record", "filled under 95%")[c(a, b, c)],
                            collapse = "; ")))
readr::write_csv(cov, file.path(ROOT, "data", "coverage_r.csv"), na = "")
readr::write_csv(sellout_agreement(out), file.path(ROOT, "data", "sellout_agreement_r.csv"), na = "")

# Step 4 tables (python/05_capacity.py).
cap <- capacities(out)
wiki <- readr::read_csv(file.path(ROOT, "reference", "wikipedia_capacity.csv"), show_col_types = FALSE)
readr::write_csv(cap, file.path(ROOT, "data", "capacity_r.csv"), na = "")
readr::write_csv(capacity_wikipedia(cap, wiki), file.path(ROOT, "data", "capacity_wikipedia_r.csv"), na = "")
for (p in head(problems, 50)) cat("PROBLEM", p, "\n")
cat(sprintf("games (R): %d rows, %d problems\n", nrow(out), length(problems)))
if (length(problems)) quit(status = 1)
