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
