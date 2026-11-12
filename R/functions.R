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
