#!/bin/bash
# Every check in this repo: unit tests in both languages, the harvest cache,
# the game table rebuild, and the R reconcile. Non-zero exit on any failure.
# PY overrides the interpreter (the family orchestrator sets it to the
# shared venv). Steps that need the harvest cache are skipped, with a note,
# until data/raw/summary exists.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}

echo "=== unit tests: Python (pytest) ==="
$PY -W ignore -m pytest tests/python -q -p no:cacheprovider

echo
echo "=== unit tests: R (testthat) ==="
(cd tests/R && Rscript -e 'r <- as.data.frame(testthat::test_dir(".", reporter = "silent", stop_on_failure = TRUE)); cat(sum(r$nb), "R expectations passed\n")')

if [ ! -d data/raw/summary ]; then
  echo
  echo "=== data steps skipped: no harvest cache (data/raw/summary) on this machine ==="
  exit 0
fi

# A harvest counts as running when its log changed in the last 5 minutes and
# no "BATCH DONE" line follows the last "START" line (the sandbox cannot list
# processes; the log keeps every batch, so an older BATCH DONE does not count).
LOG=data/logs/harvest.log
if [ -f "$LOG" ] \
   && [ "$(grep -E '^(START|BATCH DONE)' "$LOG" | tail -1 | cut -c1-10)" != "BATCH DONE" ] \
   && [ $(( $(date +%s) - $(stat -f %m "$LOG") )) -lt 300 ]; then
  echo
  echo "=== data steps skipped: a harvest is running, so the cache is still growing ==="
  $PY -I -W ignore python/01_harvest.py --check | tail -1
  exit 0
fi

echo
echo "=== harvest cache: every file reads, no stray .part files ==="
$PY -I -W ignore python/01_harvest.py --check | tail -1

echo
echo "=== game table: reproduces, log and home-team gates ==="
$PY -I -W ignore python/02_games.py --check | tail -1

echo
echo "=== step 3: coverage and sellout tables reproduce ==="
$PY -I -W ignore python/04_coverage.py --check | tail -1

echo
echo "=== step 4: capacity and Wikipedia tables reproduce ==="
$PY -I -W ignore python/05_capacity.py --check | tail -1

echo
echo "=== part 1: win-attendance model tables reproduce ==="
$PY -I -W ignore python/06_win_model.py --check | tail -1

echo
echo "=== part 2: road draw tables reproduce ==="
$PY -I -W ignore python/07_road_draw.py --check | tail -1

echo
echo "=== part 3: player games (points and inactive gates) and star tables reproduce ==="
if [ ! -d ../.pbp-archive/events ]; then
  echo "FAIL: part 3 needs the family play-by-play archive at ../.pbp-archive/events"
  exit 1
fi
$PY -I -W ignore python/08_player_games.py --check | tail -1
$PY -I -W ignore python/09_star_absence.py --check | tail -1

echo
echo "=== part 3: standings cache, driver gates, and driver tables reproduce ==="
$PY -I -W ignore python/10_standings.py --check | tail -1
$PY -I -W ignore python/11_drivers.py --check | tail -1

echo
echo "=== the arena-boom sigma test (decision 19) reproduces ==="
$PY -I -W ignore python/12_sigma_arena.py --check | tail -1

echo
echo "=== reconciliation: R vs Python, every table ==="
Rscript R/attendance.R >/dev/null 2>&1
Rscript R/win_model.R >/dev/null 2>&1
Rscript R/road_draw.R >/dev/null 2>&1
Rscript R/star_absence.R >/dev/null 2>&1
Rscript R/drivers.R >/dev/null 2>&1
Rscript R/sigma_arena.R >/dev/null 2>&1
$PY -I -W ignore python/03_reconcile.py | tail -1
