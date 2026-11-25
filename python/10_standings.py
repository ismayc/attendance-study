"""Harvest one LeagueStandingsV3 response per league-season (decision 18 in
docs/design.md): each team's conference, city, and final record, for the
playoff race and the relocation list of part 3.

Each response is written exactly as the API returned it, gzip-compressed,
to data/raw/standings/<league>_<season>.json.gz (season = start year).
Resumable: a file on disk is skipped. Same pattern as 01_harvest.py: a
.part file renamed on success, the harvest lock, three attempts (15, 30,
45 seconds apart), and a 2-second pause between requests. The sandbox
cannot write data/raw/, so this runs in Chester's shell (decision 11).

    python -I python/10_standings.py            # every star season, both leagues
    python -I python/10_standings.py --check    # no network: every file reads
"""
from __future__ import annotations

import argparse
import gzip
import importlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

harvest = importlib.import_module("01_harvest")
DELAY = 2.0
LEAGUE_ID = {"nba": "00", "wnba": "10"}


def api_season(league: str, season: int) -> str:
    """The Season parameter: '1996-97' for the NBA, '2005' for the WNBA."""
    return f"{season}-{(season + 1) % 100:02d}" if league == "nba" else str(season)


def fetch(league: str, season: int) -> str:  # pragma: no cover - network
    from nba_api.stats.library import http

    http.STATS_HEADERS["User-Agent"] = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    r = http.NBAStatsHTTP().send_api_request(
        endpoint="leaguestandingsv3",
        parameters={"LeagueID": LEAGUE_ID[league], "Season": api_season(league, season),
                    "SeasonType": "Regular Season", "SeasonYear": ""},
        timeout=60)
    if r._status_code != 200:
        raise RuntimeError(f"HTTP {r._status_code}")
    text = r.get_response()
    if not lib.parse_standings(json.loads(text)).height:
        raise RuntimeError("no standings rows")
    return text


def save(league: str, season: int) -> bool | None:  # pragma: no cover - network
    dest = lib.standings_path(league, season)
    if dest.exists():
        return False
    for attempt in range(3):
        try:
            text = fetch(league, season)
            break
        except Exception as e:  # noqa: BLE001
            print(f"ERR {league} {season} attempt {attempt + 1}: {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(15 * (attempt + 1))
    else:
        print(f"FAILED {league} {season}", flush=True)
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = harvest.part_path(dest)
    with gzip.open(part, "wt", encoding="utf-8") as f:
        f.write(text)
    os.replace(part, dest)
    print(f"OK  {league} {season}: {lib.parse_standings(json.loads(text)).height} teams", flush=True)
    time.sleep(DELAY)
    return True


def check() -> int:
    """No network: every star season has a file that parses into rows."""
    bad = 0
    for lg, seasons in lib.STAR_SEASONS.items():
        for s in seasons:
            p = lib.standings_path(lg, s)
            if not p.exists():
                print(f"MISSING {lg} {s}")
                bad += 1
                continue
            try:
                n = lib.read_standings(lg, s).height
            except Exception as e:  # noqa: BLE001
                print(f"UNREADABLE {p}: {type(e).__name__}")
                bad += 1
                continue
            if n == 0:
                print(f"EMPTY {lg} {s}")
                bad += 1
    print("standings cache: ok" if not bad else f"standings cache: {bad} problems")
    return 1 if bad else 0


def main() -> int:  # pragma: no cover - network
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    lock = harvest.acquire_lock()
    if lock is None:
        print("LOCKED: another harvest holds the lock; not starting", flush=True)
        return harvest.LOCKED
    failed = 0
    for lg, seasons in lib.STAR_SEASONS.items():
        for s in seasons:
            failed += save(lg, s) is None
    print(f"done: {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
