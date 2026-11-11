"""Harvest one BoxScoreSummaryV3 response per regular-season game.

The game IDs come from playoff-series-study's LeagueGameLog files
(lib.read_log). Each response is written exactly as the API returned it,
gzip-compressed, to data/raw/summary/<league>/<season>/<gameId>.json.gz.
Only this script writes there (decision 11 in docs/design.md).

Resumable: a game whose file exists is skipped. A file is written to a
.<pid>.part name first and then renamed, so a killed process leaves no half
file. One harvest at a time: a second process finds the lock
(data/logs/harvest.lock) held and exits with status 4 (LOCKED). Two
processes on one game crashed the first batch on November 11, 2026.
Only an HTTP 200 answer that parses as JSON is saved; that includes the
null record the API returns for a game it has no data for (WNBA 2020).
Anything else is retried three times (15, 30, 45 seconds apart), then
logged FAILED and left for the next run. After FAIL_STREAK failed games in
a row the process exits with status 3 (STALLED), so a fresh process can
pick up (the playoff-series-study and fouls-study pattern):

    until python -I python/01_harvest.py --league wnba; [ $? -ne 3 ]; do sleep 60; done
    python -I python/01_harvest.py --league nba --seasons 2023-2025 [--limit N]
    python -I python/01_harvest.py --check     # no network: counts per season
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

DELAY = 1.5
FAIL_STREAK = 2
STALLED = 3
LOCKED = 4
LOCK = lib.DATA / "logs" / "harvest.lock"


def acquire_lock(path: Path = LOCK):
    """An open file holding an exclusive lock, or None when another process
    holds it. Keep the returned file open for as long as the lock is needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")  # noqa: SIM115  held open on purpose
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def part_path(dest: Path) -> Path:
    """The temporary name for dest, unique to this process."""
    return dest.with_name(f"{dest.name}.{os.getpid()}.part")


def parse_seasons(text: str | None, league: str) -> list[int]:
    if not text:
        return list(lib.SEASONS[league])
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def wanted(league: str, seasons: list[int]) -> list[str]:
    ids: list[str] = []
    for s in seasons:
        if lib.log_path(league, s).exists():
            ids += sorted(set(lib.read_log(league, s)["GAME_ID"].to_list()))
    return ids


def fetch(game_id: str) -> str:  # pragma: no cover - network
    from nba_api.stats.library import http

    # The stats API refuses the library's default User-Agent.
    http.STATS_HEADERS["User-Agent"] = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    r = http.NBAStatsHTTP().send_api_request(
        endpoint="boxscoresummaryv3", parameters={"GameID": game_id}, timeout=60
    )
    if r._status_code != 200:
        raise RuntimeError(f"HTTP {r._status_code}")
    text = r.get_response()
    d = json.loads(text)
    if "boxScoreSummary" not in d:
        raise RuntimeError("no boxScoreSummary key")
    return text


def save(game_id: str) -> bool | None:  # pragma: no cover - network
    """False when already on disk, True when saved, None when it failed."""
    dest = lib.summary_path(game_id)
    if dest.exists():
        return False
    for attempt in range(3):
        try:
            text = fetch(game_id)
            break
        except Exception as e:  # noqa: BLE001  network errors surface under several types
            print(f"ERR {game_id} attempt {attempt + 1}: {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(15 * (attempt + 1))
    else:
        print(f"FAILED {game_id}", flush=True)
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(dest)
    with gzip.open(part, "wt", encoding="utf-8") as f:
        f.write(text)
    os.replace(part, dest)
    p = lib.parse_summary(json.loads(text))
    print(f"OK  {game_id} {p['status']} att={p['attendance']} sellout={p['sellout']}", flush=True)
    time.sleep(DELAY)
    return True


def check(leagues: list[str], season_text: str | None) -> int:
    """No network. Per league-season: games wanted, saved, missing; exit 1
    if a cache file does not parse or a stray .part file exists."""
    bad = 0
    print("league season wanted saved missing no_record")
    for lg in leagues:
        for s in parse_seasons(season_text, lg):
            if not lib.log_path(lg, s).exists():
                continue
            ids = wanted(lg, [s])
            saved = no_rec = 0
            for g in ids:
                p = lib.summary_path(g)
                if not p.exists():
                    continue
                try:
                    st = lib.parse_summary(lib.read_summary(p))["status"]
                except Exception as e:  # noqa: BLE001
                    print(f"UNREADABLE {p}: {type(e).__name__}")
                    bad += 1
                    continue
                saved += 1
                no_rec += st == "no_record"
            if saved:
                print(f"{lg} {s} {len(ids)} {saved} {len(ids) - saved} {no_rec}")
    parts = list(lib.SUMMARY.rglob("*.part")) if lib.SUMMARY.exists() else []
    for p in parts:
        print(f"STRAY {p}")
    ok = bad == 0 and not parts
    print("harvest cache: ok" if ok else f"harvest cache: {bad} unreadable, {len(parts)} stray")
    return 0 if ok else 1


def main() -> int:  # pragma: no cover - network
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", choices=lib.LEAGUES)
    ap.add_argument("--seasons", help="start years, e.g. 2023-2025")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check([args.league] if args.league else list(lib.LEAGUES), args.seasons)
    if not args.league:
        ap.error("--league is required unless --check")
    lock = acquire_lock()
    if lock is None:
        print(f"LOCKED: another harvest holds {LOCK.relative_to(lib.ROOT)}; not starting", flush=True)
        return LOCKED
    ids = wanted(args.league, parse_seasons(args.seasons, args.league))
    have = sum(lib.summary_path(g).exists() for g in ids)
    print(f"{args.league} {args.seasons or 'all'}: {len(ids)} games wanted, {have} on disk", flush=True)
    asked = streak = 0
    for gid in ids:
        if args.limit and asked >= args.limit:
            break
        result = save(gid)
        asked += result is not False
        streak = streak + 1 if result is None else 0
        if streak >= FAIL_STREAK:
            print(f"STALLED after {streak} failed games; restart for a fresh process", flush=True)
            return STALLED
    print(f"done: {asked} requested this run", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
