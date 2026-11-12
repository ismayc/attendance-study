"""Step 4: the capacity estimate per arena block, and its Wikipedia test.

Writes two committed tables (derived, no game rows):
  output/capacity.csv            one row per arena block (team, season,
                                 arenaId): tier, capacity, the inputs to
                                 the rule, and review reasons (lib.capacities)
  output/capacity_wikipedia.csv  every non-secondary block at an arena in
                                 reference/wikipedia_capacity.csv, with the
                                 relative difference and a fail flag
                                 (more than 5% apart)

The rule is decision 13 in docs/design.md. Wikipedia lists today's seat
count, so a block from an earlier season can differ for real reasons.
R/attendance.R writes the same tables to data/*_r.csv for 03_reconcile.py.

    python -I python/05_capacity.py [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

WIKI = lib.ROOT / "reference" / "wikipedia_capacity.csv"


def tables() -> dict[str, pl.DataFrame]:
    games = pl.read_csv(lib.DATA / "games.csv", infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
    cap = lib.capacities(games)
    wiki = pl.read_csv(WIKI)
    return {"capacity": cap, "capacity_wikipedia": lib.capacity_wikipedia(cap, wiki)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    lib.OUT.mkdir(exist_ok=True)
    bad = 0
    for name, t in tables().items():
        dest = lib.OUT / f"{name}.csv"
        if args.check:
            same = pl.read_csv(dest, schema=t.schema).equals(t)
            bad += not same
            print(f"{name}: {'reproduces' if same else 'DIFFERS'}")
        else:
            t.write_csv(dest)
            print(f"{name}: {t.height} rows written")
    print("capacity: ok" if not bad else f"capacity: {bad} tables differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
