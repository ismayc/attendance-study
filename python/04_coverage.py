"""Step 3: the attendance census per league-season, from data/games.csv.

Writes two committed tables (league-season aggregates only):
  output/coverage.csv           games, harvested, no_record, filled,
                                filled_share, sellout_flags, and a review
                                flag with its reasons
  output/sellout_agreement.csv  the V3 sellout flag against "at or above
                                the team-season's repeat value" (lib)

Neutral games are left out of both. These are census counts of every game
the logs list, not samples, so they carry no sampling interval.
R/attendance.R writes the same tables to data/*_r.csv for 03_reconcile.py.

Review reasons: "not fully harvested" (a game still missing), "no record"
(V3 has no record for some game), "filled under 95%".

    python -I python/04_coverage.py [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

FILLED_MIN = 0.95


def tables() -> dict[str, pl.DataFrame]:
    games = pl.read_csv(lib.DATA / "games.csv", infer_schema_length=None, schema_overrides={"gameId": pl.Utf8})
    cov = lib.coverage(games).with_columns(
        pl.concat_str(
            [
                pl.when(pl.col("harvested") < pl.col("games")).then(pl.lit("not fully harvested")),
                pl.when(pl.col("no_record") > 0).then(pl.lit("no record")),
                pl.when(pl.col("filled_share") < FILLED_MIN).then(pl.lit("filled under 95%")),
            ],
            separator="; ", ignore_nulls=True,
        ).alias("review")
    )
    return {"coverage": cov, "sellout_agreement": lib.sellout_agreement(games)}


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
    print("coverage: ok" if not bad else f"coverage: {bad} tables differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
