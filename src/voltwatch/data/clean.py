"""Clean and validate NEM price and demand data.

NEMOSIS labels each 5-minute dispatch interval by when it ENDS: SETTLEMENTDATE 00:05
covers 00:00-00:05. We relabel each row by when the interval STARTS. Times are NEM
market time (AEST, UTC+10, no daylight saving).

Steps: shift to period-start -> drop duplicate intervals -> find missing intervals ->
outer-join prices and demand so gaps stay visible as NaN.
"""

import argparse
from pathlib import Path

import pandas as pd

INTERVAL = pd.Timedelta(minutes=5)
TIME_COL = "INTERVAL_START"


def to_period_start(df: pd.DataFrame) -> pd.DataFrame:
    """Replace period-ending SETTLEMENTDATE with period-start INTERVAL_START."""
    out = df.rename(columns={"SETTLEMENTDATE": TIME_COL})
    out[TIME_COL] = out[TIME_COL] - INTERVAL
    return out


def drop_duplicate_intervals(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep the first row for each interval; return the cleaned frame and rows dropped."""
    out = (
        df.drop_duplicates(subset=TIME_COL, keep="first")
        .sort_values(TIME_COL)
        .reset_index(drop=True)
    )
    return out, len(df) - len(out)


def missing_intervals(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the 5-minute intervals between the first and last row that have no row."""
    expected = pd.date_range(df[TIME_COL].min(), df[TIME_COL].max(), freq=INTERVAL)
    return expected.difference(pd.DatetimeIndex(df[TIME_COL]))


def gap_runs(missing: pd.DatetimeIndex) -> pd.DataFrame:
    """Group consecutive missing intervals into gaps, longest first."""
    columns = ["start", "end", "intervals", "duration"]
    if len(missing) == 0:
        return pd.DataFrame(columns=columns)
    s = pd.Series(missing)
    run_id = s.diff().ne(INTERVAL).cumsum()
    runs = s.groupby(run_id).agg(start="min", end="max", intervals="count")
    runs["duration"] = runs["end"] - runs["start"] + INTERVAL
    return runs.sort_values("intervals", ascending=False).reset_index(drop=True)[columns]


def join_price_demand(prices: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    """Outer join on interval so a gap in either table shows up as NaN, not a lost row."""
    joined = prices.merge(demand, on=TIME_COL, how="outer", validate="one_to_one")
    return joined.sort_values(TIME_COL).reset_index(drop=True)


def clean(prices: pd.DataFrame, demand: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every cleaning step; return the joined table and a validation report."""
    rows = {}
    cleaned = {}
    for name, df in {"prices": prices, "demand": demand}.items():
        shifted = to_period_start(df)
        deduped, n_dropped = drop_duplicate_intervals(shifted)
        cleaned[name] = deduped
        rows[name] = {
            "rows_before": len(df),
            "duplicates_dropped": n_dropped,
            "missing_intervals": len(missing_intervals(deduped)),
            "rows_after": len(deduped),
        }

    joined = join_price_demand(cleaned["prices"], cleaned["demand"])
    rows["joined"] = {
        "rows_before": len(cleaned["prices"]) + len(cleaned["demand"]),
        "duplicates_dropped": 0,
        "missing_intervals": len(missing_intervals(joined)),
        "rows_after": len(joined),
        "rows_missing_price": int(joined["RRP"].isna().sum()),
        "rows_missing_demand": int(joined["TOTALDEMAND"].isna().sum()),
    }
    report = pd.DataFrame.from_dict(rows, orient="index")
    return joined, report


def main() -> None:
    """Command-line entry point: clean processed parquet files and save the joined table."""
    parser = argparse.ArgumentParser(description="Clean and join NEM price and demand data.")
    parser.add_argument("--region", default="NSW1")
    parser.add_argument("--data-dir", default="data/processed")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    prices = pd.read_parquet(data_dir / f"prices_{args.region}.parquet")
    demand = pd.read_parquet(data_dir / f"demand_{args.region}.parquet")

    joined, report = clean(prices, demand)
    out_path = data_dir / f"nem_{args.region}_clean.parquet"
    joined.to_parquet(out_path, index=False)

    print(report.to_string())
    gaps = gap_runs(missing_intervals(joined))
    if not gaps.empty:
        print(f"\nLargest gaps:\n{gaps.head(5).to_string()}")
    print(f"\nSaved {len(joined)} rows to {out_path}.")


if __name__ == "__main__":
    main()
