"""Downloads NEM dispatch daa for one region using NEMOSIS.

Defaults to data from 2022 onwards; see docs/decisions/0001-data-from-2022.md.
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
from nemosis import dynamic_data_compiler

DEFAULT_START = "2022/01/01 00:00:00"
TIME_FORMAT = "%Y/%m/%d %H:%M:%S"


class NEMDownloader:
    """Download and filter AEMO dispatch tables for one NEM region."""

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        region: str = "NSW1",
        start: str = DEFAULT_START,
        end: str | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.region = region
        self.start = start
        if end is None:
            today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            end = today.strftime(TIME_FORMAT)
        self.end = end
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def filter_region(df: pd.DataFrame, region: str) -> pd.DataFrame:
        """Keep rows for one region from normal (non-intervention) runs."""
        mask = (df["REGIONID"] == region) & (df["INTERVENTION"] == 0)
        return df[mask].reset_index(drop=True)

    def _fetch(self, table: str, value_column: str) -> pd.DataFrame:
        """Download one table and return SETTLEMENTDATE + value_column for the region."""
        df = dynamic_data_compiler(
            self.start,
            self.end,
            table,
            str(self.raw_dir),
            select_columns=["SETTLEMENTDATE", "REGIONID", "INTERVENTION", value_column],
            fformat="parquet",
        )
        df["SETTLEMENTDATE"] = pd.to_datetime(df["SETTLEMENTDATE"])
        df["INTERVENTION"] = pd.to_numeric(df["INTERVENTION"])
        df[value_column] = pd.to_numeric(df[value_column])
        df = self.filter_region(df, self.region)
        return df[["SETTLEMENTDATE", value_column]]

    def fetch_prices(self) -> pd.DataFrame:
        """5-minute regional price (RRP, $/MWh)."""
        return self._fetch("DISPATCHPRICE", "RRP")

    def fetch_demand(self) -> pd.DataFrame:
        """5-minute regional demand (TOTALDEMAND, MW)."""
        return self._fetch("DISPATCHREGIONSUM", "TOTALDEMAND")


def main() -> None:
    """Command-line entry point: download prices and demand, save as parquet."""
    parser = argparse.ArgumentParser(description="Download NEM price and demand data.")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--region", default="NSW1")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    downloader = NEMDownloader(region=args.region, start=args.start, end=args.end)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prices = downloader.fetch_prices()
    demand = downloader.fetch_demand()
    prices.to_parquet(out_dir / f"prices_{args.region}.parquet")
    demand.to_parquet(out_dir / f"demand_{args.region}.parquet")
    print(f"Saved {len(prices)} price rows and {len(demand)} demand rows to {out_dir}.")


if __name__ == "__main__":
    main()
