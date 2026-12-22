import pandas as pd

from voltwatch.data.clean import (
    TIME_COL,
    clean,
    drop_duplicate_intervals,
    gap_runs,
    join_price_demand,
    missing_intervals,
    to_period_start,
)


def _times(*stamps):
    return pd.to_datetime(list(stamps))


def test_to_period_start_shifts_back_five_minutes():
    df = pd.DataFrame({"SETTLEMENTDATE": _times("2022-01-01 00:05"), "RRP": [50.0]})
    out = to_period_start(df)
    assert list(out.columns) == [TIME_COL, "RRP"]
    assert out[TIME_COL].iloc[0] == pd.Timestamp("2022-01-01 00:00")


def test_drop_duplicate_intervals_keeps_first():
    df = pd.DataFrame(
        {
            TIME_COL: _times("2022-01-01 00:00", "2022-01-01 00:00", "2022-01-01 00:05"),
            "RRP": [1.0, 2.0, 3.0],
        }
    )
    out, n_dropped = drop_duplicate_intervals(df)
    assert n_dropped == 1
    assert list(out["RRP"]) == [1.0, 3.0]


def test_missing_intervals_lists_gaps():
    df = pd.DataFrame({TIME_COL: _times("2022-01-01 00:00", "2022-01-01 00:15")})
    missing = missing_intervals(df)
    assert list(missing) == list(_times("2022-01-01 00:05", "2022-01-01 00:10"))


def test_gap_runs_groups_consecutive_intervals():
    missing = pd.DatetimeIndex(_times("2022-01-01 00:05", "2022-01-01 00:10", "2022-01-01 01:00"))
    runs = gap_runs(missing)
    assert list(runs["intervals"]) == [2, 1]
    assert runs["start"].iloc[0] == pd.Timestamp("2022-01-01 00:05")
    assert runs["duration"].iloc[0] == pd.Timedelta(minutes=10)


def test_gap_runs_empty():
    assert gap_runs(pd.DatetimeIndex([])).empty


def test_join_keeps_intervals_missing_from_one_side():
    prices = pd.DataFrame(
        {TIME_COL: _times("2022-01-01 00:00", "2022-01-01 00:05"), "RRP": [50.0, 60.0]}
    )
    demand = pd.DataFrame({TIME_COL: _times("2022-01-01 00:00"), "TOTALDEMAND": [7000.0]})
    out = join_price_demand(prices, demand)
    assert len(out) == 2
    assert pd.isna(out["TOTALDEMAND"].iloc[1])


def test_clean_end_to_end():
    prices = pd.DataFrame(
        {
            "SETTLEMENTDATE": _times(
                "2022-01-01 00:05", "2022-01-01 00:05", "2022-01-01 00:10", "2022-01-01 00:20"
            ),
            "RRP": [50.0, 50.0, 60.0, 70.0],
        }
    )
    demand = pd.DataFrame(
        {
            "SETTLEMENTDATE": _times("2022-01-01 00:05", "2022-01-01 00:10", "2022-01-01 00:15"),
            "TOTALDEMAND": [7000.0, 7100.0, 7200.0],
        }
    )
    joined, report = clean(prices, demand)
    assert report.loc["prices", "duplicates_dropped"] == 1
    assert report.loc["prices", "missing_intervals"] == 1
    assert report.loc["demand", "missing_intervals"] == 0
    assert report.loc["joined", "rows_after"] == 4
    assert report.loc["joined", "rows_missing_price"] == 1
    assert joined[TIME_COL].min() == pd.Timestamp("2022-01-01 00:00")
