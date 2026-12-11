import pandas as pd

from voltwatch.data.nem import NEMDownloader


def test_filter_region_keeps_one_region_without_interventions():
    df = pd.DataFrame(
        {
            "SETTLEMENTDATE": pd.to_datetime(["2022-01-01 00:05"] * 4),
            "REGIONID": ["NSW1", "NSW1", "VIC1", "NSW1"],
            "INTERVENTION": [0, 1, 0, 0],
            "RRP": [50.0, 60.0, 70.0, 80.0],
        }
    )
    out = NEMDownloader.filter_region(df, "NSW1")
    assert list(out["RRP"]) == [50.0, 80.0]
