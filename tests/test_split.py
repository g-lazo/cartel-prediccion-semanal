import pandas as pd
from demanda.features.split import temporal_split


def _feats():
    rows = [(pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M1", "P1", i)
            for i in range(20)]
    return pd.DataFrame(rows, columns=["week_start", "machine_id", "product_id", "units"])


def test_last_n_weeks_go_to_test():
    train, test = temporal_split(_feats(), test_weeks=8)
    assert test["week_start"].nunique() == 8
    assert train["week_start"].max() < test["week_start"].min()
