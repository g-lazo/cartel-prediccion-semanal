"""División temporal: últimas N semanas = test."""
import pandas as pd


def temporal_split(df: pd.DataFrame, test_weeks: int = 8):
    weeks = sorted(df["week_start"].unique())
    cutoff = weeks[-test_weeks]
    train = df[df["week_start"] < cutoff].copy()
    test = df[df["week_start"] >= cutoff].copy()
    return train, test
