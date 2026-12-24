# Written by Dylan Zermatten; corrected and optimised with Claude Code (Anthropic).
"""Mean of the three LSTM seeds (decision Q16a of 2026-12-02).

Require seeds 42, 43 and 44 with identical targets and unique keys. Average the three variance forecasts.

Units: y and yhat are log-variances; c_s has no unit; f and the final forecast are daily variances.
"""
import numpy as np
import pandas as pd

from .config import LSTM_SEEDS

KEY = ["spec", "h", "test_year", "ticker", "date"]


def aggregate_seeds(df: pd.DataFrame, seeds=LSTM_SEEDS) -> pd.DataFrame:
    """One row per key with y and f = mean over seeds of c_s exp(yhat_s); raises on any inconsistency.

    df: test rows of the grid files, columns KEY + seed, y, yhat, c (c_s estimated by each seed on its own
    training rows only, see models.train_bias_constant)."""
    if df[KEY + ["seed"]].isna().any().any():                  # groupby would drop such rows silently
        raise ValueError(f"{int(df[KEY + ['seed']].isna().any(axis=1).sum())} row(s) with an incomplete key")
    num = df[["y", "yhat", "c"]].to_numpy(float)
    if not np.isfinite(num).all():                            # min/max and first would skip a NaN
        raise ValueError(f"{int((~np.isfinite(num)).any(axis=1).sum())} row(s) with a non-finite y, yhat or c")
    if df.duplicated(KEY + ["seed"]).any():
        raise ValueError(f"{int(df.duplicated(KEY + ['seed']).sum())} duplicated (key, seed) rows")
    got = df.groupby(KEY)["seed"].agg(lambda s: tuple(sorted(s)))
    bad = got[got != tuple(sorted(seeds))]
    if len(bad):
        raise ValueError(f"{len(bad)} key(s) without exactly the seeds {tuple(seeds)}; first: {bad.index[0]}")
    y = df.groupby(KEY)["y"].agg(["min", "max"])
    if not (y["min"] == y["max"]).all():
        raise ValueError(f"{int((y['min'] != y['max']).sum())} key(s) with different targets across seeds")
    f_s = df["c"].to_numpy(float) * np.exp(df["yhat"].to_numpy(float))
    if not (np.isfinite(f_s).all() and (f_s > 0).all()):
        raise ValueError("a seed forecast is <= 0 or not finite")
    out = df.assign(f_s=f_s).groupby(KEY, as_index=False).agg(y=("y", "first"), f=("f_s", "mean"))
    assert len(out) == len(got)
    return out
