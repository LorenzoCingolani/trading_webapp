"""Point-in-time pooled forecast scalars (Carver).

A rule's forecast scalar makes its average |forecast| = 10. The fixed scalars used before
(strategies/ewma.py FORECAST_SCALARS from Systematic Trading, carry 30) left our forecasts at ~7.9
(EWMA) and ~6.8 (carry) since 2000, so positions were ~25% too small and realised volatility
12-15% instead of the 20% target.

Here, for each rule, on each date:
    scalar_t = 10 / average |raw forecast| over every instrument and every date up to t
- pooled across instruments (Carver: per-instrument scalars overfit; pooling keeps one scalar
  per rule), and point in time (expanding - only data up to that date, no look-ahead);
- each instrument's first `warmup` raw values are left out (EWMAs start flat, so the early raw
  crossover is tiny and would push the scalar up);
- until MIN_POOLED_OBS pooled observations exist, the old fixed scalar is used (prior
  knowledge, not look-ahead).
No Streamlit output, so it can be tested on its own.
"""
import numpy as np
import pandas as pd

TARGET_ABS_FORECAST = 10.0
MIN_POOLED_OBS = 1280  # ~5 instrument-years


def parse_dates(values) -> pd.DatetimeIndex:
    """Input-file dates (dd/mm/yyyy), falling back to day-first parsing of any other format."""
    s = pd.Series(values)
    d = pd.to_datetime(s, format='%d/%m/%Y', errors='coerce')
    if d.isna().sum() > s.isna().sum():
        d = pd.to_datetime(s, dayfirst=True, format='mixed', errors='coerce')
    return pd.DatetimeIndex(d)


def pooled_scalar(raw_by_inst: dict, default: float, warmup: int = 0,
                  target: float = TARGET_ABS_FORECAST, min_obs: int = MIN_POOLED_OBS) -> pd.Series:
    """Scalar by date from {instrument: raw forecast Series indexed by date}."""
    cols = []
    for name, s in raw_by_inst.items():
        s = pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan)
        s = s[s.index.notna() & ~s.index.duplicated(keep='last')].sort_index().dropna().abs()
        cols.append(s.iloc[warmup:].rename(name))
    if not cols:
        return pd.Series(dtype=float)
    df = pd.concat(cols, axis=1).sort_index()
    total = df.sum(axis=1).cumsum()
    count = df.notna().sum(axis=1).cumsum()
    scalar = target / (total / count)
    return scalar.where(count >= min_obs, default)


def scalar_on(dates, scalar: pd.Series, default: float) -> np.ndarray:
    """The scalar in force on each of `dates` (latest value on or before that date); `default`
    before the first one."""
    d = pd.DatetimeIndex(dates)
    if scalar is None or scalar.empty:
        return np.full(len(d), default, dtype=float)
    s = scalar[~scalar.index.duplicated(keep='last')]
    known = s.reindex(s.index.union(d.dropna().unique())).ffill()
    return known.reindex(d).fillna(default).to_numpy(dtype=float)
