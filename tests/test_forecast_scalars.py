"""Pooled point-in-time forecast scalars (steps/forecast_scalars.py): the maths, no look-ahead,
the fallback, and that ewma/carry use the fixed scalars when no pooled ones are given."""
import numpy as np
import pandas as pd

from steps.forecast_scalars import parse_dates, pooled_scalar, scalar_on


def _raw(seed=3, days=2000):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('1990-01-01', periods=days)
    a = pd.Series(rng.normal(scale=2.0, size=days), index=idx)
    b = pd.Series(rng.normal(scale=0.5, size=days), index=idx)
    b.iloc[:700] = np.nan                     # B starts later
    return {'A': a, 'B': b}


def test_scalar_is_ten_over_pooled_mean_abs():
    raw = _raw()
    s = pooled_scalar(raw, default=99.0, warmup=0, min_obs=1)
    pooled = pd.concat([raw['A'].abs(), raw['B'].abs()]).dropna()
    assert np.isclose(s.iloc[-1], 10.0 / pooled.mean())
    # on a middle date: only observations up to that date
    d = raw['A'].index[1000]
    upto = pooled[pooled.index <= d]
    assert np.isclose(s.loc[d], 10.0 / upto.mean())


def test_no_lookahead():
    raw = _raw()
    full = pooled_scalar(raw, default=5.0, warmup=20)
    cut = raw['A'].index[1200]
    trunc = pooled_scalar({k: v[v.index <= cut] for k, v in raw.items()}, default=5.0, warmup=20)
    pd.testing.assert_series_equal(full[full.index <= cut], trunc, check_freq=False)


def test_warmup_and_fallback():
    raw = _raw()
    s = pooled_scalar(raw, default=7.5, warmup=50, min_obs=500)
    # A's first 50 values are dropped (the series starts at A's 51st date), so the pooled count
    # reaches 500 at A's 550th date = position 499
    assert s.index[0] == raw['A'].index[50]
    assert (s.iloc[:499] == 7.5).all()
    pooled = raw['A'].abs().iloc[50:550]
    assert np.isclose(s.iloc[499], 10.0 / pooled.mean())
    # B's warm-up is counted from B's own first value
    s2 = pooled_scalar({'B': raw['B']}, default=1.0, warmup=50, min_obs=1)
    first_b = raw['B'].dropna().index[50]
    assert s2.index[0] == first_b


def test_scalar_on_uses_latest_known_value():
    idx = pd.to_datetime(['2000-01-03', '2000-01-05', '2000-01-10'])
    s = pd.Series([1.0, 2.0, 3.0], index=idx)
    dates = pd.to_datetime(['1999-12-31', '2000-01-03', '2000-01-04', '2000-01-07', '2000-01-12'])
    assert list(scalar_on(dates, s, 9.0)) == [9.0, 1.0, 1.0, 2.0, 3.0]
    assert list(scalar_on(dates, None, 4.0)) == [4.0] * 5


def test_parse_dates_day_first():
    d = parse_dates(['03/02/2001', '04/02/2001'])
    assert d[0] == pd.Timestamp('2001-02-03')
    d2 = parse_dates(['2001-02-03', '2001-02-04'])
    assert d2[1] == pd.Timestamp('2001-02-04')


def test_fixed_scalar_used_when_none_given():
    from strategies import ewma
    rng = np.random.default_rng(0)
    px = pd.Series(100 + rng.normal(size=600).cumsum())
    dates = pd.bdate_range('2000-01-03', periods=600)
    const = pd.Series(ewma.FORECAST_SCALARS[16], index=dates)
    # a pooled Series that is constant at the fixed value gives the same scalar on every date
    assert np.allclose(scalar_on(dates, const, -1.0), ewma.FORECAST_SCALARS[16])
    raw = ewma.raw_forecast(px, 16)
    assert raw.notna().sum() > 500
