import numpy as np
import pandas as pd
import pytest

from steps.p2_validation import FDM_CAP, expanding_corr, forecast


def _series(k, T=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(T, k)) @ np.triu(np.full((k, k), 0.5)) * 0.01
    x[:5, 0] = 0.0                      # flat start: zero variance -> NaN in pandas
    x[[20, 21, 150], 0] = np.nan        # gaps in one model only
    if k > 1:
        x[:3, 1] = np.nan               # later start for another
    return [x[:, i] for i in range(k)]


@pytest.mark.parametrize('k', [1, 2, 3])
def test_matches_pandas_corr_every_day(k):
    s = _series(k)
    fast = expanding_corr(s)
    frame = pd.DataFrame(s).T
    for t in range(len(frame)):
        np.testing.assert_allclose(fast[t], frame.iloc[:t + 1].corr().to_numpy(), atol=1e-10, equal_nan=True)


@pytest.mark.parametrize('k', [1, 2, 3])
def test_combined_forecast_matches_per_day_loop(k):
    from steps.multiplier_utils import diversification_multiplier
    s = _series(k, T=200, seed=k)
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2020-01-01', periods=200)
    frames = [pd.DataFrame({'Date': dates, 'forecast*returns': r, 'forecast_pct_return': r,
                            'capped_forecast': rng.uniform(-20, 20, 200)}) for r in s]
    W = np.ones(k) / k
    corr = expanding_corr([f['forecast_pct_return'].to_numpy() for f in frames])
    for t in range(1, 200):
        expected = forecast([f[f['Date'] <= dates[t]] for f in frames], W)
        M = diversification_multiplier(corr[t], W, FDM_CAP).multiplier
        got = np.clip(M * np.dot(W, [f['capped_forecast'].iloc[t] for f in frames]), -20, 20)
        np.testing.assert_allclose([got, M], expected, atol=1e-10, equal_nan=True)
