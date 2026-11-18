import numpy as np
import pandas as pd

from steps.p1_analysis import _compute_ewma_norm


def _random_walk_file(n=2000, seed=1, level=4000.0, adjustment=-1500.0):
    # Back-adjusted price = held contract price + a constant roll adjustment
    rng = np.random.default_rng(seed)
    held = level * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    dates = pd.bdate_range('2015-01-01', periods=n).strftime('%d/%m/%Y')
    return pd.DataFrame({'Date': dates, 'PX_CLOSE_1D': held + adjustment, 'current_price': held})


def test_forecasts_are_graded_not_mostly_capped():
    # Book formula: (EWMA(N) - EWMA(4N)) / sigma_N x scalar. Without dividing by sigma_N
    # (~100 by construction) almost every forecast sits at the +/-20 cap.
    out = _compute_ewma_norm(_random_walk_file()).iloc[300:]
    for span in (4, 16, 64):
        f = out[f'ewma_norm_{span}_forecast'].dropna()
        assert 4 < f.abs().mean() < 16, span
        assert (f.abs() >= 19.999).mean() < 0.2, span


def test_roll_adjustment_does_not_change_forecast():
    # Volatility in price terms uses the held contract price, so a constant back-adjustment
    # (same changes, shifted level) gives the same forecast
    a = _compute_ewma_norm(_random_walk_file(adjustment=0.0))
    b = _compute_ewma_norm(_random_walk_file(adjustment=-1500.0))
    pd.testing.assert_series_equal(a['ewma_norm_16_forecast'], b['ewma_norm_16_forecast'])
