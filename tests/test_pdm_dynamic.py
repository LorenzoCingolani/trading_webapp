"""Point-in-time PDM and weights (steps/pdm_dynamic.py): no look-ahead, weights over the active
instruments only, PDM = the same multiplier maths as the old full-history one."""
import numpy as np
import pandas as pd

from steps.multiplier_utils import diversification_multiplier
from steps.pdm_dynamic import MIN_WEEKS, active_weights, pdm_and_weights, point_in_time_pdm, to_daily
from steps.returns import weekly_returns


def _daily_returns(seed=1, days=1500):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('2000-01-03', periods=days)
    common = rng.normal(size=days)
    r = pd.DataFrame({k: 0.01 * (0.5 * common + rng.normal(size=days)) for k in 'ABCD'}, index=idx)
    r.loc[:idx[300], 'C'] = np.nan          # C starts later
    r.loc[idx[900]:, 'D'] = np.nan          # D stops trading
    r.iloc[[50, 51, 400], 0] = np.nan       # holidays in A
    return r


BASE = {'A': 0.25, 'B': 0.25, 'C': 0.25, 'D': 0.25}


def test_weights_sum_to_one_over_active_instruments():
    pdm, w = pdm_and_weights(_daily_returns(), BASE)
    sums = w.sum(axis=1)
    assert np.allclose(sums[sums > 0], 1.0)
    weekly = weekly_returns(_daily_returns())
    # C gets no weight until it has MIN_WEEKS weekly returns
    first_c = weekly['C'].notna().cumsum().ge(MIN_WEEKS).idxmax()
    assert (w.loc[:first_c - pd.Timedelta(days=1), 'C'] == 0).all()
    assert w.loc[first_c, 'C'] > 0
    # D drops out once it stops trading
    assert (w['D'].iloc[-10:] == 0).all()
    assert (pdm['n_active'].iloc[-10:] == 3).all()


def test_pdm_matches_direct_calculation():
    daily = _daily_returns()
    pdm, w = pdm_and_weights(daily, BASE)
    weekly = weekly_returns(daily)
    for t in [40, 120, 200, len(weekly) - 1]:
        active = w.columns[w.iloc[t] > 0]
        corr = weekly.iloc[:t + 1][active].corr()
        expected = diversification_multiplier(corr, w.iloc[t][active].to_numpy(), 2)
        assert np.isclose(pdm['PDM'].iloc[t], expected.multiplier, rtol=0, atol=1e-10)
        assert np.isclose(pdm['PDM_uncapped'].iloc[t], expected.uncapped_multiplier, rtol=0, atol=1e-10)


def test_no_lookahead_truncation():
    daily = _daily_returns()
    full_pdm, full_w = pdm_and_weights(daily, BASE)
    for cut in ['2001-06-15', '2002-09-27', '2004-01-09']:
        pdm, w = pdm_and_weights(daily.loc[:cut], BASE)
        pd.testing.assert_frame_equal(pdm, full_pdm.loc[pdm.index])
        pd.testing.assert_frame_equal(w, full_w.loc[w.index])


def test_to_daily_applies_from_each_friday():
    weekly = pd.DataFrame({'x': [1.0, 2.0]}, index=pd.to_datetime(['2024-01-05', '2024-01-12']))
    days = pd.bdate_range('2024-01-04', '2024-01-16')
    out = to_daily(weekly, days)['x']
    assert np.isnan(out.loc['2024-01-04'])
    assert out.loc['2024-01-05'] == 1.0 and out.loc['2024-01-11'] == 1.0
    assert out.loc['2024-01-12'] == 2.0 and out.loc['2024-01-16'] == 2.0


def test_single_active_instrument_has_pdm_one():
    weekly = weekly_returns(_daily_returns()[['A']])
    w = active_weights(weekly, {'A': 1.0})
    pdm = point_in_time_pdm(weekly, w)
    assert (pdm['PDM'][pdm['n_active'] == 1] == 1.0).all()


def test_position_sizing_uses_pdm_and_weights_by_date(tmp_path):
    from steps.p5_framework_one_function import framework_main
    from test_framework_instrument_order import _make_inputs  # same tests/ folder
    csvs, fm, folder = _make_inputs(tmp_path)
    dates = pd.to_datetime(csvs['AAA']['Date'], format='%d/%m/%Y')
    # PDM steps from 1.5 to 2.0 halfway; NG has no weight for the first half
    half = dates.iloc[60]
    pdm = pd.Series([1.5, 2.0], index=[dates.iloc[0], half])
    weights = pd.DataFrame({'AAA': [0.5, 1 / 3], 'NG': [0.0, 1 / 3], 'NQ': [0.5, 1 / 3]},
                           index=[dates.iloc[0], half])
    out = framework_main(fm, folder, csvs, pdm, '%d/%m/%Y', 10_000_000, buffer_size=0.0,
                         instrument_weights=weights)
    assert (out['PDM'].iloc[:60] == 1.5).all() and (out['PDM'].iloc[60:] == 2.0).all()
    assert (out['NG_alpha_target_pos'].iloc[:60] == 0).all()
    assert (out['NG_instrument_weight'].iloc[:60] == 0).all()
    for name in ('AAA', 'NQ'):
        expected = (out[f'{name}_alpha_subsystem_position'].astype(float) * out['PDM']
                    * out[f'{name}_instrument_weight'].astype(float))
        np.testing.assert_allclose(out[f'{name}_optimal_pos'].astype(float), expected, rtol=1e-12)
    assert np.isclose(out['AAA_instrument_weight'].iloc[0], 0.5)
    assert np.isclose(out['AAA_instrument_weight'].iloc[-1], 1 / 3)
