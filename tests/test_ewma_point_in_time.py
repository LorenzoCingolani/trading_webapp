"""Point-in-time EWMA cost filter and speed-combining multiplier (steps/ewma_point_in_time.py):
the maths, the yearly decision, and no look-ahead through strategies/ewma.calc."""
import numpy as np
import pandas as pd

from steps import ewma_point_in_time as pit
from steps.multiplier_utils import diversification_multiplier


def _prices(days=2600, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('2000-01-03', periods=days)
    px = 100 + np.cumsum(rng.normal(scale=1.0, size=days))
    return idx, pd.Series(px)


def test_expanding_turnover_ends_at_full_history_value():
    from strategies.ewma import _calc_turnover, raw_forecast
    from steps.volatility import simple_price_volatility
    _, px = _prices()
    fc = (raw_forecast(px, 8) * 5.3).clip(-20, 20)
    t = _calc_turnover(fc, px, simple_price_volatility(px), 50.0, 1.0)
    exp = pit.expanding_turnover(t['trades_needed'], t['current_pos'])
    assert np.isclose(exp.iloc[-1], t['turnover'])
    # an earlier value is the same formula on the history to that date only
    k = 1000
    t_k = _calc_turnover(fc.iloc[:k], px.iloc[:k], simple_price_volatility(px).iloc[:k], 50.0, 1.0)
    assert np.isclose(exp.iloc[k - 1], t_k['turnover'])


def test_eligibility_decided_at_year_end_and_applied_next_year():
    idx = pd.bdate_range('2000-01-03', '2003-12-31')
    n = len(idx)
    turnover = pd.Series(10.0, index=range(n))          # max payable 0.013
    cost = pd.Series(0.001, index=range(n))
    in_2001 = np.asarray(idx.year == 2001)
    cost[in_2001] = 0.05                                 # too expensive during 2001
    e = pit.eligible_by_date(turnover, cost, idx, min_days=100)
    years = pd.Series(idx.year)
    assert e[years == 2000].all() and e[years == 2001].all()   # 2001 is judged at its own year end
    assert not e[years == 2002].any()                          # ... and switched off for 2002
    assert e[years == 2003].all()                              # 2002 was cheap again
    # before min_days of history: eligible whatever the cost
    e2 = pit.eligible_by_date(turnover, pd.Series(1.0, index=range(n)), idx, min_days=n + 1)
    assert e2.all()


def test_fdm_matches_direct_calculation_on_each_date():
    rng = np.random.default_rng(2)
    T = 900
    common = rng.normal(size=T)
    r = np.column_stack([0.6 * common + rng.normal(size=T) for _ in range(3)])
    r[0] = np.nan
    eligible = np.ones((T, 3), dtype=bool)
    eligible[600:, 2] = False                           # third speed switched off later
    fdm = pit.point_in_time_fdm(r, eligible, cap=2.0, min_obs=300)
    assert (fdm[:300] == 1.0).all()                     # not enough observations yet
    for t, act in [(450, [0, 1, 2]), (800, [0, 1])]:
        c = pd.DataFrame(r[: t + 1]).corr().iloc[act, act].to_numpy()
        expected = diversification_multiplier(pd.DataFrame(c), np.ones(len(act)) / len(act), 2.0).multiplier
        assert np.isclose(fdm[t], expected)


def test_fdm_has_no_lookahead():
    rng = np.random.default_rng(3)
    r = rng.normal(size=(700, 3)) + rng.normal(size=(700, 1))
    e = np.ones((700, 3), dtype=bool)
    full = pit.point_in_time_fdm(r, e, 2.0, min_obs=100)
    cut = pit.point_in_time_fdm(r[:400], e[:400], 2.0, min_obs=100)
    assert np.allclose(full[:400], cut)


def test_combine_speeds():
    fc = np.array([[np.nan, np.nan], [4.0, 8.0], [4.0, 8.0], [4.0, 8.0]])
    el = np.array([[True, True], [True, True], [False, True], [False, False]])
    combined, n = pit.combine_speeds(fc, el, np.array([1.0, 1.5, 1.5, 1.5]), cap=20.0)
    assert np.isnan(combined[0])
    assert combined[1] == 9.0 and combined[2] == 12.0 and combined[3] == 0.0
    assert list(n) == [0, 2, 1, 0]


def test_standard_cost_by_date():
    idx = pd.RangeIndex(600)
    px = pd.Series(100.0, index=idx)
    vol = pd.Series(np.r_[np.full(300, 1.0), np.full(300, 2.0)], index=idx)
    sc = pit.standard_cost_by_date(px, vol, point_value=10.0, half_spread=0.05, commission=1.0, fallback=9.9)
    one_way = 0.05 * 10 + 1.0
    assert np.isclose(sc.iloc[299], 2 * one_way / (1.0 * 10 * 16))
    assert np.isclose(sc.iloc[-1], 2 * one_way / (2.0 * 10 * 16))   # past-year average vol = 2
    assert (pit.standard_cost_by_date(px, vol, 10.0, np.nan, 1.0, fallback=0.02) == 0.02).all()


def test_ewma_calc_combined_forecast_has_no_lookahead(tmp_path, monkeypatch):
    """The whole EWMA step on data cut at a date gives the same combined forecast up to that date."""
    from strategies import ewma
    monkeypatch.chdir(tmp_path)
    idx, px = _prices(days=2400)
    data = pd.DataFrame({'Date': idx.strftime('%d/%m/%Y'), 'PX_CLOSE_1D': px,
                         'BID': 100.0, 'ASK': 100.5, 'EXECUTION_COST': 2.0, 'CLEARING_COST': 1.0})

    def combined(d):
        ewma.calc('TST', d, ewma.EWMA_SPEEDS, 0.001, 1.0, 50.0)
        c = pd.read_csv(tmp_path / 'DATA' / 'output_instruments' / 'TST_EWMA_combined.csv')
        return c['capped_forecast'].to_numpy()

    full = combined(data)
    cut = 1500
    part = combined(data.iloc[:cut].copy())
    assert np.allclose(full[:cut], part, equal_nan=True)
