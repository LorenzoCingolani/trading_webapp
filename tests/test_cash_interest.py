"""T-bill interest on the account's cash (steps/cash_interest.py) and its use in framework_main
and the Robustness / Performance Metrics calculations."""
import numpy as np
import pandas as pd
import pytest

from steps import cash_interest as ci
from steps import robustness as rb
from steps.p5_framework_one_function import framework_main
from p_pages.sharpe_ratio_page import portfolio_performance
from test_framework_instrument_order import _make_inputs  # same tests/ folder


def _rates_file(tmp_path, start='2023-12-01', periods=200, rate_3m=None, rate_1m=None):
    days = pd.bdate_range(start, periods=periods)
    r3 = np.full(len(days), 5.0) if rate_3m is None else rate_3m
    r1 = np.full(len(days), 4.0) if rate_1m is None else rate_1m
    path = tmp_path / 'rates.csv'
    pd.DataFrame({'Date': days.strftime('%Y-%m-%d'), 'tbill_3m': r3, 'tbill_1m': r1}).to_csv(path, index=False)
    return str(path)


def test_factors_calendar_days_and_previous_day_rate(tmp_path):
    days = pd.bdate_range('2024-01-01', periods=10)
    # rate jumps on 2024-01-05 (a Friday): the Friday -> Monday interest must still use it,
    # the Thursday -> Friday interest must not (it was only published on Friday)
    r3 = np.where(days >= pd.Timestamp('2024-01-05'), 10.0, 5.0)
    path = _rates_file(tmp_path, start='2024-01-01', periods=10, rate_3m=r3)
    f = ci.daily_interest_factors(days, '3m', path)
    assert f[0] == 0.0
    assert f[1] == pytest.approx(0.05 / 365)                     # Mon -> Tue, 1 day at 5%
    thu_fri = days.get_loc(pd.Timestamp('2024-01-05'))
    assert f[thu_fri] == pytest.approx(0.05 / 365)               # Thu -> Fri at Thursday's 5%
    assert f[thu_fri + 1] == pytest.approx(3 * 0.10 / 365)       # Fri -> Mon: 3 days at 10%
    assert ci.daily_interest_factors(days, '1m', path)[1] == pytest.approx(0.04 / 365)


def test_cash_interest_is_off_by_default():
    assert ci.CASH_INTEREST is None


def test_off_means_zero_and_bad_inputs_fail(tmp_path):
    days = pd.bdate_range('2024-01-01', periods=5)
    assert not ci.daily_interest_factors(days, None).any()
    with pytest.raises(ValueError):
        ci.daily_interest_factors(days, '6m', _rates_file(tmp_path))
    with pytest.raises(ValueError):   # simulation starts before the rates do
        ci.daily_interest_factors(pd.bdate_range('2020-01-01', periods=5), '3m', _rates_file(tmp_path))


def test_discount_to_investment_yield():
    from tools.update_tbill_rates import discount_to_investment
    # 5% discount on a 91-day bill: price 98.736, yield (100/98.736 - 1) x 365/91 = 5.134%
    assert discount_to_investment(pd.Series([5.0])).iloc[0] == pytest.approx(5.1340, abs=1e-3)


def test_framework_credits_interest_to_aum_only(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, 'RATES_CSV', _rates_file(tmp_path))
    csvs, fm, folder = _make_inputs(tmp_path)
    off = framework_main(fm, folder, csvs, 2.0, '%d/%m/%Y', 10_000_000, cash_interest=None)
    on = framework_main(fm, folder, csvs, 2.0, '%d/%m/%Y', 10_000_000, cash_interest='3m')

    assert (off['cash_interest'] == 0).all()
    prev = on['AUM'].shift(1)
    days = pd.Series(on.index, index=on.index).diff().dt.days
    np.testing.assert_allclose(on['cash_interest'].iloc[1:], (prev * 0.05 * days / 365).iloc[1:])
    # AUM moves by trading P&L + interest; total_pnl_today stays the trading P&L
    np.testing.assert_allclose(on['AUM'].diff().iloc[1:],
                               (on['total_pnl_today'] + on['cash_interest']).iloc[1:])
    np.testing.assert_allclose(off['AUM'].diff().iloc[1:], off['total_pnl_today'].iloc[1:])
    assert on['AUM'].iloc[-1] > off['AUM'].iloc[-1] * 1.01


def test_setting_is_the_default(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, 'RATES_CSV', _rates_file(tmp_path))
    monkeypatch.setattr(ci, 'CASH_INTEREST', '1m')
    csvs, fm, folder = _make_inputs(tmp_path)
    out = framework_main(fm, folder, csvs, 2.0, '%d/%m/%Y', 10_000_000)
    assert out['cash_interest'].iloc[1] == pytest.approx(10_000_000 * 0.04 / 365 * 1, rel=0.05)


def _orders(net, cash):
    dates = pd.bdate_range('2020-01-01', periods=len(net))
    aum = [100.0]
    for n, c in zip(net[1:], cash[1:]):
        aum.append(aum[-1] * (1 + n + c))
    aum = np.array(aum)
    prev = np.r_[np.nan, aum[:-1]]
    pnl = np.r_[0.0, (np.array(net) * prev)[1:]]
    interest = np.r_[0.0, (np.array(cash) * prev)[1:]]
    return pd.DataFrame({'Date': dates.strftime('%Y-%m-%d'), 'AUM': aum, 'total_pnl_today': pnl,
                         'total_pnl_carried_forward': pnl, 'total_pnl_intraday_trades': 0.0,
                         'cash_interest': interest, 'cash_interest_basis': '3m', 'X_alpha_current_pos': 1, 'X_alpha_trades_needed': 0,
                         'X_instrument_weight': 1.0})


def test_robustness_sharpe_on_trading_returns_cagr_on_total(tmp_path):
    rng = np.random.default_rng(1)
    n = 600
    net = np.r_[np.nan, rng.normal(0.0002, 0.01, n - 1)]
    cash = np.r_[np.nan, np.full(n - 1, 0.0002)]
    path = tmp_path / 'orders.csv'
    _orders(net, cash).to_csv(path, index=False)
    daily, iy = rb.read_run(str(path))
    np.testing.assert_allclose(daily['cash_return'].iloc[1:], cash[1:])
    np.testing.assert_allclose(daily['total_return'].iloc[1:], net[1:] + cash[1:])

    s = rb.period_summary(daily, iy, [('All', None, None)], n_boot=200).iloc[0]
    assert s['Sharpe (net)'] == pytest.approx(rb.sharpe(net[1:]))
    years = (daily['Date'].iloc[-1] - daily['Date'].iloc[0]).days / 365.25
    assert s['CAGR'] == pytest.approx((daily['AUM'].iloc[-1] / daily['AUM'].iloc[0]) ** (1 / years) - 1)
    assert s['Interest earned (a year)'] == pytest.approx(cash[1:].sum() / years)
    assert s['Net trading return (a year)'] == pytest.approx(net[1:].sum() / years)
    assert s['Total return (a year)'] == pytest.approx(s['Net trading return (a year)'] + s['Interest earned (a year)'])
    assert s[rb.TOTAL_SHARPE] == pytest.approx(rb.sharpe(net[1:] + cash[1:]))
    assert s[rb.TOTAL_SHARPE] > s['Sharpe (net)']

    y = rb.yearly_table(daily, iy).set_index('Year')
    for year, row in y.iterrows():
        part = daily[daily['Date'].dt.year == year].dropna(subset=['net_return'])
        assert row['Total return'] == pytest.approx(np.prod(1 + part['total_return']) - 1)
        assert row['Sharpe (net)'] == pytest.approx(rb.sharpe(part['net_return']))
        assert row[rb.TOTAL_SHARPE] == pytest.approx(rb.sharpe(part['total_return']))
        # in $: trading P&L and interest over the AUM at the start of the year add up exactly
        prev_aum = daily['AUM'].shift(1).loc[part.index]
        start = prev_aum.iloc[0]
        assert row['Net trading return'] == pytest.approx((part['net_return'] * prev_aum).sum() / start)
        assert row['Interest earned'] == pytest.approx((part['cash_return'] * prev_aum).sum() / start)
        assert row['Net trading return'] + row['Interest earned'] == pytest.approx(row['Total return'])


def test_performance_page_uses_aum_for_cagr_and_trading_returns_for_sharpe():
    rng = np.random.default_rng(2)
    n = 400
    net = np.r_[np.nan, rng.normal(0.0003, 0.01, n - 1)]
    cash = np.r_[np.nan, np.full(n - 1, 0.0002)]
    o = _orders(net, cash).set_index('Date')
    o.index = pd.to_datetime(o.index)
    perf = portfolio_performance(o)
    s = perf['summary']
    assert s['Has cash interest']
    assert s['Sharpe (net)'] == pytest.approx(rb.sharpe(net[1:]), rel=1e-9)
    assert s['CAGR'] == pytest.approx((o['AUM'].iloc[-1] / o['AUM'].iloc[0]) ** (1 / s['Years']) - 1)
    assert s[rb.TOTAL_SHARPE] == pytest.approx(rb.sharpe(net[1:] + cash[1:]))
    assert s[rb.TRADING_SHARPE] == pytest.approx(s['Sharpe (net)'])
    assert s['Interest earned (a year)'] == pytest.approx(cash[1:].sum() / s['Years'])
    assert s['Total return (a year)'] == pytest.approx(s['Net trading return (a year)'] + s['Interest earned (a year)'])
    assert s['Cash assumption'] == 'US 3-month T-bill'
    d = perf['decades']
    assert {rb.TRADING_SHARPE, rb.TOTAL_SHARPE, 'Net trading return (a year)',
            'Interest earned (a year)', 'Total return (a year)'} <= set(d.columns)


def test_runs_without_the_column_are_unchanged(tmp_path):
    rng = np.random.default_rng(3)
    net = np.r_[np.nan, rng.normal(0.0002, 0.01, 300)]
    o = _orders(net, np.zeros(len(net))).drop(columns=['cash_interest', 'cash_interest_basis'])
    path = tmp_path / 'old.csv'
    o.to_csv(path, index=False)
    daily, iy = rb.read_run(str(path))
    assert (daily['cash_return'].fillna(0) == 0).all()
    y = rb.yearly_table(daily, iy)
    assert (y['Interest earned'] == 0).all()
    np.testing.assert_allclose(y['Net trading return'], y['Total return'])
    np.testing.assert_allclose(y[rb.TOTAL_SHARPE], y['Sharpe (net)'])
    assert rb.cash_label(daily) == 'No interest on cash - ' + ci.OLD_RUN


def test_runs_record_their_cash_assumption(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, 'RATES_CSV', _rates_file(tmp_path))
    csvs, fm, folder = _make_inputs(tmp_path)
    for choice, label in [('3m', 'US 3-month T-bill'), ('1m', 'US 1-month T-bill'),
                          (None, 'No interest on cash (excess returns)')]:
        out = framework_main(fm, folder, csvs, 2.0, '%d/%m/%Y', 10_000_000, cash_interest=choice)
        assert (out['cash_interest_basis'] == ci.basis_code(choice)).all()
        path = tmp_path / f'run_{choice}.csv'
        out.to_csv(path)
        assert rb.cash_label(rb.read_run(str(path))[0]) == label
