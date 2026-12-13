import numpy as np
import pandas as pd
import pytest

from steps import robustness as rb


def _daily(returns, start='2001-01-02'):
    dates = pd.bdate_range(start, periods=len(returns) + 1)
    r = np.concatenate([[np.nan], returns])
    return pd.DataFrame({'Date': dates, 'AUM': 1e7 * np.concatenate([[1.0], np.cumprod(1 + np.asarray(returns))]),
                         'net_return': r, 'gross_return': r, 'cost_return': np.where(np.isnan(r), np.nan, 0.0001)})


def test_sharpe_and_drawdown_by_hand():
    r = np.array([0.01, -0.02, 0.01, 0.005])
    assert rb.sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * 16)
    # account 1 -> 1.01 -> 0.9898 -> ...: worst fall is from 1.01 to 0.9898
    assert rb.max_drawdown(r) == pytest.approx(0.9898 / 1.01 - 1)
    # a fall straight from the start counts
    assert rb.max_drawdown(np.array([-0.1, 0.05])) == pytest.approx(-0.1)


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(0)
    n, size, block = 1000, 400, 20
    idx = rb.stationary_bootstrap_indices(n, size, block, rng)
    assert idx.shape == (size, n) and idx.min() >= 0 and idx.max() < n
    # consecutive (with wrap-around) except at jumps; mean block length close to 20
    cont = (idx[:, 1:] == (idx[:, :-1] + 1) % n)
    mean_block = cont.size / (cont.size - cont.sum())
    assert 17 < mean_block < 23


def test_bootstrap_deterministic_and_centred():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 3000)
    a = rb.bootstrap(r, 256, n_boot=600)
    b = rb.bootstrap(r, 256, n_boot=600)
    np.testing.assert_array_equal(a['sharpe'], b['sharpe'])
    lo, hi = rb.interval(a['sharpe'])
    assert lo < rb.sharpe(r) < hi
    assert (a['max_dd'] <= 0).all()


def test_bootstrap_stats_match_observed_on_identity_resample():
    r = np.array([0.01, -0.02, 0.015, 0.003, -0.004])
    s, c, m = rb._stats(r[None, :], periods_per_year=256)
    assert s[0] == pytest.approx(rb.sharpe(r))
    assert c[0] == pytest.approx(np.prod(1 + r) ** (256 / len(r)) - 1)
    assert m[0] == pytest.approx(rb.max_drawdown(r))


def test_paired_difference_zero_for_same_run_and_needs_same_dates():
    r = np.random.default_rng(2).normal(0, 0.01, 500)
    d = rb.paired_sharpe_difference(r, r, n_boot=200)
    assert np.allclose(d, 0)
    with pytest.raises(ValueError):
        rb.paired_sharpe_difference(r, r[:-1], n_boot=10)


def test_paired_summary_uses_common_dates_only():
    rng = np.random.default_rng(3)
    a = _daily(rng.normal(0.001, 0.01, 800))
    b = _daily(rng.normal(0.0, 0.01, 600), start=str(a['Date'].iloc[201].date()))
    p = rb.paired_summary(a, b, [('all', None, None)], n_boot=200)
    common = a.set_index('Date')['net_return'].dropna().index.intersection(b.set_index('Date')['net_return'].dropna().index)
    assert p['Days'].iloc[0] == len(common)
    assert p['Low'].iloc[0] <= p['A - B'].iloc[0] <= p['High'].iloc[0]


def test_turnover_formula():
    # instrument A: trades 10 a day on 256 days, |position| 100 -> 10*256 / (2*100) = 12.8 a year
    # instrument B: half the trading -> 6.4. Weights 3:1 -> (3*12.8 + 6.4) / 4 = 11.2
    iy = pd.DataFrame({'year': [2001, 2001], 'instrument': ['A', 'B'], 'trades_abs': [2560.0, 1280.0],
                       'pos_abs_sum': [25600.0, 25600.0], 'days': [256, 256], 'weight_sum': [0.75 * 256, 0.25 * 256]})
    assert rb.turnover(iy) == pytest.approx(11.2)


def test_read_run_and_yearly(tmp_path):
    dates = pd.bdate_range('2001-12-27', periods=8)
    pnl = np.array([0, 100, -50, 200, 0, 300, -100, 50.0])
    cost = np.array([0, -10, 0, -5, 0, 0, -20, 0.0])
    aum = 1000 + np.cumsum(pnl)
    o = pd.DataFrame({'AUM': aum, 'total_pnl_today': pnl, 'total_pnl_carried_forward': pnl - cost,
                      'total_pnl_intraday_trades': cost,
                      'X_alpha_current_pos': [0, 2, 2, 4, 4, 4, 2, 2], 'X_alpha_trades_needed': [0, 2, 0, 2, 0, 0, -2, 0],
                      'X_instrument_weight': 1.0}, index=pd.Index(dates.strftime('%Y-%m-%d'), name='Date'))
    path = tmp_path / 'orders_20010101_000000.csv'
    o.to_csv(path)
    daily, iy = rb.read_run(str(path))
    assert daily['net_return'].iloc[1] == pytest.approx(100 / 1000)
    assert daily['cost_return'].iloc[1] == pytest.approx(10 / 1000)
    # turnover counted from the first traded day (row 1)
    assert iy['days'].sum() == 7
    y = rb.yearly_table(daily, iy).set_index('Year')
    r2002 = daily.loc[daily['Date'].dt.year == 2002, 'net_return']
    assert y.loc[2002, 'Total return'] == pytest.approx(np.prod(1 + r2002) - 1)
    # compounding the yearly returns gives the whole-run return = end AUM / start AUM
    assert np.prod(1 + y['Total return']) == pytest.approx(aum[-1] / aum[0])


def test_period_summary_full_matches_observed():
    rng = np.random.default_rng(4)
    d = _daily(rng.normal(0.0006, 0.01, 1500))
    iy = pd.DataFrame(columns=['year', 'instrument', 'trades_abs', 'pos_abs_sum', 'days', 'weight_sum'])
    s = rb.period_summary(d, iy, [('Full history', None, None)], n_boot=300).iloc[0]
    r = d['net_return'].dropna()
    assert s['Sharpe (net)'] == pytest.approx(rb.sharpe(r))
    years = (d['Date'].iloc[-1] - d['Date'].iloc[0]).days / 365.25
    assert s['CAGR'] == pytest.approx((d['AUM'].iloc[-1] / d['AUM'].iloc[0]) ** (1 / years) - 1)
    assert s['Sharpe low'] < s['Sharpe (net)'] < s['Sharpe high']


def test_walk_forward_uses_only_earlier_years():
    rng = np.random.default_rng(5)
    n = 256 * 14
    good, bad = _daily(rng.normal(0.001, 0.01, n), '1990-01-01'), _daily(rng.normal(0.0, 0.01, n), '1990-01-01')
    choices, daily = rb.walk_forward({'good': good, 'bad': bad}, min_years=10)
    assert (choices['Chosen'] == 'good').all()
    assert np.isnan(daily['net_return'].iloc[0]) and daily['Date'].iloc[1].year == choices['Year'].iloc[0]
    # making 'bad' brilliant in the last year must not change that year's choice
    last = choices['Year'].iloc[-1]
    bad2 = bad.copy()
    bad2.loc[bad2['Date'].dt.year == last, 'net_return'] = 0.05
    choices2, _ = rb.walk_forward({'good': good, 'bad': bad2}, min_years=10)
    pd.testing.assert_frame_equal(choices, choices2)


# ---------------------------------------------------------------- weight-sweep batches and publishing
import importlib.util
import json
import os
import sys

_spec = importlib.util.spec_from_file_location(
    'weight_sweep', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools', 'weight_sweep.py'))
ws = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ws)

# Stand-in for one split's process: writes a small orders.csv and marks the split done, or fails
# (exit code 1, like a crash in the pipeline) when its EWMA weight is in FAIL.
_FAKE_SPLIT = r'''
import json, os, sys
we, folder, fail = float(sys.argv[1]), sys.argv[2], [float(x) for x in sys.argv[3].split(',') if x]
meta_path = os.path.join(folder, 'meta.json')
meta = json.load(open(meta_path))
if we in fail:
    print('Traceback: simulated failure', flush=True)
    sys.exit(1)
import datetime as dt
d0 = dt.date(2020, 1, 1)
rows = ['Date,AUM,total_pnl_today,total_pnl_carried_forward,total_pnl_intraday_trades,X_alpha_current_pos,X_alpha_trades_needed,X_instrument_weight']
aum = 1e7
for i in range(60):
    pnl = 0 if i == 0 else (1 + we) * 1000 * ((-1) ** i) + 500
    aum += pnl
    rows.append(f'{d0 + dt.timedelta(days=i)},{aum},{pnl},{pnl},0,1,0,1')
open(os.path.join(folder, 'orders.csv'), 'w').write('\n'.join(rows) + '\n')
meta.update(status='done', label=meta['label'])
json.dump(meta, open(meta_path, 'w'))
'''


def _fake_command(script, fail=()):
    def cmd(we, folder):
        return [sys.executable, str(script), str(we), folder, ','.join(str(f) for f in fail)]
    return cmd


def _published_paths(root):
    return sorted(r['path'] for r in rb.list_runs(os.path.join(root, 'no_orders'), root) if r['kind'] == 'sweep')


def test_failed_rerun_keeps_previous_results(tmp_path):
    root = str(tmp_path / 'sweep')
    script = tmp_path / 'fake_split.py'
    script.write_text(_FAKE_SPLIT)
    weights = [0.6, 0.5, 0.4]

    # 1. a successful batch is published
    first = ws.new_batch(weights, root)
    assert ws.run_batch(first, weights, root, _fake_command(script)) is True
    assert rb.published_batch(root)['batch'] == os.path.basename(first)
    before = _published_paths(root)
    assert len(before) == 3
    contents = {p: open(p).read() for p in before}

    # 2. a rerun in which one split fails: new folder, not published, previous results untouched
    second = ws.new_batch(weights, root)
    assert second != first
    assert ws.run_batch(second, weights, root, _fake_command(script, fail=[0.5])) is False
    assert rb.published_batch(root)['batch'] == os.path.basename(first)
    assert _published_paths(root) == before
    assert all(open(p).read() == c for p, c in contents.items())
    b2 = next(b for b in rb.batches(root) if b['name'] == os.path.basename(second))
    assert b2['status'] == 'failed' and b2['failed_splits'] == ['EWMA 50 / carry 50'] and not b2['published']
    # the other two splits of the failed batch did finish, but are not shown
    assert sum(m['status'] == 'done' for m in b2['splits']) == 2
    # the previous results still load and give the same numbers
    daily, _ = rb.read_run(before[0])
    assert daily['net_return'].notna().sum() == 59

    # 3. while a batch is running, list_runs still gives the published one
    third = ws.new_batch(weights, root)
    ws._update(os.path.join(third, rb.BATCH_FILE), status='running', coordinator_pid=os.getpid())
    assert _published_paths(root) == before
    assert next(b for b in rb.batches(root) if b['name'] == os.path.basename(third))['status'] == 'running'

    # 4. a successful rerun replaces the published batch and deletes the old published one; the
    #    failed batch is kept for its logs
    fourth = ws.new_batch(weights, root)
    assert ws.run_batch(fourth, weights, root, _fake_command(script)) is True
    assert rb.published_batch(root)['batch'] == os.path.basename(fourth)
    assert all(p.startswith(fourth) for p in _published_paths(root))
    assert not os.path.exists(first) and os.path.exists(second)


def test_batch_marked_running_without_its_process_shows_stopped(tmp_path):
    root = str(tmp_path / 'sweep')
    b = ws.new_batch([0.5], root)
    ws._update(os.path.join(b, rb.BATCH_FILE), status='running', coordinator_pid=99999999)
    assert rb.batches(root)[0]['status'] == 'stopped'
