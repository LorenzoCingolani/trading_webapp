"""Robustness checks on saved Position Sizing runs (used by p_pages/robustness_page.py).

Everything here works from a run's saved daily results (the orders file framework_main writes):
- daily net return = total_pnl_today / previous day's AUM (after the trading costs the
  simulation charged), gross = total_pnl_carried_forward / previous AUM, costs = the charged
  costs / previous AUM. Same definitions as the Performance Metrics page.
- cash interest (steps/cash_interest.py), if the run had it: cash_return = cash_interest /
  previous AUM, total_return = net_return + cash_return (the AUM change). Sharpe ratios use
  net_return (the trading return, i.e. excess over cash); returns, CAGR and drawdowns use
  total_return, as a fund reports them. Without interest the two are the same.
- year-by-year table: net trading return, interest earned and total return, the Trading-Only
  and Total Return Sharpe ratios (0% benchmark), realised volatility, max drawdown, turnover, costs;
- period summaries with 95% stationary block-bootstrap intervals for Sharpe, CAGR and max
  drawdown, and a paired Sharpe-difference interval for two runs over the same dates;
- an annual anchored walk-forward choice between the weight-sweep runs.

Bootstrap: stationary block bootstrap (Politis & Romano 1994): blocks of consecutive days with
random lengths, mean 20 days, so the volatility clustering and autocorrelation within a few
weeks are kept. 5,000 resamples, fixed seed, so the same run gives the same interval each time.
The paired version applies the SAME resampled days to both runs, which is what makes the
interval on their difference much narrower than the two separate intervals suggest.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

TRADING_DAYS = 256          # annualisation used throughout the app
N_BOOT = 5_000
MEAN_BLOCK = 20             # mean block length in days
SEED = 20261212
CHUNK = 200                 # resamples per batch (memory: CHUNK x days x 8 bytes per array)
CACHE_VERSION = 3           # bump when cached tables change shape (3: cash interest columns + Sharpe labels)

_POS, _TRADES, _WEIGHT = '_alpha_current_pos', '_alpha_trades_needed', '_instrument_weight'
_TOTALS = ['AUM', 'total_pnl_today', 'total_pnl_carried_forward', 'total_pnl_intraday_trades']
_CASH = 'cash_interest'
_BASIS = 'cash_interest_basis'
# The two ratios shown side by side (both: mean / standard deviation of daily returns x 16, no
# benchmark subtracted):
TRADING_SHARPE = 'Trading-Only Sharpe (0% benchmark)'   # net futures returns, before cash interest
TOTAL_SHARPE = 'Total Return Sharpe (0% benchmark)'     # net futures returns + credited T-bill interest


def _total(daily: pd.DataFrame) -> pd.Series:
    """total_return, or net_return for a daily table from before cash interest existed."""
    return daily['total_return'] if 'total_return' in daily.columns else daily['net_return']


def _cash(daily: pd.DataFrame) -> pd.Series:
    return daily['cash_return'] if 'cash_return' in daily.columns else daily['net_return'] * 0.0


def cash_label(daily: pd.DataFrame) -> str:
    """The cash assumption a run was made with, for display (see steps/cash_interest.py)."""
    from steps.cash_interest import basis_label
    code = daily['cash_basis'].iloc[0] if 'cash_basis' in daily.columns and len(daily) else ''
    return basis_label(code if code else None)


def return_breakdown(net, cash, years: float) -> dict:
    """Average yearly returns (sum of the daily returns / calendar years spanned, so the parts add
    up exactly and interest matches the rate earned) and the two ratios, from daily trading
    returns (net, after costs) and cash-interest returns on the same days.
    - TRADING_SHARPE: mean(net) / sd(net) x 16 - net futures returns before cash interest, 0%
      benchmark;
    - TOTAL_SHARPE: mean(total) / sd(total) x 16 - net futures returns plus credited T-bill
      interest, 0% benchmark. For a run without interest the two are equal."""
    net = np.asarray(net, dtype=float)
    cash = np.asarray(cash, dtype=float)
    ok = np.isfinite(net)
    net, cash = net[ok], np.nan_to_num(cash[ok])
    total = net + cash
    per_year = (lambda x: float(x.sum() / years)) if len(net) and years and years > 0 else (lambda x: np.nan)
    return {
        'Net trading return (a year)': per_year(net),
        'Interest earned (a year)': per_year(cash),
        'Total return (a year)': per_year(total),
        TRADING_SHARPE: sharpe(net),
        TOTAL_SHARPE: sharpe(total),
    }


# ---------------------------------------------------------------- reading a saved run
def _parse_dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format='%Y-%m-%d', errors='coerce')
    if d.isna().mean() > 0.5:
        d = pd.to_datetime(s, format='%d/%m/%Y', errors='coerce')
    return d


def read_run(orders_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(daily, inst_year) from an orders file.

    daily: Date, AUM, net_return, gross_return, cost_return (a positive number = costs paid as a
    fraction of the previous day's AUM), cash_return (0 for a run without cash interest) and
    total_return. The first row has no return (no previous AUM) and is kept, because its date
    starts the first period.
    inst_year: per instrument and calendar year, from the instrument's first traded day on:
    sum |trades|, sum |position|, number of days and sum of its daily instrument weight. Turnover
    for any set of years follows exactly from these sums (see turnover())."""
    cols = pd.read_csv(orders_path, nrows=0).columns
    date_col = cols[0]
    insts = [c[:-len(_POS)] for c in cols if c.endswith(_POS)]
    insts = [i for i in insts if f'{i}{_TRADES}' in cols]
    totals = _TOTALS + ([_CASH] if _CASH in cols else [])
    basis_col = [_BASIS] if _BASIS in cols else []
    use = ([date_col] + totals + basis_col +
           [f'{i}{s}' for i in insts for s in (_POS, _TRADES, _WEIGHT) if f'{i}{s}' in cols])
    o = pd.read_csv(orders_path, usecols=use, low_memory=False)
    dates = _parse_dates(o[date_col])
    o = o[dates.notna()].reset_index(drop=True)
    dates = dates[dates.notna()].reset_index(drop=True)

    num = {c: pd.to_numeric(o[c], errors='coerce') for c in totals}
    prev = num['AUM'].shift(1).replace(0.0, np.nan)
    net = num['total_pnl_today'] / prev
    cash = (num[_CASH].fillna(0.0) / prev) if _CASH in num else net * 0.0
    basis = o[_BASIS].dropna().astype(str) if basis_col else pd.Series(dtype=str)
    daily = pd.DataFrame({
        'Date': dates, 'AUM': num['AUM'],
        'net_return': net,
        'gross_return': num['total_pnl_carried_forward'] / prev,
        'cost_return': -num['total_pnl_intraday_trades'] / prev,
        'cash_return': cash,
        'total_return': net + cash,
        'cash_basis': basis.iloc[0] if len(basis) else '',   # '' = run made before the option
    })

    rows = []
    year = dates.dt.year.to_numpy()
    for i in insts:
        pos = pd.to_numeric(o[f'{i}{_POS}'], errors='coerce').fillna(0).abs().to_numpy()
        trd = pd.to_numeric(o[f'{i}{_TRADES}'], errors='coerce').fillna(0).abs().to_numpy()
        wcol = f'{i}{_WEIGHT}'
        w = pd.to_numeric(o[wcol], errors='coerce').fillna(0).to_numpy() if wcol in o.columns else np.ones(len(o))
        live = np.flatnonzero((pos != 0) | (trd != 0))
        if len(live) == 0:
            continue
        s = slice(live[0], None)
        part = pd.DataFrame({'year': year[s], 'trades_abs': trd[s], 'pos_abs': pos[s], 'weight': w[s]})
        g = part.groupby('year').agg(trades_abs=('trades_abs', 'sum'), pos_abs_sum=('pos_abs', 'sum'),
                                     days=('pos_abs', 'size'), weight_sum=('weight', 'sum')).reset_index()
        g.insert(1, 'instrument', i)
        rows.append(g)
    inst_year = (pd.concat(rows, ignore_index=True) if rows else
                 pd.DataFrame(columns=['year', 'instrument', 'trades_abs', 'pos_abs_sum', 'days', 'weight_sum']))
    return daily, inst_year


def file_key(*paths: str, extra: str = '') -> str:
    """Short key that changes when any of the files changes (path, size, modification time)."""
    parts = []
    for p in paths:
        s = os.stat(p)
        parts.append(f'{os.path.abspath(p)}|{s.st_size}|{s.st_mtime_ns}')
    return hashlib.sha1(('||'.join(parts) + '|' + extra).encode()).hexdigest()[:16]


def cached_frame(cache_dir: str, key: str, compute) -> pd.DataFrame:
    """compute() once per key, kept as a parquet file in cache_dir."""
    path = os.path.join(cache_dir, f'{key}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = compute()
    os.makedirs(cache_dir, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def read_run_cached(orders_path: str, cache_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """read_run(), stored in cache_dir and reused while the orders file is unchanged (same size
    and modification time). The orders files are large; this keeps the page quick."""
    key = file_key(orders_path, extra=f'v{CACHE_VERSION}')
    d_path, i_path = os.path.join(cache_dir, f'{key}_daily.parquet'), os.path.join(cache_dir, f'{key}_inst_year.parquet')
    if os.path.exists(d_path) and os.path.exists(i_path):
        return pd.read_parquet(d_path), pd.read_parquet(i_path)
    daily, inst_year = read_run(orders_path)
    os.makedirs(cache_dir, exist_ok=True)
    daily.to_parquet(d_path, index=False)
    inst_year.to_parquet(i_path, index=False)
    return daily, inst_year


# ---------------------------------------------------------------- observed metrics
def sharpe(r: np.ndarray | pd.Series) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return np.nan
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def max_drawdown(r: np.ndarray | pd.Series) -> float:
    """Worst fall from a peak of the account value built from these returns, starting at 1
    (so a fall from the period's starting value counts)."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return np.nan
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def _years_spanned(daily: pd.DataFrame, rows: pd.Index) -> float:
    """Calendar years covered by the returns at these rows: from the date BEFORE the first one
    (the return on row k is the move from date k-1 to date k) to the last one."""
    first = rows[0]
    start = daily['Date'].iloc[first - 1] if first > 0 else daily['Date'].iloc[first]
    return (daily['Date'].iloc[rows[-1]] - start).days / 365.25


def turnover(inst_year: pd.DataFrame, years=None) -> float:
    """Portfolio turnover (round trips a year) over the given calendar years: each instrument's
    Carver turnover, |trades| per year / (2 x average |position|) = sum|trades| x 256 /
    (2 x sum|position|), averaged with the instrument weights it actually had (weight-days).
    Counted from each instrument's first traded day, as on the Performance Metrics page; that page
    averages with the Settings weights instead of the weights the simulation used, so the two
    differ slightly."""
    d = inst_year if years is None else inst_year[inst_year['year'].isin(list(years))]
    g = d.groupby('instrument')[['trades_abs', 'pos_abs_sum', 'weight_sum']].sum()
    g = g[g['pos_abs_sum'] > 0]
    if g.empty or g['weight_sum'].sum() <= 0:
        return np.nan
    t = g['trades_abs'] * TRADING_DAYS / (2.0 * g['pos_abs_sum'])
    return float((t * g['weight_sum']).sum() / g['weight_sum'].sum())


def yearly_table(daily: pd.DataFrame, inst_year: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar year.
    - Total return: the year's change in AUM (compounds the daily total returns);
    - Net trading return and Interest earned: that year's trading P&L (after costs) and interest
      in $, divided by the AUM at the start of the year - so the two add up exactly to the
      total return;
    - Sharpe (net) = the Trading-Only Sharpe (0% benchmark, net futures returns before cash
      interest); TOTAL_SHARPE = the same on total returns (plus credited interest);
      Volatility: trading returns; Max drawdown: total returns;
    - Costs: the year's trading costs as a fraction of capital (summed daily)."""
    d = daily.dropna(subset=['net_return'])
    total, cash = _total(d), _cash(d).fillna(0.0)
    out = []
    for y, part in d.groupby(d['Date'].dt.year):
        r = part['net_return'].to_numpy()
        t = total.loc[part.index].to_numpy()
        c = cash.loc[part.index].to_numpy()
        growth = np.concatenate([[1.0], np.cumprod(1.0 + t)[:-1]])   # AUM before each day / AUM at the start
        out.append({
            'Year': int(y), 'Days': len(r),
            'Net trading return': float((r * growth).sum()),
            'Interest earned': float((c * growth).sum()),
            'Total return': float(np.prod(1.0 + t) - 1.0),
            'Sharpe (net)': sharpe(r),
            TOTAL_SHARPE: sharpe(t),
            'Volatility': float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else np.nan,
            'Max drawdown': max_drawdown(t),
            'Turnover': turnover(inst_year, [y]),
            'Costs': float(part['cost_return'].sum()),
        })
    return pd.DataFrame(out)


def default_periods(daily: pd.DataFrame) -> list[tuple[str, int | None, int | None]]:
    """(label, first year, last year); None = open end."""
    first, last = int(daily['Date'].dt.year.min()), int(daily['Date'].dt.year.max())
    periods = [('Full history', None, None)]
    for a, b in [(first, 1999), (2000, 2019), (2020, last)]:
        if a <= b and a <= last and b >= first:
            periods.append((f'{max(a, first)}-{min(b, last)}', a, b))
    return periods


def period_rows(daily: pd.DataFrame, first_year: int | None, last_year: int | None) -> pd.Index:
    y = daily['Date'].dt.year
    m = daily['net_return'].notna()
    if first_year is not None:
        m &= y >= first_year
    if last_year is not None:
        m &= y <= last_year
    return daily.index[m]


# ---------------------------------------------------------------- stationary block bootstrap
def stationary_bootstrap_indices(n: int, size: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """size x n array of resampled day positions. Each resample walks through consecutive days
    (wrapping round at the end) and jumps to a new random day with probability 1/mean_block, so
    blocks have geometric lengths with mean mean_block."""
    jump = rng.random((size, n)) < 1.0 / mean_block
    jump[:, 0] = True
    starts = rng.integers(0, n, size=(size, n))
    pos = np.broadcast_to(np.arange(n), (size, n))
    last_jump = np.maximum.accumulate(np.where(jump, pos, 0), axis=1)
    return (np.take_along_axis(starts, last_jump, axis=1) + pos - last_jump) % n


def _stats(R: np.ndarray, periods_per_year: float, T: np.ndarray | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sharpe of each row of R (resamples x days), CAGR and max drawdown of each row of T (the
    same resampled days of the total returns; T = R when there is no cash interest)."""
    T = R if T is None else T
    sd = R.std(axis=1, ddof=1)
    sr = np.where(sd > 0, R.mean(axis=1) / np.where(sd > 0, sd, 1.0) * np.sqrt(TRADING_DAYS), np.nan)
    L = np.cumsum(np.log1p(T), axis=1)
    cagr = np.expm1(L[:, -1] * periods_per_year / T.shape[1])
    peak = np.maximum.accumulate(np.maximum(L, 0.0), axis=1)
    mdd = np.expm1((L - peak).min(axis=1))
    return sr, cagr, np.minimum(mdd, 0.0)


def bootstrap(r: np.ndarray, periods_per_year: float, n_boot: int = N_BOOT, mean_block: float = MEAN_BLOCK,
              seed: int = SEED, total: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Resampled Sharpe (of r), CAGR and max drawdown (of total, default r) of a daily series;
    total = the same days' returns including cash interest, resampled on the same days."""
    r = np.asarray(r, dtype=float)
    t = r if total is None else np.asarray(total, dtype=float)
    if len(t) != len(r):
        raise ValueError('total must be on the same days as r')
    rng = np.random.default_rng(seed)
    out = {'sharpe': [], 'cagr': [], 'max_dd': []}
    for done in range(0, n_boot, CHUNK):
        idx = stationary_bootstrap_indices(len(r), min(CHUNK, n_boot - done), mean_block, rng)
        s, c, m = _stats(r[idx], periods_per_year, None if total is None else t[idx])
        out['sharpe'].append(s), out['cagr'].append(c), out['max_dd'].append(m)
    return {k: np.concatenate(v) for k, v in out.items()}


def paired_sharpe_difference(r_a: np.ndarray, r_b: np.ndarray, n_boot: int = N_BOOT,
                             mean_block: float = MEAN_BLOCK, seed: int = SEED) -> np.ndarray:
    """Sharpe(A) - Sharpe(B) in each resample, the same resampled days for both (r_a and r_b must
    be on the same dates)."""
    a, b = np.asarray(r_a, dtype=float), np.asarray(r_b, dtype=float)
    if len(a) != len(b):
        raise ValueError('paired series must be on the same dates')
    rng = np.random.default_rng(seed)
    diffs = []
    for done in range(0, n_boot, CHUNK):
        idx = stationary_bootstrap_indices(len(a), min(CHUNK, n_boot - done), mean_block, rng)
        diffs.append(_stats(a[idx], 1.0)[0] - _stats(b[idx], 1.0)[0])
    return np.concatenate(diffs)


def interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(x, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(lo), float(hi)


def period_summary(daily: pd.DataFrame, inst_year: pd.DataFrame, periods=None, n_boot: int = N_BOOT,
                   mean_block: float = MEAN_BLOCK, seed: int = SEED) -> pd.DataFrame:
    """Observed metrics per period with 95% bootstrap intervals for Sharpe, CAGR and max drawdown.
    CAGR uses the calendar years the period spans, in both the observed value and the resamples.
    Sharpe and volatility: trading returns; CAGR and drawdown: including any cash interest."""
    rows = []
    total_all = _total(daily)
    for label, a, b in (periods or default_periods(daily)):
        idx = period_rows(daily, a, b)
        if len(idx) < 2 * mean_block:
            continue
        r = daily.loc[idx, 'net_return'].to_numpy()
        t = total_all.loc[idx].to_numpy()
        years = _years_spanned(daily, idx)
        ppy = len(r) / years
        boot = bootstrap(r, ppy, n_boot, mean_block, seed, total=t)
        yrs = sorted(daily.loc[idx, 'Date'].dt.year.unique())
        sr_lo, sr_hi = interval(boot['sharpe'])
        cg_lo, cg_hi = interval(boot['cagr'])
        dd_lo, dd_hi = interval(boot['max_dd'])
        br = return_breakdown(r, _cash(daily).loc[idx].to_numpy(), years)
        rows.append({
            'Period': label, 'From': daily.loc[idx[0], 'Date'].date(), 'To': daily.loc[idx[-1], 'Date'].date(),
            'Years': years,
            'Sharpe (net)': sharpe(r), 'Sharpe low': sr_lo, 'Sharpe high': sr_hi,
            TOTAL_SHARPE: br[TOTAL_SHARPE],
            'Net trading return (a year)': br['Net trading return (a year)'],
            'Interest earned (a year)': br['Interest earned (a year)'],
            'Total return (a year)': br['Total return (a year)'],
            'CAGR': float(np.prod(1.0 + t) ** (1.0 / years) - 1.0), 'CAGR low': cg_lo, 'CAGR high': cg_hi,
            'Max drawdown': max_drawdown(t), 'Max DD low': dd_lo, 'Max DD high': dd_hi,
            'Volatility': float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
            'Turnover': turnover(inst_year, yrs),
            'Costs (a year)': float(daily.loc[idx, 'cost_return'].mean() * TRADING_DAYS),
        })
    return pd.DataFrame(rows)


def paired_summary(daily_a: pd.DataFrame, daily_b: pd.DataFrame, periods=None, n_boot: int = N_BOOT,
                   mean_block: float = MEAN_BLOCK, seed: int = SEED) -> pd.DataFrame:
    """Sharpe(A) - Sharpe(B) per period on the dates both runs have a net return, with the 95%
    paired-bootstrap interval and the share of resamples in which A's Sharpe is higher."""
    a = daily_a.set_index('Date')['net_return']
    b = daily_b.set_index('Date')['net_return']
    both = pd.concat({'a': a, 'b': b}, axis=1, join='inner').dropna().reset_index()
    rows = []
    for label, y0, y1 in (periods or default_periods(both.rename(columns={'a': 'net_return'}))):
        y = both['Date'].dt.year
        m = pd.Series(True, index=both.index)
        if y0 is not None:
            m &= y >= y0
        if y1 is not None:
            m &= y <= y1
        part = both[m]
        if len(part) < 2 * mean_block:
            continue
        diffs = paired_sharpe_difference(part['a'].to_numpy(), part['b'].to_numpy(), n_boot, mean_block, seed)
        lo, hi = interval(diffs)
        sa, sb = sharpe(part['a']), sharpe(part['b'])
        rows.append({
            'Period': label, 'From': part['Date'].iloc[0].date(), 'To': part['Date'].iloc[-1].date(),
            'Days': len(part), 'Sharpe A': sa, 'Sharpe B': sb, 'A - B': sa - sb,
            'Low': lo, 'High': hi, 'Resamples with A higher': float(np.mean(diffs[np.isfinite(diffs)] > 0)),
            'Correlation': float(np.corrcoef(part['a'], part['b'])[0, 1]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- anchored walk-forward
def walk_forward(runs: dict[str, pd.DataFrame], min_years: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each calendar year, pick the run with the highest net Sharpe on all dates BEFORE that year
    (anchored: the window always starts at the first common date and grows by a year), then take
    that run's returns for the year. Starts once min_years full years of history exist.

    Returns (choices, daily): choices has one row per year with each run's Sharpe to date and the
    run chosen; daily has Date, net_return, cost_return, cash_return, total_return of the stitched
    result (chosen on the trading Sharpe). Switching between
    runs is free here (no trades are charged for moving from one run's positions to another's)."""
    labels = list(runs)
    net = pd.concat({k: v.set_index('Date')['net_return'] for k, v in runs.items()}, axis=1, join='inner').dropna()
    cost = pd.concat({k: v.set_index('Date')['cost_return'] for k, v in runs.items()}, axis=1).reindex(net.index)
    total = pd.concat({k: _total(v).set_axis(v['Date']) for k, v in runs.items()}, axis=1).reindex(net.index)
    cash = total - net
    years = net.index.year
    first_full = int(years.min()) + 1 if net.index.min() > pd.Timestamp(f'{years.min()}-01-15') else int(years.min())
    choices, picked = [], []
    for y in sorted(set(years)):
        if y < first_full + min_years:
            continue
        hist = net[years < y]
        sr = {k: sharpe(hist[k]) for k in labels}
        best = max(labels, key=lambda k: (-np.inf if not np.isfinite(sr[k]) else sr[k]))
        choices.append({'Year': int(y), 'Chosen': best, **{f'Sharpe to date: {k}': sr[k] for k in labels}})
        m = years == y
        picked.append(pd.DataFrame({'Date': net.index[m], 'net_return': net.loc[m, best].to_numpy(),
                                    'cost_return': cost.loc[m, best].to_numpy(),
                                    'cash_return': cash.loc[m, best].to_numpy(),
                                    'total_return': total.loc[m, best].to_numpy(), 'run': best}))
    cols = ['Date', 'net_return', 'cost_return', 'cash_return', 'total_return', 'run']
    if not picked:
        return pd.DataFrame(choices), pd.DataFrame(columns=cols)
    # First row: the last common date before the first chosen year, with no return (it starts the
    # period, as the first row of a run's daily table does).
    start = net.index[net.index < picked[0]['Date'].iloc[0]][-1]
    head = pd.DataFrame({'Date': [start], 'net_return': [np.nan], 'cost_return': [np.nan],
                         'cash_return': [np.nan], 'total_return': [np.nan], 'run': [None]})
    return pd.DataFrame(choices), pd.concat([head] + picked, ignore_index=True)


# ---------------------------------------------------------------- saved runs and sweep batches
# Weight-sweep layout (written by tools/weight_sweep.py):
#   <sweep_root>/published.json            {"batch": <batch folder name>, "published": time}
#   <sweep_root>/batches/<name>/batch.json  status: starting | running | published | failed
#   <sweep_root>/batches/<name>/<split>/    meta.json, log.txt, orders.csv, combinedForecast/
BATCH_FILE = 'batch.json'
PUBLISHED_FILE = 'published.json'


def read_json(path: str) -> dict | None:
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path: str, data: dict) -> None:
    """Write via a temporary file and one replace, so a reader never sees a half-written file."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)


def batch_folder_root(sweep_root: str) -> str:
    return os.path.join(sweep_root, 'batches')


def _pid_alive(pid) -> bool:
    try:
        import psutil
        return pid is not None and psutil.pid_exists(int(pid))
    except ImportError:
        return True  # can't tell; assume it's still running


def _split_metas(batch_dir: str) -> list[dict]:
    out = []
    for name in sorted(os.listdir(batch_dir)):
        m = read_json(os.path.join(batch_dir, name, 'meta.json'))
        if m is None:
            continue
        m['name'] = name
        m['folder'] = os.path.join(batch_dir, name)
        m['orders_path'] = os.path.join(batch_dir, name, 'orders.csv')
        out.append(m)
    return sorted(out, key=lambda m: -float(m.get('ewma_weight', 0)))


def batches(sweep_root: str) -> list[dict]:
    """Every sweep batch, newest first: batch.json plus 'name', 'folder', 'splits' (their meta.json)
    and 'published' (True for the one published.json names). A batch still marked running whose
    coordinating process has gone is reported with status 'stopped'."""
    root = batch_folder_root(sweep_root)
    if not os.path.isdir(root):
        return []
    current = (published_batch(sweep_root) or {}).get('batch')
    out = []
    for name in sorted(os.listdir(root), reverse=True):
        b = read_json(os.path.join(root, name, BATCH_FILE))
        if b is None:
            continue
        b['name'] = name
        b['folder'] = os.path.join(root, name)
        b['splits'] = _split_metas(b['folder'])
        b['published'] = name == current
        if b.get('status') == 'running' and not _pid_alive(b.get('coordinator_pid')):
            b['status'] = 'stopped'
        out.append(b)
    return out


def published_batch(sweep_root: str) -> dict | None:
    return read_json(os.path.join(sweep_root, PUBLISHED_FILE))


def list_runs(order_folder: str, sweep_root: str) -> list[dict]:
    """Saved runs: the Position Sizing page's orders_*.csv files (newest first), then the splits of
    the PUBLISHED sweep batch only (a batch still running, or one that failed, is never listed).
    Each: {'id', 'label', 'path', 'kind', 'meta'}."""
    runs = []
    if os.path.isdir(order_folder):
        for f in sorted(os.listdir(order_folder), reverse=True):
            if f.startswith('orders_') and f.endswith('.csv'):
                stamp = f[len('orders_'):-4]
                try:
                    when = pd.to_datetime(stamp, format='%Y%m%d_%H%M%S').strftime('%Y-%m-%d %H:%M')
                except ValueError:
                    when = stamp
                runs.append({'id': f'ps:{f}', 'label': f'Position Sizing run {when}',
                             'path': os.path.join(order_folder, f), 'kind': 'position_sizing', 'meta': {}})
    pub = published_batch(sweep_root)
    if pub:
        batch_dir = os.path.join(batch_folder_root(sweep_root), pub['batch'])
        if os.path.isdir(batch_dir):
            for m in _split_metas(batch_dir):
                if m.get('status') == 'done' and os.path.exists(m['orders_path']):
                    runs.append({'id': f"sweep:{pub['batch']}:{m['name']}",
                                 'label': f"Sweep {m['label']} (published {pub.get('published', '')[:16]})",
                                 'path': m['orders_path'], 'kind': 'sweep', 'meta': m})
    return runs


def sweep_name(ewma_weight: float) -> str:
    e = int(round(ewma_weight * 100))
    return f'ewma{e:02d}_carry{100 - e:02d}'


def sweep_label(ewma_weight: float) -> str:
    e = int(round(ewma_weight * 100))
    return f'EWMA {e} / carry {100 - e}'
