"""Point-in-time cost filter and speed-combining multiplier for the EWMA rule (2026-12-09).

Before, strategies/ewma.py decided once, on the full history, (a) which speeds pass the cost
filter (full-history turnover against today's standard cost) and (b) the multiplier that combines
the passing speeds (one correlation matrix from the full history). Both used data after the date
being traded - a truncation test (data cut at end-2009) showed EWMA_combined forecasts up to 2009
differing from the full run. Here both use only data up to each date.

Cost filter (Carver: a speed is worth trading if its maximum payable cost, 0.13 / turnover, covers
its standard cost):
- turnover on each date: trades per year / (2 x average |position|) from the instrument's history
  up to that date (expanding) - at the last date it equals the old full-history figure;
- standard cost on each date: 2 x one-way cost / annualised ICV, where the ICV uses the average
  20-day price volatility over the past year (to that date);
- FIXED COST ASSUMPTION: the one-way cost in money (half the bid-ask spread x point value +
  execution + clearing) is the input file's current quote for every date - there are no
  historical quotes. Position Sizing charges trades the same fixed costs
  (steps/p5_framework_one_function.trade_costs). With a lower volatility in money terms in
  earlier years, the same cost is larger in Sharpe units, so fast speeds can fail then.
- decided once a year: at the last date of each year, with data to that date, applied through the
  next year (as Carver re-estimates yearly; avoids switching a speed on and off day by day).
  Before an instrument has COST_CHECK_MIN_DAYS of history every speed is eligible (no turnover
  estimate yet; the speeds themselves are a design choice).

Combining multiplier (FDM over the eligible speeds, equal weights):
- correlation of the speeds' forecast_pct_return (yesterday's forecast x today's return), which is
  known at today's close, over all observations up to that date (expanding);
- 1.0 until FDM_MIN_OBS common observations exist (no reliable estimate yet);
- NaN pairs (too little overlap) take the mean of the known pairs, as in the PDM.
No Streamlit, so it can be tested on its own.
"""
import numpy as np
import pandas as pd

from steps.multiplier_utils import diversification_multiplier

MAX_PAYABLE_SR = 0.13           # Carver: maximum cost a rule can pay, in Sharpe units x turnover
COST_CHECK_MIN_DAYS = 256       # history needed before the cost filter can judge a speed
COST_VOL_WINDOW = 256           # past-year average of the 20-day price volatility
FDM_MIN_OBS = 256               # common return observations before the multiplier is estimated
TRADING_DAYS = 256


def standard_cost_by_date(px: pd.Series, price_vol: pd.Series, point_value: float,
                          half_spread: float, commission: float, fallback: float) -> pd.Series:
    """Standard cost (Sharpe units) on each date. half_spread in price points, commission per
    contract in the instrument's currency (both fixed: current quotes). Without a spread, the
    fixed `fallback` (the input file's own Standard Cost) is used on every date."""
    if half_spread is None or not np.isfinite(half_spread) or not point_value:
        return pd.Series(float(fallback), index=px.index)
    one_way = half_spread * point_value + (commission if np.isfinite(commission) else 0.0)
    vol = pd.to_numeric(price_vol, errors='coerce').rolling(COST_VOL_WINDOW, min_periods=20).mean()
    icv_annual = vol * point_value * np.sqrt(TRADING_DAYS)
    return 2.0 * one_way / icv_annual.where(icv_annual > 0)


def expanding_turnover(trades_needed: pd.Series, current_pos: pd.Series) -> pd.Series:
    """Turnover up to each date: (sum |trades| / years so far) / (2 x average |position| so far).
    Same definition as strategies/ewma._calc_turnover, which is this series' last value."""
    n = np.arange(1, len(trades_needed) + 1)
    years = n / TRADING_DAYS
    trades_per_year = trades_needed.abs().fillna(0.0).cumsum().to_numpy() / years
    avg_abs_pos = current_pos.abs().expanding().mean().to_numpy()
    with np.errstate(invalid='ignore', divide='ignore'):
        t = trades_per_year / (2.0 * avg_abs_pos)
    t[~np.isfinite(t) | (avg_abs_pos == 0)] = np.nan
    return pd.Series(t, index=trades_needed.index)


def eligible_by_date(turnover: pd.Series, standard_cost: pd.Series, dates,
                     min_days: int = COST_CHECK_MIN_DAYS) -> pd.Series:
    """True where the speed may trade. Decided at each year's last date (needs min_days of
    history and a turnover estimate; otherwise eligible) and applied from the next date on."""
    d = pd.DatetimeIndex(dates)
    year = pd.Series(d.year, index=turnover.index)
    year_end = (year != year.shift(-1)).to_numpy()
    with np.errstate(invalid='ignore', divide='ignore'):
        max_payable = MAX_PAYABLE_SR / turnover.to_numpy()
    sc = standard_cost.to_numpy()
    judged = np.isfinite(max_payable) & np.isfinite(sc) & (np.arange(len(turnover)) >= min_days - 1)
    decision = np.where(judged, max_payable >= sc, True)
    at_year_end = pd.Series(np.where(year_end, decision.astype(float), np.nan), index=turnover.index)
    return at_year_end.shift(1).ffill().fillna(1.0).astype(bool)


def _fill_nan_pairs(c: np.ndarray) -> np.ndarray | None:
    """NaN off-diagonal pairs -> mean of the known pairs; None if no pair is known."""
    c = c.copy()
    off = ~np.eye(len(c), dtype=bool)
    known = c[off][np.isfinite(c[off])]
    if known.size == 0:
        return None
    c[off & ~np.isfinite(c)] = known.mean()
    np.fill_diagonal(c, 1.0)
    return c


def point_in_time_fdm(returns: np.ndarray, eligible: np.ndarray, cap: float,
                      min_obs: int = FDM_MIN_OBS) -> np.ndarray:
    """Multiplier on each date for the equally weighted eligible speeds. returns: (T, k) of each
    speed's forecast_pct_return; eligible: (T, k) bool."""
    from steps.p2_validation import expanding_corr  # local: p2 imports Streamlit pages' helpers
    T, k = returns.shape
    corr = expanding_corr([returns[:, j] for j in range(k)])
    finite = np.isfinite(returns)
    out = np.ones(T)
    counts = {}  # common observation count by date, once per set of eligible speeds
    for t in range(T):
        act = np.flatnonzero(eligible[t])
        if act.size <= 1:
            out[t] = 1.0
            continue
        key = tuple(act)
        if key not in counts:
            counts[key] = np.cumsum(finite[:, act].all(axis=1))
        if counts[key][t] < min_obs:
            out[t] = 1.0
            continue
        c = _fill_nan_pairs(corr[t][np.ix_(act, act)])
        if c is None:
            out[t] = 1.0
            continue
        out[t] = diversification_multiplier(pd.DataFrame(c), np.ones(act.size) / act.size, cap).multiplier
    return out


def combine_speeds(capped_forecasts: np.ndarray, eligible: np.ndarray, fdm: np.ndarray,
                   cap: float) -> tuple[np.ndarray, np.ndarray]:
    """(combined forecast, number of speeds used) on each date: fdm x the equal-weighted mean of
    the eligible speeds' forecasts, capped. NaN where no eligible speed has a forecast yet; 0 where
    forecasts exist but no speed is eligible (no EWMA view that day)."""
    use = eligible & np.isfinite(capped_forecasts)
    n = use.sum(axis=1)
    total = np.where(use, capped_forecasts, 0.0).sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
    any_forecast = np.isfinite(capped_forecasts).any(axis=1)
    no_eligible = any_forecast & ~(eligible & np.isfinite(capped_forecasts)).any(axis=1)
    combined = np.clip(fdm * mean, -cap, cap)
    combined = np.where(no_eligible, 0.0, combined)
    return combined, n
