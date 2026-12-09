"""Point-in-time PDM and instrument weights (no look-ahead).

The old PDM (steps/p3_pdm.py::pdm_main) is ONE number from a correlation matrix over the whole
history (only the dates every instrument shares), applied to every day back to 1977, with fixed
1/N weights even for instruments that didn't exist yet. That uses future data, and before ~2000 it
left most of the weight on instruments with no data (realised vol 4.6% in the 1970s vs 20% target).

Here, for every week:
- active instruments = at least MIN_WEEKS weekly returns so far, and a return in the last
  STALE_WEEKS weeks (an instrument that stops trading drops out);
- weights = the base weights (input_main.csv) of the active instruments, rescaled to sum to 1;
- PDM = min(1 / sqrt(w' C w), cap) with C the expanding (all weeks up to and including this one)
  pairwise-complete correlation of weekly returns among the active instruments, negatives floored
  at zero - the same multiplier maths as everywhere else (steps/multiplier_utils.py).

A week's value is known at that Friday's close, so it applies from that day on (to_daily).
No Streamlit output, so it can be tested and run on its own.
"""
import numpy as np
import pandas as pd

from steps.multiplier_utils import diversification_multiplier
from steps.p2_validation import expanding_corr

PDM_UPPER_BOUND = 2
MIN_WEEKS = 26
STALE_WEEKS = 2


def active_weights(weekly: pd.DataFrame, base_weights, min_weeks: int = MIN_WEEKS,
                   stale_weeks: int = STALE_WEEKS) -> pd.DataFrame:
    """Weights by week (rows sum to 1 over the active instruments, 0 elsewhere)."""
    base = pd.Series(base_weights, dtype=float).reindex(weekly.columns).fillna(0.0)
    has = weekly.notna()
    enough = has.cumsum() >= min_weeks
    recent = has.astype(int).rolling(stale_weeks, min_periods=1).max().astype(bool)
    w = (enough & recent).astype(float).mul(base, axis=1)
    total = w.sum(axis=1)
    return w.div(total.where(total > 0), axis=0).fillna(0.0)


def point_in_time_pdm(weekly: pd.DataFrame, weights: pd.DataFrame,
                      cap: float = PDM_UPPER_BOUND) -> pd.DataFrame:
    """Columns PDM, PDM_uncapped, n_active by week. Weights from active_weights()."""
    cols = list(weekly.columns)
    corr = expanding_corr([weekly[c].to_numpy(dtype=float) for c in cols])
    w_all = weights[cols].to_numpy(dtype=float)
    rows = []
    last = None  # (active set, matrix) -> result, to skip recomputing an unchanged matrix
    for t in range(len(weekly)):
        idx = np.flatnonzero(w_all[t] > 0)
        if len(idx) == 0:
            rows.append((np.nan, np.nan, 0))
            continue
        if len(idx) == 1:
            rows.append((1.0, 1.0, 1))
            continue
        c = corr[t][np.ix_(idx, idx)].copy()
        off = ~np.eye(len(idx), dtype=bool)
        known = c[off][np.isfinite(c[off])]
        if known.size == 0:
            rows.append((1.0, 1.0, len(idx)))  # no correlation known yet: no diversification credit
            continue
        # A pair with no common weeks yet (rare: both active but never overlapping) gets the
        # average of the known pairs - neither 0 (too optimistic) nor 1.
        c[off & ~np.isfinite(c)] = known.mean()
        np.fill_diagonal(c, 1.0)
        key = (tuple(idx), c.tobytes(), w_all[t, idx].tobytes())
        if last is not None and last[0] == key:
            rows.append(last[1])
            continue
        res = diversification_multiplier(c, w_all[t, idx], cap)
        row = (res.multiplier, res.uncapped_multiplier, len(idx))
        last = (key, row)
        rows.append(row)
    return pd.DataFrame(rows, index=weekly.index, columns=['PDM', 'PDM_uncapped', 'n_active'])


def to_daily(weekly_frame, daily_index) -> pd.DataFrame:
    """Each week's value from its Friday's close onwards; NaN before the first week."""
    daily_index = pd.DatetimeIndex(daily_index)
    union = weekly_frame.index.union(daily_index)
    return weekly_frame.reindex(union).ffill().reindex(daily_index)


def daily_returns_from_inputs(csv_dictionary: dict, date_format: str = '%d/%m/%Y') -> pd.DataFrame:
    """Daily % returns (back-adjusted change / held-contract price, as in steps/p3_pdm.py) from
    the input files, by date x instrument. Doesn't modify the DataFrames passed in."""
    from steps.returns import current_price_of, pct_returns
    rets = {}
    for inst, df in csv_dictionary.items():
        d = df.reset_index() if 'Date' not in df.columns else df.copy()
        d['Date'] = pd.to_datetime(d['Date'], format=date_format, errors='coerce')
        d = d.dropna(subset=['Date']).set_index('Date').sort_index()
        px = pd.to_numeric(d['PX_CLOSE_1D'], errors='coerce')
        held = current_price_of(d)
        rets[inst] = pct_returns(px, px if held is None else held)
    return pd.concat(rets.values(), axis=1, keys=rets.keys()).sort_index()


PDM_HISTORY_CSV = 'PDM_history.csv'


def save_history(pdm_weekly: pd.DataFrame, weights_weekly: pd.DataFrame, folder: str) -> str:
    """Weekly PDM, uncapped PDM, number of active instruments and each instrument's weight."""
    import os
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, PDM_HISTORY_CSV)
    pdm_weekly.join(weights_weekly.add_prefix('w_')).rename_axis('Date').to_csv(path)
    return path


def pdm_and_weights(daily_returns: pd.DataFrame, base_weights, cap: float = PDM_UPPER_BOUND,
                    min_weeks: int = MIN_WEEKS, stale_weeks: int = STALE_WEEKS):
    """From daily % returns (DatetimeIndex x instruments): (weekly PDM frame, weekly weights)."""
    from steps.returns import weekly_returns
    weekly = weekly_returns(daily_returns)
    weights = active_weights(weekly, base_weights, min_weeks, stale_weeks)
    return point_in_time_pdm(weekly, weights, cap), weights
