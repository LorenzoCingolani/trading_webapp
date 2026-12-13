"""Interest on the account's cash, credited daily in the Position Sizing simulation.

A futures fund posts only a small part of its capital as margin; the rest sits in T-bills or
interest-bearing cash, and that interest is part of every fund's reported return. Without it the
simulation's returns are excess returns (over cash), which understates what a fund would report
by roughly the T-bill rate (about 5% a year in 2023-24).

CASH_INTEREST chooses the rate (DATA/rates/us_tbill_rates.csv, built by
tools/update_tbill_rates.py):
- None:  no interest - the default (returns are net futures returns only);
- '3m':  US 3-month T-bill - the usual cash benchmark of managed-futures funds and indices
         (e.g. the ICE BofA US 3-Month Treasury Bill Index), and the closest match to what they hold;
- '1m':  US 1-month T-bill - the risk-free rate of the academic data sets (Fama-French / Ibbotson).

Interest on day t = AUM at the end of day t-1 x the rate published on day t-1 x calendar days from
t-1 to t / 365 (simple interest, compounded daily through AUM, weekends and holidays included).
It is applied to the whole AUM: the margin a broker holds also earns interest in practice.

It goes into AUM (so positions are sized on the account including interest, as in a real fund)
and into its own column, cash_interest; total_pnl_today stays the trading P&L only. So:
- excess (trading) return = total_pnl_today / previous AUM  -> Sharpe ratios;
- total return            = (total_pnl_today + cash_interest) / previous AUM = AUM change
                            -> returns, CAGR and drawdowns comparable with funds.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

CASH_INTEREST: str | None = None   # off by default; '3m' for the US 3-month T-bill
RATES_CSV = os.path.join('DATA', 'rates', 'us_tbill_rates.csv')
CHOICES = {None: 'No interest on cash (excess returns)', '3m': 'US 3-month T-bill', '1m': 'US 1-month T-bill'}
_COLUMN = {'3m': 'tbill_3m', '1m': 'tbill_1m'}


def label(choice: str | None) -> str:
    return CHOICES.get(choice, str(choice))


# Written to every row of an orders file (column cash_interest_basis) so each saved run says which
# cash assumption it was made with. Runs made before 2026-12-13 have no such column.
NONE_CODE = 'none'
OLD_RUN = 'none (run made before the cash-interest option)'


def basis_code(choice: str | None) -> str:
    return NONE_CODE if choice is None else str(choice)


def basis_label(code) -> str:
    """Label for an orders file's cash_interest_basis value (None/NaN = column missing)."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return 'No interest on cash - ' + OLD_RUN
    code = str(code)
    if code == NONE_CODE:
        return CHOICES[None]
    return CHOICES.get(code, code)


def load_rates(choice: str, path: str | None = None) -> pd.Series:
    """Annual rate as a decimal (0.05 = 5%), by business day."""
    if choice not in _COLUMN:
        raise ValueError(f'unknown cash rate {choice!r}; use one of {list(_COLUMN)} or None')
    path = path or RATES_CSV
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found - run tools/update_tbill_rates.py')
    df = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
    return df[_COLUMN[choice]].dropna() / 100.0


def daily_interest_factors(dates, choice: str | None, path: str | None = None) -> np.ndarray:
    """For each simulation date t: interest earned from date t-1 to date t per $1 of AUM at t-1
    (0 on the first date). Uses the last rate published on or before t-1, so nothing from the
    future. None -> all zeros."""
    dates = pd.DatetimeIndex(dates)
    out = np.zeros(len(dates))
    if choice is None or len(dates) < 2:
        return out
    rates = load_rates(choice, path)
    if dates[0] < rates.index[0] or dates[-2] > rates.index[-1] + pd.Timedelta(days=7):
        raise ValueError(f'T-bill rates cover {rates.index[0].date()} to {rates.index[-1].date()}, the '
                         f'simulation {dates[0].date()} to {dates[-1].date()} - run tools/update_tbill_rates.py')
    prev = dates[:-1]
    r = rates.reindex(rates.index.union(prev)).ffill().reindex(prev).to_numpy()
    days = (dates[1:] - prev).days.to_numpy()
    out[1:] = r * days / 365.0
    return out
