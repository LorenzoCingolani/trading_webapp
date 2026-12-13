"""Build DATA/rates/us_tbill_rates.csv: the US T-bill rates used to credit interest on the
account's cash (steps/cash_interest.py).

One row per business day, annual yields in percent, investment (bond-equivalent) basis:
- tbill_3m: Federal Reserve H.15 3-month Treasury constant-maturity yield, daily, from
  1981-09-01. Before that: H.15 3-month Treasury bill secondary-market rate (monthly average,
  discount basis, from 1934) converted to the investment basis, y = 365 d / (360 - 91 d), and
  used for every day of its month.
- tbill_1m: H.15 1-month Treasury constant-maturity yield, daily, from 2001-07-31. Before that:
  the Fama-French one-month T-bill return (Ibbotson), monthly, from 1926, as an annual simple
  rate: monthly return x 365 / days in the month.

Fed days with no observation ("ND", holidays) carry the previous value forward.

Run:  python tools/update_tbill_rates.py            (downloads the three sources)
      python tools/update_tbill_rates.py --raw DIR  (uses h15_daily.csv, h15_monthly.csv, ff.zip
                                                     already in DIR)
The downloads are kept in DATA/rates/raw/ so the file can be rebuilt without the internet.
Note: the Fed says its preformatted H.15 packages go on 2027-03-31; after that the same series
are on FRED (DGS3MO, DGS1MO, TB3MS).
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'DATA', 'rates', 'us_tbill_rates.csv')
RAW = os.path.join(ROOT, 'DATA', 'rates', 'raw')
_H15 = ('https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&series={}&lastobs=&from=&to='
        '&filetype=csv&label=include&layout=seriescolumn&type=package')
SOURCES = {
    'h15_daily.csv': _H15.format('bf17364827e38702b42a58cf8eaa3f78'),     # Treasury constant maturities
    'h15_monthly.csv': _H15.format('d7e27b7b09a3a7feae95b9c61781fcd8'),   # monthly averages (bills)
    'ff.zip': 'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip',
}


def download(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for name, url in SOURCES.items():
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(os.path.join(folder, name), 'wb') as f:
            f.write(data)
        print(f'{name}: {len(data):,} bytes')


def _h15(path: str, codes: dict[str, str]) -> pd.DataFrame:
    """H.15 package CSV -> DataFrame indexed by period string, columns renamed by codes."""
    raw = pd.read_csv(path, skiprows=5, dtype=str)          # row 6 holds 'Time Period' + series codes
    raw = raw.rename(columns={'Time Period': 'period'}).set_index('period')
    out = pd.DataFrame(index=raw.index)
    for code, name in codes.items():
        out[name] = pd.to_numeric(raw[code], errors='coerce')   # 'ND' -> NaN
    return out


def discount_to_investment(d_pct: pd.Series, days: int = 91) -> pd.Series:
    """Bank-discount rate -> investment (bond-equivalent) yield, both in percent."""
    d = d_pct / 100.0
    return 100.0 * 365.0 * d / (360.0 - days * d)


def _ff_rf(path: str) -> pd.Series:
    """Fama-French monthly RF (percent per month), indexed by month-end date."""
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode('latin-1')
    rows = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 5 and len(parts[0]) == 6 and parts[0].isdigit():
            rows[parts[0]] = float(parts[4])
        elif rows and parts and parts[0] == '':   # the annual table starts after a blank first cell
            break
    s = pd.Series(rows)
    s.index = pd.to_datetime(s.index, format='%Y%m') + pd.offsets.MonthEnd(0)
    return s


def build(folder: str) -> pd.DataFrame:
    daily = _h15(os.path.join(folder, 'h15_daily.csv'), {'RIFLGFCM01_N.B': 'cmt_1m', 'RIFLGFCM03_N.B': 'cmt_3m'})
    daily.index = pd.to_datetime(daily.index)
    monthly = _h15(os.path.join(folder, 'h15_monthly.csv'), {'RIFSGFSM03_N.M': 'bill_3m_discount'})
    monthly.index = pd.to_datetime(monthly.index, format='%Y-%m') + pd.offsets.MonthEnd(0)
    rf = _ff_rf(os.path.join(folder, 'ff.zip'))

    start = pd.Timestamp('1960-01-01')
    end = max(daily.index.max(), monthly.index.max())
    days = pd.bdate_range(start, end)
    month_end = days + pd.offsets.MonthEnd(0)

    m3 = discount_to_investment(monthly['bill_3m_discount']).dropna()
    m3_daily = pd.Series(m3.reindex(month_end).to_numpy(), index=days)
    cmt3 = daily['cmt_3m'].dropna()
    tb3 = m3_daily.where(days < cmt3.index.min(), np.nan)
    tb3 = tb3.combine_first(cmt3.reindex(days).ffill().where(days >= cmt3.index.min()))

    rf_annual = rf * 365.0 / rf.index.days_in_month        # percent a year, simple
    rf_daily = pd.Series(rf_annual.reindex(month_end).to_numpy(), index=days)
    cmt1 = daily['cmt_1m'].dropna()
    tb1 = rf_daily.where(days < cmt1.index.min(), np.nan)
    tb1 = tb1.combine_first(cmt1.reindex(days).ffill().where(days >= cmt1.index.min()))

    out = pd.DataFrame({'tbill_3m': tb3, 'tbill_1m': tb1}).ffill()
    out.index.name = 'Date'
    return out.dropna(how='all').round(4)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', help='folder that already has h15_daily.csv, h15_monthly.csv and ff.zip')
    args = ap.parse_args(argv)
    folder = args.raw or RAW
    if not args.raw:
        download(folder)
    rates = build(folder)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rates.to_csv(OUT, date_format='%Y-%m-%d')
    print(f'wrote {OUT}: {rates.index.min().date()} to {rates.index.max().date()}, {len(rates):,} days')


if __name__ == '__main__':
    main(sys.argv[1:])
