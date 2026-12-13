import streamlit as st
import os
import re
import pandas as pd
import json
import numpy as np

from steps.multiplier_utils import diversification_multiplier
from steps.volatility import simple_price_volatility
from steps.pipeline_info import run_button, show_active_instruments, show_step_explanation, show_source_paths, show_generated_files, show_multiplier_correlation_audit
from steps.fx_utils import to_usd, DIRECT_QUOTE
from steps.returns import current_price_of, pct_returns, pct_returns_of, weekly_returns
from steps.pdm_dynamic import pdm_and_weights, to_daily
from steps.robustness import return_breakdown, TRADING_SHARPE, TOTAL_SHARPE
from steps.cash_interest import basis_label

TRADING_DAYS = 256
SHARPE_RESULTS_FILE = os.path.join('DATA', 'output_instruments', 'sharpe_results.json')
SHARPE_RESULTS_CSV_FILE = os.path.join('DATA', 'output_instruments', 'sharpe_results.csv')
SHARPE_RESULTS_XLSX_FILE = os.path.join('DATA', 'output_instruments', 'performance_metrics_instrument.xlsx')
NORMAL_TAIL_RATIO = 4.43  # 1st/30th and 99th/70th percentile ratios both equal this for a Gaussian
# Individual EWMA speed versions are excluded from weighting/blending below whenever a
# 'EWMA_combined' (FDM-blended) version exists for the same instrument - same fix as the
# Validation page's _EWMA_SPEED_RE, for the same reason (double-counting EWMA's contribution).
_EWMA_SPEED_RE = re.compile(r'^EWMA\d{3}$')


def _skew(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) < 3:
        return np.nan
    return float(r.skew())


def _tail_ratios(returns: pd.Series):
    """Rob Carver's fat-tail ratios, normalized so 1.0 = same as a Gaussian distribution."""
    r = returns.dropna()
    if len(r) < 50:
        return np.nan, np.nan
    p1, p30, p70, p99 = r.quantile([0.01, 0.30, 0.70, 0.99])
    lower_ratio = (p1 / p30) if p30 != 0 else np.nan
    upper_ratio = (p99 / p70) if p70 != 0 else np.nan
    relative_lower = (lower_ratio / NORMAL_TAIL_RATIO) if pd.notna(lower_ratio) else np.nan
    relative_upper = (upper_ratio / NORMAL_TAIL_RATIO) if pd.notna(upper_ratio) else np.nan
    return relative_lower, relative_upper


def _alpha_beta(strategy_returns: pd.Series, benchmark_returns: pd.Series, trading_days: int = TRADING_DAYS):
    """OLS of strategy_return = alpha + beta * benchmark_return; alpha annualized (x trading_days)."""
    aligned = pd.concat(
        [strategy_returns, benchmark_returns], axis=1, keys=['strategy', 'benchmark']
    ).dropna()
    if len(aligned) < 30:
        return np.nan, np.nan
    var_bench = aligned['benchmark'].var()
    if not var_bench or pd.isna(var_bench):
        return np.nan, np.nan
    beta = aligned['benchmark'].cov(aligned['strategy']) / var_bench
    alpha_daily = aligned['strategy'].mean() - beta * aligned['benchmark'].mean()
    return alpha_daily * trading_days, beta


def _annualized_return(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    r = returns.dropna()
    return float(r.mean() * trading_days) if not r.empty else np.nan


def _annualized_std(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    r = returns.dropna()
    return float(r.std() * np.sqrt(trading_days)) if len(r) >= 2 else np.nan


def _sortino(returns: pd.Series, trading_days: int = TRADING_DAYS, min_downside_obs: int = 20) -> float:
    r = returns.dropna()
    if len(r) < 3:
        return np.nan
    downside = r[r < 0]
    if len(downside) < min_downside_obs:
        # too few negative-day observations for downside std to be a reliable estimate,
        # rather than an artifact of a tiny sample (e.g. 2 bad days out of 582)
        return np.nan
    downside_std = downside.std()
    if pd.isna(downside_std) or downside_std == 0:
        return np.nan
    return float(r.mean() / downside_std * np.sqrt(trading_days))


def _equity_curve(returns: pd.Series) -> pd.Series:
    # clip at -0.999 so an extreme single-day capped-forecast swing can't send compounded
    # equity to zero/negative and break the drawdown math
    r = returns.fillna(0.0).clip(lower=-0.999)
    return (1.0 + r).cumprod()


def _average_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return np.nan
    equity = _equity_curve(returns)
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.mean())


def _max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return np.nan
    equity = _equity_curve(returns)
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def _worst_day(returns: pd.Series) -> float:
    r = returns.dropna()
    return float(r.min()) if not r.empty else np.nan


def _worst_month(returns: pd.Series, dates: pd.Series) -> float:
    r = returns.fillna(0.0).clip(lower=-0.999)
    parsed_dates = pd.to_datetime(dates, dayfirst=True, errors='coerce')
    valid = parsed_dates.notna()
    if not valid.any():
        return np.nan
    monthly = (1.0 + r[valid]).groupby(parsed_dates[valid].dt.to_period('M')).prod() - 1.0
    return float(monthly.min()) if not monthly.empty else np.nan


def _profit_factor(returns: pd.Series) -> float:
    r = returns.dropna()
    if r.empty:
        return np.nan
    gains = r[r > 0].sum()
    losses = -r[r < 0].sum()
    return float(gains / losses) if losses > 0 else np.nan


PORTFOLIO_EQUITY_CSV = os.path.join('DATA', 'output_instruments', 'portfolio_equity_curve.csv')


def _sharpe(returns: pd.Series) -> float:
    r = returns.dropna()
    return float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if len(r) > 1 and r.std() > 0 else np.nan


def portfolio_performance(order_df: pd.DataFrame) -> dict:
    """Whole-portfolio results from the Position Sizing simulation (framework_main's output: one
    row per day, indexed by date, with AUM, total_pnl_today = net P&L, total_pnl_carried_forward
    = P&L before trading costs, cash_interest = T-bill interest if the run had it on,
    cash_interest_basis = which rate). Daily return = P&L / previous day's AUM. Two Sharpe ratios,
    both with a 0% benchmark: Trading-Only (net futures returns before cash interest) and Total
    Return (plus credited T-bill interest). CAGR and drawdowns use the AUM.
    Net trading return + interest earned = total return (a year: sum / calendar years).
    Returns {'summary': dict, 'curve': DataFrame(Date, AUM, Drawdown), 'decades': DataFrame}."""
    dates = pd.to_datetime(pd.Series(order_df.index), errors='coerce')
    if 'Date' in order_df.columns and dates.isna().all():
        dates = pd.to_datetime(order_df['Date'], errors='coerce').reset_index(drop=True)
    aum = pd.to_numeric(order_df['AUM'], errors='coerce').reset_index(drop=True)
    prev_aum = aum.shift(1).replace(0.0, np.nan)
    net = pd.to_numeric(order_df['total_pnl_today'], errors='coerce').reset_index(drop=True) / prev_aum
    gross = pd.to_numeric(order_df['total_pnl_carried_forward'], errors='coerce').reset_index(drop=True) / prev_aum
    interest = (pd.to_numeric(order_df['cash_interest'], errors='coerce').fillna(0.0).reset_index(drop=True)
                if 'cash_interest' in order_df.columns else pd.Series(0.0, index=aum.index))
    basis = (order_df['cash_interest_basis'].dropna().astype(str)
             if 'cash_interest_basis' in order_df.columns else pd.Series(dtype=str))
    cash = interest / prev_aum
    drawdown = aum / aum.cummax() - 1.0

    curve = pd.DataFrame({'Date': dates, 'AUM': aum, 'Drawdown': drawdown, 'net_return': net,
                          'gross_return': gross, 'cash_return': cash,
                          'total_return': net + cash}).dropna(subset=['Date', 'AUM'])
    years = (curve['Date'].iloc[-1] - curve['Date'].iloc[0]).days / 365.25 if len(curve) > 1 else np.nan
    start, end = curve['AUM'].iloc[0], curve['AUM'].iloc[-1]
    summary = {
        'Start': curve['Date'].iloc[0].date(), 'End': curve['Date'].iloc[-1].date(), 'Years': years,
        'Sharpe (net)': _sharpe(curve['net_return']), 'Sharpe (gross)': _sharpe(curve['gross_return']),
        'CAGR': (end / start) ** (1.0 / years) - 1.0 if years and start > 0 and end > 0 else np.nan,
        'Volatility': curve['net_return'].std() * np.sqrt(TRADING_DAYS),
        'Max drawdown': curve['Drawdown'].min(), 'Start AUM': start, 'End AUM': end,
        'Has cash interest': bool(interest.abs().sum() > 0),
        'Cash assumption': basis_label(basis.iloc[0] if len(basis) else None),
        **return_breakdown(curve['net_return'], curve['cash_return'], years),
    }

    rows = []
    for decade, part in curve.groupby((curve['Date'].dt.year // 10) * 10):
        part_dd = part['AUM'] / part['AUM'].cummax() - 1.0
        # calendar years the decade's returns cover: from the day before its first return
        before = curve['Date'][curve['Date'] < part['Date'].iloc[0]]
        start_d = before.iloc[-1] if len(before) else part['Date'].iloc[0]
        br = return_breakdown(part['net_return'], part['cash_return'], (part['Date'].iloc[-1] - start_d).days / 365.25)
        rows.append({
            'Decade': f'{decade}s', 'From': part['Date'].iloc[0].date(), 'To': part['Date'].iloc[-1].date(),
            TRADING_SHARPE: _sharpe(part['net_return']), 'Sharpe (gross)': _sharpe(part['gross_return']),
            TOTAL_SHARPE: br[TOTAL_SHARPE],
            'Net trading return (a year)': br['Net trading return (a year)'],
            'Interest earned (a year)': br['Interest earned (a year)'],
            'Total return (a year)': br['Total return (a year)'],
            'Volatility': part['net_return'].std() * np.sqrt(TRADING_DAYS),
            'Max drawdown (within decade)': part_dd.min(),
        })
    return {'summary': summary, 'curve': curve, 'decades': pd.DataFrame(rows)}


def show_portfolio_performance(perf: dict) -> None:
    """Charts and tables for portfolio_performance()'s output."""
    import altair as alt

    st.subheader("Portfolio performance (all instruments, Position Sizing simulation)")
    s = perf['summary']
    st.caption(
        f"{s['Start']} to {s['End']} ({s['Years']:.1f} years). Daily return = that day's P&L / the "
        "previous day's AUM. Net = after the trading costs the simulation actually charged; gross = before."
    )
    st.caption(f"Cash assumption: **{s['Cash assumption']}**")
    cols = st.columns(5)
    cols[0].metric(TRADING_SHARPE, f"{s['Sharpe (net)']:.2f}",
                   help="Net futures returns (after trading costs) before cash interest, 0% benchmark: mean / "
                        f"standard deviation of daily returns x 16. Before trading costs: {s['Sharpe (gross)']:.2f}")
    cols[1].metric(TOTAL_SHARPE, f"{s[TOTAL_SHARPE]:.2f}",
                   help="Net futures returns plus the credited T-bill interest, 0% benchmark. Equal to the "
                        "Trading-Only Sharpe when the run earns no interest.")
    cols[2].metric("Net trading return (a year)", f"{s['Net trading return (a year)']:.1%}",
                   help="P&L after trading costs, sum of daily returns / calendar years")
    cols[3].metric("Interest earned (a year)", f"{s['Interest earned (a year)']:.1%}")
    cols[4].metric("Total return (a year)", f"{s['Total return (a year)']:.1%}",
                   help="Net trading return + interest earned")
    cols = st.columns(5)
    cols[0].metric("CAGR (total)", f"{s['CAGR']:.1%}", help="Compounded growth of AUM, interest included")
    cols[1].metric("Volatility", f"{s['Volatility']:.1%}", help="Of the daily trading returns")
    cols[2].metric("Max drawdown", f"{s['Max drawdown']:.1%}", help="Of AUM, interest included")
    cols[3].metric("End AUM", f"${s['End AUM'] / 1e6:,.0f}m", help=f"Start: ${s['Start AUM'] / 1e6:,.0f}m")

    curve = perf['curve']
    st.caption("Account value (AUM), log scale - equal vertical distances are equal % moves")
    st.altair_chart(
        alt.Chart(curve).mark_line().encode(
            x=alt.X('Date:T', title=None),
            y=alt.Y('AUM:Q', scale=alt.Scale(type='log'), title='AUM ($)', axis=alt.Axis(format='$~s')),
            tooltip=[alt.Tooltip('Date:T'), alt.Tooltip('AUM:Q', format='$,.0f')],
        ).properties(height=320),
        use_container_width=True,
    )
    st.caption("Drawdown: how far AUM is below its previous peak")
    st.altair_chart(
        alt.Chart(curve).mark_area(opacity=0.6, color='#c0392b').encode(
            x=alt.X('Date:T', title=None),
            y=alt.Y('Drawdown:Q', title='Drawdown', axis=alt.Axis(format='%')),
            tooltip=[alt.Tooltip('Date:T'), alt.Tooltip('Drawdown:Q', format='.1%')],
        ).properties(height=200),
        use_container_width=True,
    )
    st.caption("By decade")
    st.dataframe(
        perf['decades'].style.format({
            TRADING_SHARPE: '{:.2f}', 'Sharpe (gross)': '{:.2f}', TOTAL_SHARPE: '{:.2f}',
            'Net trading return (a year)': '{:.1%}', 'Interest earned (a year)': '{:.1%}',
            'Total return (a year)': '{:.1%}', 'Volatility': '{:.1%}', 'Max drawdown (within decade)': '{:.1%}',
        }),
        use_container_width=True, hide_index=True,
    )
    st.caption(f"{TRADING_SHARPE}: net futures returns (after trading costs) before cash interest. "
               f"{TOTAL_SHARPE}: net futures returns plus credited T-bill interest. Both are mean / standard "
               "deviation of daily returns x 16 with nothing subtracted. Net trading return + interest earned "
               "= total return.")
    st.caption(f"Daily curve saved to `{PORTFOLIO_EQUITY_CSV}`.")


def _portfolio_turnover_from_orders(order_df: pd.DataFrame, weights: dict) -> float:
    """Weighted average of each instrument's turnover in the real portfolio simulation (Carver's
    definition: |trades| per year / (2 x average |position|)), each from its first traded day.
    weights: {instrument name as in the order_df columns: weight}."""
    terms, total_w = 0.0, 0.0
    for inst, w in weights.items():
        pos_col, trade_col = f'{inst}_alpha_current_pos', f'{inst}_alpha_trades_needed'
        if pos_col not in order_df.columns or trade_col not in order_df.columns:
            continue
        pos = pd.to_numeric(order_df[pos_col], errors='coerce').fillna(0).to_numpy()
        trades = pd.to_numeric(order_df[trade_col], errors='coerce').fillna(0).to_numpy()
        live = np.flatnonzero((pos != 0) | (trades != 0))
        if len(live) == 0:
            continue
        pos, trades = pos[live[0]:], trades[live[0]:]
        avg_pos = np.abs(pos).mean()
        if avg_pos == 0:
            continue
        terms += w * (np.abs(trades).sum() / (len(trades) / TRADING_DAYS)) / (2.0 * avg_pos)
        total_w += w
    return terms / total_w if total_w else np.nan


def _available_weighted_sum(returns_df: pd.DataFrame, weights: dict) -> pd.Series:
    """Per day: sum of weight x return over the instruments with data that day, with those weights
    rescaled to the full weight total (Carver: instruments without data yet share out their
    weight). Equals the plain weighted sum on days every instrument has data; days with no data
    at all are dropped."""
    w = pd.Series(weights, dtype=float).reindex(returns_df.columns)
    available = returns_df.notna()
    w_available = available.mul(w, axis=1).sum(axis=1)
    weighted = returns_df.mul(w, axis=1).sum(axis=1, min_count=1)
    out = weighted * (w.sum() / w_available.replace(0.0, np.nan))
    return out.dropna()


def _net_sharpe(gross_sharpe: float, costs: float, turnover: float) -> float:
    """Carver's SR-units cost adjustment: Costs (SC) is a per-trade cost already expressed in
    Sharpe Ratio units, so multiplying by Turnover (trades/year) annualizes it into the same
    units as Sharpe itself - directly subtractable, no extra volatility scaling needed (unlike
    Cost %, which converts that same drag into %-return terms instead)."""
    if pd.isna(gross_sharpe) or pd.isna(costs) or pd.isna(turnover):
        return np.nan
    return float(gross_sharpe - (costs * turnover))


def _metrics_from_returns(returns: pd.Series, turnover: float, costs: float, dates: pd.Series,
                           benchmark_returns: pd.Series = None, is_dollar_based: bool = False) -> dict:
    """Every METRIC_ROWS value from a single daily-percentage-return series, given a
    precomputed turnover and cost - shared by the main per-strategy loop's logic and the
    combined-forecast (single instrument) rows below.

    is_dollar_based distinguishes two different things that both used to be labelled just
    "Mean Annual Return": a forecast/10 x % price return series (a normalized, notional
    return - reflects the shape/scale of the signal, not real cash P&L) vs. an actual
    position-based $ P&L / capital series (a real portfolio return, e.g. from
    _isolated_instrument_sim or framework_main). Only one of the two keys is populated per
    call; the other is left NaN so every row still has both METRIC_ROWS columns."""
    series = returns.dropna()
    sharpe = (series.mean() / series.std() * np.sqrt(TRADING_DAYS)) if (not series.empty and series.std() > 0) else np.nan
    skew = _skew(returns)
    lower_tail, upper_tail = _tail_ratios(returns)
    if benchmark_returns is not None:
        alpha, beta = _alpha_beta(returns, benchmark_returns)
    else:
        alpha, beta = np.nan, np.nan
    ann_vol = _annualized_std(returns)
    if pd.notna(costs) and pd.notna(turnover) and pd.notna(ann_vol):
        cost_pct = costs * turnover * ann_vol
    else:
        cost_pct = np.nan
    ann_return = _annualized_return(returns)
    net_sharpe = _net_sharpe(sharpe, costs, turnover)
    return {
        'Normalized Mean Annual Return': np.nan if is_dollar_based else ann_return,
        'Actual Portfolio Return': ann_return if is_dollar_based else np.nan,
        'Costs (SC)': costs,
        'Cost %': cost_pct,
        'Average Drawdown': _average_drawdown(returns),
        'Maximum Drawdown': _max_drawdown(returns),
        'Standard Deviation': ann_vol,
        'Worst Day': _worst_day(returns),
        'Worst Month': _worst_month(returns, dates) if dates is not None else np.nan,
        # $ P&L-based series go in the [$ P&L] rows, forecast-based ones in the plain rows
        'Sharpe Ratio (Gross)': np.nan if is_dollar_based else sharpe,
        'Sharpe Ratio (Net)': np.nan if is_dollar_based else net_sharpe,
        'Sharpe Ratio (Gross) [$ P&L]': sharpe if is_dollar_based else np.nan,
        'Sharpe Ratio (Net) [$ P&L]': net_sharpe if is_dollar_based else np.nan,
        'Sortino': _sortino(returns),
        'Profit Factor': _profit_factor(returns),
        'Turnover': turnover,
        'Skew': skew,
        'Lower Tail': lower_tail,
        'Upper Tail': upper_tail,
        'Alpha': alpha,
        'Beta': beta,
    }


def _isolated_instrument_sim(px: pd.Series, st_dev: pd.Series, forecast: pd.Series,
                              tick_value: float, tick_size: float, point_value: float,
                              exchange_rate: float, quote_convention: str = DIRECT_QUOTE,
                              aum: float = 10_000_000) -> dict:
    """Same position-sizing/turnover/carried-forward-P&L math as strategies/ewma.py's
    _calc_turnover() and steps/p5_framework_one_function.py (carried-forward P&L only, no
    execution-slippage guess - see the Forecast page P&L discussion), scoped to one
    instrument at weight=1/PDM=1/fixed-$10M vol target so Turnover stays on the same basis
    as every other row already on this page.

    aum is deliberately FIXED throughout (not compounded off realised P&L) - every row this
    feeds (Combined_dollar_pnl, the per-strategy _dollar_pnl columns) is a standalone
    signal-evaluation backtest, isolating "is this signal/instrument good" from compounding/
    money-management effects so different strategies and instruments stay comparable on a
    level footing. Compounding AUM belongs only in the real fund-level simulation -
    steps/p5_framework_one_function.py::framework_main() (feeds the PORTFOLIO row), which
    already does that."""
    one_pct_move = px * 0.01
    block_value = one_pct_move * point_value
    price_volatility = st_dev / px * 100  # not rounded - see steps/p5_framework_one_function.py
    icv = price_volatility * block_value
    ivv = to_usd(icv, exchange_rate, quote_convention)
    daily_cash_vol_tgt = aum * 0.2 / np.sqrt(TRADING_DAYS)
    volatility_scalar = daily_cash_vol_tgt / ivv.replace(0.0, np.nan)
    subsystem_pos = volatility_scalar * forecast / 10.0
    target_pos = subsystem_pos.round(0).fillna(0.0)
    current_pos = target_pos.shift()
    trades_needed = target_pos - current_pos

    avg_abs_pos = current_pos.abs().mean()
    years = len(px) / TRADING_DAYS
    if years <= 0 or pd.isna(avg_abs_pos) or avg_abs_pos == 0:
        turnover = np.nan
    else:
        turnover = (trades_needed.abs().sum() / years) / (2.0 * avg_abs_pos)

    # tick_value is in the instrument's own currency (e.g. EUR for RX1) - converted to the
    # portfolio's base currency (USD) here, same EXCHANGE_RATE conversion already applied to
    # ICV->IVV for sizing above.
    tick_value_base_ccy = to_usd(tick_value, exchange_rate, quote_convention)
    pnl_carried_forward = px.diff() * (tick_value_base_ccy / tick_size) * current_pos
    dollar_pct_return = pnl_carried_forward / aum

    return {
        'target_pos': target_pos,
        'current_pos': current_pos,
        'trades_needed': trades_needed,
        'turnover': turnover,
        'pnl_carried_forward': pnl_carried_forward,
        'dollar_pct_return': dollar_pct_return,
    }


METRIC_ROWS = [
    'Normalized Mean Annual Return', 'Actual Portfolio Return', 'Costs (SC)', 'Cost %',
    'Average Drawdown', 'Maximum Drawdown', 'Standard Deviation', 'Worst Day', 'Worst Month',
    'Sharpe Ratio (Gross)', 'Sharpe Ratio (Net)',
    # $ P&L versions, on the SAME row as the forecast-based ones above, for the per-strategy
    # rows that have both (e.g. 'CARRY', 'EWMA_combined') - avoids needing to match two
    # differently-named rows together to see forecast-based vs $-P&L-based Sharpe side by side.
    # Combined_forecast_based rows fill only the plain Sharpe columns, Combined_dollar_pnl rows
    # (instrument and PORTFOLIO) only these [$ P&L] ones.
    'Sharpe Ratio (Gross) [$ P&L]', 'Sharpe Ratio (Net) [$ P&L]',
    'Sortino', 'Profit Factor', 'Turnover',
    'Skew', 'Lower Tail', 'Upper Tail', 'Alpha', 'Beta',
]

def per_instrument_tables(sharpes_df: pd.DataFrame) -> dict:
    """{instrument: table with one row per metric and one column per version}, in the order the
    instruments/versions first appear (PORTFOLIO last, as in sharpes_df)."""
    tables = {}
    for inst in sharpes_df['Instrument'].drop_duplicates():
        rows = sharpes_df[sharpes_df['Instrument'] == inst]
        table = rows.set_index('Version')[[m for m in METRIC_ROWS if m in rows.columns]].T
        table.columns.name = None
        tables[inst] = table
    return tables


def save_sharpe_workbook(tables: dict, path: str = SHARPE_RESULTS_XLSX_FILE) -> str:
    """Excel file with one sheet per instrument (metrics down, versions across). Returns an error
    message instead of raising if the file is open in Excel."""
    from openpyxl.utils import get_column_letter
    fine_rows = {'Costs (SC)', 'Cost %'}  # too small to read at 2 decimals
    try:
        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            for inst, table in tables.items():
                sheet = str(inst)[:31]
                table.to_excel(writer, sheet_name=sheet)
                ws = writer.sheets[sheet]
                ws.column_dimensions['A'].width = 32
                for col in range(2, table.shape[1] + 2):
                    ws.column_dimensions[get_column_letter(col)].width = max(14, len(str(table.columns[col - 2])) + 2)
                for row in ws.iter_rows(min_row=2, min_col=2):
                    for cell in row:
                        cell.number_format = '0.0000' if ws.cell(cell.row, 1).value in fine_rows else '0.00'
                ws.freeze_panes = 'B2'
    except PermissionError:
        return f"Could not save {path} - it's open in Excel. Close it and run again."
    return ''


def calculate_sharpe_forecast_returns(csvs_dictionary):
    results = []
    for inst_version, df in csvs_dictionary.items():
        if 'forecast*returns' in df.columns:
            series = df['forecast*returns'].dropna()
            if not series.empty and series.std() > 0:
                sharpe = series.mean() / series.std() * np.sqrt(252)
                # Split inst_version into instrument and version
                if '_' in inst_version:
                    instrument, version = inst_version.split('_', 1)
                    if version == 'results':
                        continue  # Skip results version
                else:
                    instrument, version = inst_version, ''
                results.append({
                    'Instrument': instrument,
                    'Version': version,
                    'Sharpe Ratio': sharpe
                })
    return pd.DataFrame(results)

def run():
    st.title("Performance Metrics")
    run_button('sharpe', 'Performance Metrics', run_key="run_sharpe", rerun_key="rerun_sharpe")
    top_downloads = st.container()  # download buttons go here, under the run button, once results exist
    st.write("This page calculates the Sharpe ratio for the 'forecast*returns' column in each instrument's dataframe Each Strategy.")
    show_source_paths(["p_pages/sharpe_ratio_page.py :: run() (computed inline, no separate steps/ module)"])

    show_active_instruments()
    show_step_explanation(
        f"For each output file in `DATA/output_instruments/`, computes "
        f"`Sharpe = mean(forecast*returns) / std(forecast*returns) * sqrt({TRADING_DAYS})` "
        f"(annualized over {TRADING_DAYS} trading days/year). You can then set per-strategy-version "
        "weights per instrument to see a blended Sharpe ratio."
    )

    if st.session_state.sharpe_done:
        st.success("Performance Metrics already completed. Use Run Performance Metrics Again to rerun.")
        results = st.session_state.sharpe_results
        if os.path.exists(SHARPE_RESULTS_XLSX_FILE):
            with open(SHARPE_RESULTS_XLSX_FILE, 'rb') as fh:
                top_downloads.download_button("Download Excel (one sheet per instrument)", fh.read(),
                                              file_name='performance_metrics_instrument.xlsx',
                                              mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        if os.path.exists(SHARPE_RESULTS_CSV_FILE):
            with open(SHARPE_RESULTS_CSV_FILE, 'rb') as fh:
                top_downloads.download_button("Download Sharpe Ratios CSV", fh.read(),
                                              file_name='sharpe_ratios_forecast_returns.csv', mime='text/csv')
        if results:
            st.subheader("Sharpe ratios")
            done_df = pd.DataFrame(results.get("sharpes_df", []))
            if not done_df.empty:
                tables = per_instrument_tables(done_df)
                for tab, table in zip(st.tabs(list(tables)), tables.values()):
                    with tab:
                        st.table(table.style.format(precision=4, na_rep="No data"))
            if results.get("portfolio_perf") is not None:
                show_portfolio_performance(results["portfolio_perf"])
            st.write(f"Saved results to {SHARPE_RESULTS_XLSX_FILE} (one sheet per instrument) and {SHARPE_RESULTS_CSV_FILE}")
        show_generated_files([SHARPE_RESULTS_FILE, SHARPE_RESULTS_CSV_FILE, SHARPE_RESULTS_XLSX_FILE], heading="Generated files (Performance Metrics)")
        return

    if not st.session_state.sharpe_started:
        st.info("Press Run Performance Metrics to calculate ratios and compare strategy versions.")
        return

    input_folder = os.path.join('DATA', 'output_instruments')
    required_cols = {'Date', 'capped_forecast', 'forecast*returns'}
    csvs_dictionary = {}
    for file in os.listdir(input_folder):
        if not file.endswith('.csv'):
            continue
        path = os.path.join(input_folder, file)
        if not os.path.isfile(path):
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if not required_cols.issubset(df.columns):
            continue
        inst = file.split('_')[0]
        version = file.split('_')[-1].replace('.csv', '')
        if version == 'combined' and file.endswith('_EWMA_combined.csv'):
            version = 'EWMA_combined'  # 'combined' alone didn't say it's EWMA only (no carry)
        csvs_dictionary.setdefault(inst, {})[version] = df

    sharpes = []
    per_instrument_combined = {}  # populated below, used for the true multi-instrument PORTFOLIO rows
    for inst, versions in csvs_dictionary.items():
        # Resolved once per instrument (not per version) - inst here is truncated to the first
        # underscore-delimited token (e.g. 'AD1' from 'AD1_small_CARRY.csv'), but
        # control_output.csv/input_instruments/ use the full instrument code (e.g. 'AD1_small').
        control_path = os.path.join('DATA', 'output_instruments', 'control_output.csv')
        full_inst = None
        control_df = None
        control_row = pd.DataFrame()
        if os.path.exists(control_path):
            control_df = pd.read_csv(control_path)
            matches = control_df[control_df['INSTRUMENT'].astype(str) == inst]
            if matches.empty:
                matches = control_df[control_df['INSTRUMENT'].astype(str).str.startswith(inst + '_')]
            if not matches.empty:
                full_inst = matches['INSTRUMENT'].iloc[0]
                control_row = control_df[control_df['INSTRUMENT'] == full_inst]

        for version, df in versions.items():
            if version == "results":
                continue
            if 'forecast*returns' not in df.columns:
                continue
            # forecast*returns is now a genuine % price return in every strategy that has one
            # (EWMA, Carry, EWMA Norm, Carry Spans - capped_forecast * next day's realized %
            # price return). Still prefer forecast_pct_return when available: same convention,
            # just paired on the opposite row (yesterday's forecast x today's return instead of
            # today's forecast x tomorrow's return) and /10'd to match position-sizing scale.
            pct_series = df['forecast_pct_return'] if 'forecast_pct_return' in df.columns else df['forecast*returns']
            series = pct_series.dropna()
            if series.empty or series.std() == 0:
                continue
            sharpe = series.mean() / series.std() * np.sqrt(TRADING_DAYS)
            skew = _skew(pct_series)
            lower_tail, upper_tail = _tail_ratios(pct_series)
            # Instrument's own % return: back-adjusted change / held-contract price when the file
            # has current_price, plain pct_change otherwise (steps/returns.py)
            benchmark_returns = pct_returns_of(df) if 'PX_CLOSE_1D' in df.columns else None
            if benchmark_returns is not None:
                alpha, beta = _alpha_beta(pct_series, benchmark_returns)
            else:
                alpha, beta = np.nan, np.nan
            costs = float(df['standard_cost'].iloc[0]) if 'standard_cost' in df.columns and len(df) else np.nan
            turnover = float(df['turnover'].iloc[0]) if 'turnover' in df.columns and len(df) else np.nan
            # EWMA_combined (and other files without their own cost columns): the standard cost
            # is the instrument's, same value the per-speed files and the Combined rows use.
            # Turnover is filled in below from the standalone simulation of its capped_forecast.
            if pd.isna(costs) and not control_row.empty and 'STANDARD_COST' in control_row.columns:
                costs = float(control_row['STANDARD_COST'].iloc[0])
            ann_vol = _annualized_std(pct_series)
            if pd.notna(costs) and pd.notna(turnover) and pd.notna(ann_vol):
                sr_cost = costs * turnover
                cost_pct = sr_cost * ann_vol
            else:
                cost_pct = np.nan
            sharpes.append({
                'Instrument': inst,
                'Version': version,
                'Normalized Mean Annual Return': _annualized_return(pct_series),
                'Actual Portfolio Return': np.nan,
                'Costs (SC)': costs,
                'Cost %': cost_pct,
                'Average Drawdown': _average_drawdown(pct_series),
                'Maximum Drawdown': _max_drawdown(pct_series),
                'Standard Deviation': ann_vol,
                'Worst Day': _worst_day(pct_series),
                'Worst Month': _worst_month(pct_series, df['Date']) if 'Date' in df.columns else np.nan,
                'Sharpe Ratio (Gross)': sharpe,
                'Sharpe Ratio (Net)': _net_sharpe(sharpe, costs, turnover),
                'Sharpe Ratio (Gross) [$ P&L]': np.nan,
                'Sharpe Ratio (Net) [$ P&L]': np.nan,
                'Sortino': _sortino(pct_series),
                'Profit Factor': _profit_factor(pct_series),
                'Turnover': turnover,
                'Skew': skew,
                'Lower Tail': lower_tail,
                'Upper Tail': upper_tail,
                'Alpha': alpha,
                'Beta': beta,
            })

            # Standalone per-strategy real $ P&L: same instrument, same strategy, but its OWN
            # position-sized dollar P&L rather than the forecast-based/notional series above.
            # Merged onto the SAME row (not a separate one) so both bases' Gross/Net Sharpe are
            # visible together. Distinct from the Combined_dollar_pnl rows below, which blend
            # this strategy with others via the FDM-weighted FinalForecast.
            if 'capped_forecast' in df.columns and not control_row.empty:
                try:
                    tick_value = float(control_row['TICK_VALUE'].iloc[0])
                    tick_size = float(control_row['TICK_SIZE'].iloc[0])
                    point_value = float(control_row['POINT_VALUE'].iloc[0])
                    exchange_rate = float(control_row['EXCHANGE_RATE'].iloc[0])
                    quote_convention = (control_row['QUOTE_CONVENTION'].iloc[0]
                                        if 'QUOTE_CONVENTION' in control_row.columns else DIRECT_QUOTE)

                    # Where the strategy already saved its own position column (Carry's
                    # 'Current_pos', EWMA per-speed's 'current_pos'), reuse it directly instead of
                    # re-deriving sizing a second way. P&L comes from the back-adjusted
                    # PX_CLOSE_1D (not raw 'near'), so roll jumps aren't counted as profit or loss.
                    pos_col = 'Current_pos' if 'Current_pos' in df.columns else (
                        'current_pos' if 'current_pos' in df.columns else None)
                    price_col = 'PX_CLOSE_1D' if 'PX_CLOSE_1D' in df.columns else 'near'
                    px_own = pd.to_numeric(df[price_col], errors='coerce')

                    if pos_col is not None:
                        current_pos_own = pd.to_numeric(df[pos_col], errors='coerce')
                        # tick_value -> portfolio base currency (USD), same conversion as
                        # _isolated_instrument_sim and framework_main.
                        tick_value_usd = to_usd(tick_value, exchange_rate, quote_convention)
                        pnl_own = px_own.diff() * (tick_value_usd / tick_size) * current_pos_own
                        dollar_pct_return_own = pnl_own / 10_000_000  # same fixed AUM as _isolated_instrument_sim
                        turnover_own = float(df['turnover'].iloc[0]) if 'turnover' in df.columns and len(df) else np.nan
                    else:
                        # No pre-computed position (e.g. EWMA_combined, EWMA Norm, Carry Spans) -
                        # simulate weight=1/PDM=1/fixed-$10M sizing from scratch.
                        st_dev_own = simple_price_volatility(px_own)
                        sim_own = _isolated_instrument_sim(
                            px_own, st_dev_own, df['capped_forecast'], tick_value, tick_size, point_value,
                            exchange_rate, quote_convention
                        )
                        dollar_pct_return_own = sim_own['dollar_pct_return']
                        turnover_own = sim_own['turnover']

                    bench_own = pct_returns_of(df, fallback_col=price_col)
                    row_dollar = _metrics_from_returns(
                        dollar_pct_return_own, turnover_own, costs,
                        df['Date'] if 'Date' in df.columns else None, bench_own, is_dollar_based=True
                    )
                    sharpes[-1]['Actual Portfolio Return'] = row_dollar['Actual Portfolio Return']
                    sharpes[-1]['Sharpe Ratio (Gross) [$ P&L]'] = row_dollar['Sharpe Ratio (Gross) [$ P&L]']
                    sharpes[-1]['Sharpe Ratio (Net) [$ P&L]'] = row_dollar['Sharpe Ratio (Net) [$ P&L]']
                    # File had no turnover column: use the simulated one for the forecast-based
                    # row too, so its Net Sharpe, Cost % and Turnover aren't left empty.
                    if pd.isna(turnover) and pd.notna(turnover_own):
                        turnover = float(turnover_own)
                        sharpes[-1]['Turnover'] = turnover
                        sharpes[-1]['Sharpe Ratio (Net)'] = _net_sharpe(sharpe, costs, turnover)
                        if pd.notna(costs) and pd.notna(ann_vol):
                            sharpes[-1]['Cost %'] = costs * turnover * ann_vol
                except Exception as ex:
                    st.warning(f"Could not compute standalone $ P&L for {inst} {version}: {ex}")

        # Combined-forecast (single instrument) rows: Carry+EWMA blended via the Validation
        # page's FinalForecast, both on a forecast*returns basis and on a real $-P&L basis
        # (isolated single-instrument simulation, weight=1/PDM=1 - see the "single instrument
        # using combined forecast" level of the performance-measures discussion).
        # full_inst/control_df already resolved at the top of the instrument loop above.
        combined_path = os.path.join('DATA', 'combinedForecast', f'{full_inst}.csv') if full_inst else ''
        if full_inst and os.path.exists(combined_path) and versions:
            try:
                cf_df = pd.read_csv(combined_path)
                cf_df['Date'] = pd.to_datetime(cf_df['Date'], errors='coerce')

                any_df = next(iter(versions.values()))
                px_lookup = any_df[['Date', 'PX_CLOSE_1D']].copy()
                px_lookup['Date'] = pd.to_datetime(px_lookup['Date'], dayfirst=True, errors='coerce')

                input_path = os.path.join('DATA', 'input_instruments', f'{full_inst}.csv')
                raw_df = pd.read_csv(input_path)
                raw_df['Date'] = pd.to_datetime(raw_df['Date'], dayfirst=True, errors='coerce')
                # Price volatility for sizing is calculated in code from the full price history
                # (std of the last 20 daily price changes) - the input file's st_dev is not read.
                raw_df['st_dev'] = simple_price_volatility(raw_df['PX_CLOSE_1D'])

                held = current_price_of(raw_df)
                if held is not None:
                    raw_df['held_price'] = held
                raw_cols = ['Date', 'st_dev'] + (['held_price'] if held is not None else [])
                merged = cf_df.merge(px_lookup, on='Date', how='inner') \
                              .merge(raw_df[raw_cols], on='Date', how='left') \
                              .sort_values('Date').reset_index(drop=True)

                control_row = control_df[control_df['INSTRUMENT'] == full_inst]

                if not control_row.empty and not merged.empty:
                    tick_value = float(control_row['TICK_VALUE'].iloc[0])
                    tick_size = float(control_row['TICK_SIZE'].iloc[0])
                    point_value = float(control_row['POINT_VALUE'].iloc[0])
                    exchange_rate = float(control_row['EXCHANGE_RATE'].iloc[0])
                    quote_convention = (control_row['QUOTE_CONVENTION'].iloc[0]
                                        if 'QUOTE_CONVENTION' in control_row.columns else DIRECT_QUOTE)
                    combined_costs = float(control_row['STANDARD_COST'].iloc[0])

                    px = merged['PX_CLOSE_1D'].astype(float)
                    st_dev_series = merged['st_dev'].astype(float)
                    final_forecast = merged['FinalForecast'].astype(float)
                    benchmark_returns = pct_returns(px, merged['held_price'] if 'held_price' in merged.columns else None)

                    sim = _isolated_instrument_sim(
                        px, st_dev_series, final_forecast, tick_value, tick_size, point_value,
                        exchange_rate, quote_convention
                    )

                    # Same consistently-defined convention as strategies/carry.py's and
                    # strategies/ewma.py's forecast_pct_return columns: yesterday's forecast
                    # (shift(1), no look-ahead) x today's realized % return, divided by 10 to
                    # match the position-sizing convention (subsystem_pos = vol_scalar *
                    # capped_forecast / 10, "forecast of 10" = 1x normal position) - see
                    # strategies/carry.py for the full reasoning. Keeps this series on the same
                    # truthful scale as the per-instrument forecast_pct_return rows it's compared
                    # against; Sharpe/Sortino are unaffected either way (scale-invariant).
                    combined_forecast_returns = (final_forecast.shift(1) / 10) * benchmark_returns
                    row_a = _metrics_from_returns(
                        combined_forecast_returns, sim['turnover'], combined_costs, merged['Date'], benchmark_returns,
                        is_dollar_based=False
                    )
                    row_a['Instrument'] = inst
                    row_a['Version'] = 'Combined_forecast_based'
                    sharpes.append(row_a)

                    row_b = _metrics_from_returns(
                        sim['dollar_pct_return'], sim['turnover'], combined_costs, merged['Date'], benchmark_returns,
                        is_dollar_based=True
                    )
                    row_b['Instrument'] = inst
                    row_b['Version'] = 'Combined_dollar_pnl'
                    sharpes.append(row_b)

                    weight_col = 'INSTRUMENT_WEIGHTS'
                    per_instrument_combined[inst] = {
                        'full_inst': full_inst,
                        'combined_forecast_returns': pd.Series(
                            combined_forecast_returns.values, index=pd.to_datetime(merged['Date'])
                        ),
                        'turnover': sim['turnover'],
                        'costs': combined_costs,
                        'weight': float(control_row[weight_col].iloc[0]) if weight_col in control_row.columns else np.nan,
                    }
            except Exception as ex:
                st.warning(f"Could not compute combined-forecast metrics for {inst}: {ex}")

    # --- True multi-instrument "overall portfolio" rows, same Version names as the single-
    # instrument rows above (Instrument='PORTFOLIO' instead of 'AD1'/'RX1'):
    # - Combined_forecast_based: weight x PDM blend of each instrument's combined_forecast_returns
    # - Combined_dollar_pnl: reuses the Forecast page's own framework_main() (same validated
    #   simulation, not a reimplementation) for the real multi-instrument $ AUM curve
    # These are two independent series, NOT one derived from the other - "gross vs net" on this
    # page refers only to the Sharpe Ratio (Gross)/(Net) columns, computed separately for each. ---
    portfolio_perf = None
    valid_portfolio_insts = {
        k: v for k, v in per_instrument_combined.items()
        if pd.notna(v['weight']) and v['weight'] > 0
    }
    if len(valid_portfolio_insts) >= 1:
        try:
            weights_map = {k: v['weight'] for k, v in valid_portfolio_insts.items()}

            # PDM: same formula as steps/p3_pdm.py::pdm_main(), computed inline here to avoid
            # that function's heavy Streamlit UI output cluttering this page.
            px_pct_map = {}
            for inst_key, d in valid_portfolio_insts.items():
                raw_df = pd.read_csv(os.path.join('DATA', 'input_instruments', f"{d['full_inst']}.csv"))
                raw_df['Date'] = pd.to_datetime(raw_df['Date'], dayfirst=True, errors='coerce')
                px_pct_map[inst_key] = pct_returns_of(raw_df).set_axis(raw_df['Date'])
            px_pct_all = pd.concat(px_pct_map.values(), axis=1, keys=px_pct_map.keys())
            px_pct_all = px_pct_all[px_pct_all.index.notna()]
            # Correlations (PDM) need the dates every instrument shares; the return series below
            # do not - see _available_weighted_sum.
            px_pct_df = px_pct_all.dropna()
            w_vec = np.array([weights_map[k] for k in px_pct_df.columns])
            PDM_UPPER_BOUND = 2
            # Negative off-diagonal correlations are floored at zero for the multiplier only;
            # the raw matrix is what's shown alongside it in the details expander below.
            # Weekly correlations, same as steps/p3_pdm.py (daily ones are too low across time zones)
            weekly_corr = weekly_returns(px_pct_df).dropna().corr()
            pdm_result = diversification_multiplier(weekly_corr, w_vec, PDM_UPPER_BOUND)  # full-history, reference only
            # What the portfolio rows use: the point-in-time PDM and weights, same as Position
            # Sizing (steps/pdm_dynamic.py) - each week only data up to that week, over the
            # instruments trading then, weights rescaled over them.
            pdm_weekly, weights_weekly = pdm_and_weights(px_pct_all.sort_index(), weights_map)
            pdm_value = float(pdm_weekly['PDM'].dropna().iloc[-1])

            # Alpha/Beta benchmark: simply holding every instrument with the same instrument
            # weights (weighted average daily % return) - the portfolio version of the
            # instrument rows' benchmark (holding that one instrument).
            portfolio_benchmark = _available_weighted_sum(px_pct_all, weights_map) / sum(weights_map.values())

            # Gross: weight x PDM applied to each instrument's combined_forecast_returns,
            # summed across instruments - same combination structure as real position sizing
            # (weight x PDM), just on the scale-free forecast-return series. Full history: each day
            # uses the instruments that have data, weights rescaled to the same total (this used
            # to keep only days where every instrument had data - from 2019 with MNQ).
            forecast_returns_df = pd.concat(
                [d['combined_forecast_returns'] for d in valid_portfolio_insts.values()],
                axis=1, keys=list(valid_portfolio_insts.keys())
            )
            forecast_returns_df = forecast_returns_df.sort_index()
            w_daily = to_daily(weights_weekly, forecast_returns_df.index) \
                .reindex(columns=forecast_returns_df.columns).fillna(0.0)
            pdm_daily = to_daily(pdm_weekly[['PDM']], forecast_returns_df.index)['PDM']
            # A holiday (no return) adds nothing that day; days before any instrument is active are NaN
            portfolio_gross_returns = ((forecast_returns_df * w_daily).sum(axis=1, min_count=1) * pdm_daily).dropna()

            total_w = sum(weights_map.values())
            portfolio_turnover = sum(
                weights_map[k] * d['turnover'] for k, d in valid_portfolio_insts.items() if pd.notna(d['turnover'])
            ) / total_w
            # SC_effective = sum(w_i * T_i * SC_i) / sum(w_i * T_i) - turnover-weighted, not just
            # weight-weighted, per the worked example (Section 10): an instrument that trades
            # more (higher turnover) should count for more in the blended standard cost, since
            # its cost drag actually matters more to the portfolio.
            wt_sc_terms = [
                weights_map[k] * d['turnover'] * d['costs']
                for k, d in valid_portfolio_insts.items() if pd.notna(d['turnover']) and pd.notna(d['costs'])
            ]
            wt_terms = [
                weights_map[k] * d['turnover']
                for k, d in valid_portfolio_insts.items() if pd.notna(d['turnover']) and pd.notna(d['costs'])
            ]
            portfolio_costs = sum(wt_sc_terms) / sum(wt_terms) if sum(wt_terms) else np.nan

            row_gross = _metrics_from_returns(
                portfolio_gross_returns, portfolio_turnover, portfolio_costs,
                portfolio_gross_returns.index.to_series(), portfolio_benchmark, is_dollar_based=False
            )
            # Net: Carver's SC x Turnover per instrument, at portfolio level. Each instrument's yearly
            # cost in return terms (SC_i x T_i x its own volatility) is weighted and scaled by the
            # PDM, exactly like its returns above, and taken off the daily returns before the
            # Sharpe is calculated. (Gross - SC x T on the portfolio Sharpe missed the PDM and
            # used the portfolio's volatility instead of each instrument's.)
            cost_daily = {}
            for k, d in valid_portfolio_insts.items():
                ret_k = d['combined_forecast_returns']
                sc_t = d['costs'] * d['turnover'] if pd.notna(d['costs']) and pd.notna(d['turnover']) else 0.0
                vol_k = ret_k.std() * np.sqrt(TRADING_DAYS)
                cost_daily[k] = (ret_k.notna() * (sc_t * vol_k / TRADING_DAYS)).where(ret_k.notna())
            cost_df = pd.concat(cost_daily.values(), axis=1, keys=list(cost_daily.keys()))
            cost_df = cost_df.reindex(forecast_returns_df.index)
            portfolio_cost_returns = ((cost_df * w_daily).sum(axis=1) * pdm_daily) \
                .reindex(portfolio_gross_returns.index).fillna(0.0)
            row_gross['Sharpe Ratio (Net)'] = _sharpe(portfolio_gross_returns - portfolio_cost_returns)
            row_gross['Cost %'] = float(portfolio_cost_returns.mean() * TRADING_DAYS)
            row_gross['Instrument'] = 'PORTFOLIO'
            # Same version name as the single-instrument rows above (Combined_forecast_based),
            # not 'Gross_...' - this is an independent series, not "Net_dollar_pnl minus costs".
            # 'Gross'/'Net' on this page means only the Sharpe Ratio (Gross)/(Net) columns.
            row_gross['Version'] = 'Combined_forecast_based'
            sharpes.append(row_gross)

            # Net: the real multi-instrument $ simulation (steps/p5_framework_one_function.py,
            # already validated) run with the actual weights and this same PDM - the true
            # portfolio equity curve, not a reimplementation.
            from steps.p5_framework_one_function import framework_main
            control_rows = control_df[control_df['INSTRUMENT'].isin([d['full_inst'] for d in valid_portfolio_insts.values()])]
            fm_dict = {row['INSTRUMENT']: row.to_dict() for _, row in control_rows.iterrows()}
            raw_csvs_dictionary = {
                d['full_inst']: pd.read_csv(os.path.join('DATA', 'input_instruments', f"{d['full_inst']}.csv"))
                for d in valid_portfolio_insts.values()
            }
            with st.expander("Overall Portfolio $ simulation details (PDM, AUM)", expanded=False):
                st.write(f"Point-in-time PDM, latest week: {pdm_value:.4f} (changes week by week - "
                         f"full-history reference: {pdm_result.multiplier:.4f})")
                show_multiplier_correlation_audit(pdm_result, title="PDM (full history, reference)")
                full_names = {k: d['full_inst'] for k, d in valid_portfolio_insts.items()}
                order_df = framework_main(
                    fm_dict, os.path.join('DATA', 'combinedForecast'), raw_csvs_dictionary,
                    pdm_weekly['PDM'], '%d/%m/%Y', 10_000_000, is_markov=False,
                    instrument_weights=weights_weekly.rename(columns=full_names)
                )
                st.dataframe(order_df[['AUM', 'total_pnl_today']])

            # Gross (before trading costs) from total_pnl_carried_forward; Net below from
            # total_pnl_today (after the costs the simulation charged).
            dollar_pct_returns = order_df['total_pnl_carried_forward'] / order_df['AUM'].shift(1)
            row_net = _metrics_from_returns(
                dollar_pct_returns, portfolio_turnover, portfolio_costs,
                order_df.index.to_series(), portfolio_benchmark, is_dollar_based=True
            )
            # Net, Cost % and Turnover from the simulation itself: the trading costs it actually
            # charged (total_pnl_today = P&L after costs) and the turnover of its real positions.
            # Gross - SC x Turnover underestimated the costs here (0.013 vs 0.064 Sharpe on the
            # 2026-12-03 run): it leaves out the PDM, that a fixed $ cost per contract was larger
            # relative to risk when contracts were worth less, and that the portfolio's realised
            # volatility is below what the PDM assumes.
            prev_aum = order_df['AUM'].shift(1)
            net_pct_returns = order_df['total_pnl_today'] / prev_aum
            row_net['Sharpe Ratio (Net) [$ P&L]'] = _sharpe(net_pct_returns)
            row_net['Cost %'] = float(-(order_df['total_pnl_intraday_trades'] / prev_aum).mean() * TRADING_DAYS)
            row_net['Turnover'] = _portfolio_turnover_from_orders(
                order_df, {d['full_inst']: weights_map[k] for k, d in valid_portfolio_insts.items()}
            )
            row_net['Instrument'] = 'PORTFOLIO'
            row_net['Version'] = 'Combined_dollar_pnl'
            sharpes.append(row_net)

            portfolio_perf = portfolio_performance(order_df)
            portfolio_perf['curve'].to_csv(PORTFOLIO_EQUITY_CSV, index=False)
        except Exception as ex:
            st.warning(f"Could not compute overall portfolio metrics: {ex}")

    sharpes_df = pd.DataFrame(sharpes)

    st.subheader("Performance Metrics by Strategy")
    with st.expander("What each metric means", expanded=False):
        st.markdown(
            "Every metric below is computed from `forecast_pct_return` - a consistently-defined "
            "percentage-return series saved by every strategy (Carry and EWMA alike): "
            "`(yesterday's capped_forecast / 10) x today's realized % price return`, no "
            "look-ahead. The /10 matches the position-sizing convention (subsystem_pos = "
            "vol_scalar x capped_forecast / 10 - 'forecast of 10' = 1x normal position), so "
            "Mean Annual Return/Std Dev/Drawdowns/Worst Day-Month reflect what a realistically-"
            "sized position would actually earn, not a fictitious ~10x-overlevered version of "
            "the strategy. Correlation/FDM/Sharpe/Sortino are scale-invariant, so the /10 makes "
            "no difference to those - it only affects the absolute-scale metrics below. "
            "`forecast*returns` is a genuine % price return in every strategy (capped_forecast x "
            "next day's realized % price return) - `forecast_pct_return` is preferred for these "
            "ratio/statistics metrics anyway, since it's /10'd to match position-sizing scale and "
            "paired on a shift(1)-forecast/no-look-ahead basis rather than shift(-1) on the return. "
            "Note: Carry's `net_exp_ret`/`pct_net_exp_ret` columns (the curve-implied carry yield "
            "itself, shown in the Returns Time Series section) are a different, separate thing - "
            "smooth and highly autocorrelated (~0.9 day-to-day), unsuitable for any ratio/statistics "
            "calculation. Neither `forecast*returns` nor `forecast_pct_return` is built from them.\n\n"
            "- **Normalized Mean Annual Return** - average daily `forecast_pct_return` × 256 trading "
            "days: a notional return built from the (forecast/10 x % price return) signal series, "
            "not real cash P&L. Populated on the forecast-based rows (single EWMA speed, Carry "
            "standalone, `Combined_forecast_based`) - blank on dollar-based rows.\n"
            "- **Actual Portfolio Return** - average daily $ P&L / capital × 256 trading days: the "
            "real return a position-based simulation would have produced (`_isolated_instrument_sim` "
            "or the full multi-instrument `framework_main` run). Populated only on `Combined_dollar_pnl` "
            "rows - blank on forecast-based rows.\n"
            "- **Costs (SC)** - Carver's standardised cost: the instrument's per-trade trading cost, "
            "expressed directly in Sharpe Ratio units (blank if that strategy doesn't save this).\n"
            "- **Cost %** - that cost converted into annualized percentage-return terms: "
            "`(Costs (SC) × Turnover) × Standard Deviation`. Since Sharpe = return / vol, multiplying "
            "the SR-unit cost by turnover (cost drag per year) and then by volatility converts it back "
            "into \"how many percentage points of annual return this strategy loses to trading costs\" - "
            "comparable across instruments regardless of their volatility.\n"
            "- **Average Drawdown** - mean depth of the underwater curve on a compounded equity "
            "curve built from daily % P&L (`equity / running-peak equity - 1`), across the whole "
            "history.\n"
            "- **Maximum Drawdown** - the single worst peak-to-trough decline on that same "
            "compounded equity curve.\n"
            "- **Standard Deviation** - annualized volatility of daily % P&L.\n"
            "- **Worst Day** - the single worst daily % P&L observation.\n"
            "- **Worst Month** - daily % P&L compounded within each calendar month, then the worst "
            "month across the whole history.\n"
            "- **Sharpe Ratio (Gross)** - `mean / std * sqrt(256)` of the daily percentage return "
            "(see note above) - no trading cost deducted.\n"
            "- **Sharpe Ratio (Net)** - Gross minus `Costs (SC) x Turnover`. Costs (SC) is already "
            "expressed in Sharpe Ratio units per trade, so multiplying by Turnover (trades/year) "
            "annualizes it into the same units as Sharpe itself - directly subtractable, unlike "
            "Cost % which converts that same drag into %-return terms instead. "
            "PORTFOLIO rows are different: on Combined_dollar_pnl, Net [$ P&L], Cost % and Turnover "
            "come straight from the Position Sizing simulation (the costs it actually charged, the "
            "turnover of its real positions); on Combined_forecast_based, each instrument's "
            "SC x Turnover x its own volatility is weighted and multiplied by the PDM like its "
            "returns, and taken off the daily returns.\n"
            "- **Sortino** - like Sharpe, but only penalizes downside volatility (negative-day std). "
            "Blank if there are fewer than 20 negative-return days - too small a sample for the "
            "downside std to be a reliable estimate rather than a fluke of 1-2 unlucky days.\n"
            "- **Profit Factor** - sum of gains on winning days divided by the sum of losses on "
            "losing days. Above 1 means gains outweigh losses; below 1 means the reverse.\n"
            "- **Turnover** - annualized position turnover (blank if that strategy doesn't save this).\n"
            "- **Skew** - shape of the return distribution. Positive skew (many small losses, "
            "occasional big wins) is often desirable for convex/crisis-alpha strategies.\n"
            "- **Lower Tail** - Rob Carver's fat-tail ratio: (1st percentile / 30th percentile of "
            f"returns) / {NORMAL_TAIL_RATIO}, where {NORMAL_TAIL_RATIO} is what a Gaussian distribution "
            "gives. Below 1 = thinner (safer) left tail than normal; above 1 = fatter/more extreme "
            "crash risk than normal - lower is better.\n"
            "- **Upper Tail** - same idea at the top: (99th percentile / 70th percentile) / "
            f"{NORMAL_TAIL_RATIO}. Above 1 = fatter upside tail than normal, which can be useful "
            "(e.g. trend-following convexity) - higher can be desirable.\n"
            "- **Alpha** - daily alpha × 256 trading days, from regressing `forecast*returns` "
            "on the instrument's own buy-and-hold return (`strategy_return = alpha + beta × "
            "benchmark_return`). Positive alpha means the strategy added value beyond just holding "
            "the instrument. On PORTFOLIO rows the benchmark is holding all the instruments with "
            "the same instrument weights (weighted average daily % return).\n"
            "- **Beta** - slope of that same regression: how much the strategy's daily returns move "
            "with simply holding the instrument. Near 0 = little relationship (more diversifying); "
            "near 1 = behaves like buy-and-hold; negative = tends to move opposite the instrument."
        )

    if not sharpes_df.empty:
        # One tab per instrument: metrics down the side, versions across
        tables = per_instrument_tables(sharpes_df)
        for tab, (inst, table) in zip(st.tabs(list(tables)), tables.items()):
            with tab:
                st.table(table.style.format(precision=4, na_rep="No data"))
        xlsx_error = save_sharpe_workbook(tables)
        if xlsx_error:
            st.warning(xlsx_error)
        elif os.path.exists(SHARPE_RESULTS_XLSX_FILE):
            with open(SHARPE_RESULTS_XLSX_FILE, 'rb') as fh:
                top_downloads.download_button("Download Excel (one sheet per instrument)", fh.read(),
                                              file_name='performance_metrics_instrument.xlsx',
                                              mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    else:
        st.write("No strategy output files found.")

    if portfolio_perf is not None:
        show_portfolio_performance(portfolio_perf)

    instruments = list(csvs_dictionary.keys())
    selected_inst = st.selectbox("Select Instrument", instruments)

    all_versions = [v for v in csvs_dictionary[selected_inst].keys() if v != "results"]
    has_combined_ewma = 'EWMA_combined' in all_versions
    versions = [v for v in all_versions if not (has_combined_ewma and _EWMA_SPEED_RE.match(v))]
    n_versions = len(versions)
    default_weight = 1.0 / n_versions if n_versions > 0 else 0.0

    st.subheader(f"Set Weights for {selected_inst} Versions (sum ≤ 1.0)")
    weights = []
    total_weight = 0.0
    for version in versions:
        weight = st.number_input(
            f"Weight for {version}",
            min_value=0.0,
            max_value=1.0,
            value=default_weight,
            step=0.01,
            key=f"{selected_inst}_{version}_weight"
        )
        weights.append(weight)
        total_weight += weight

    if total_weight > 1.0:
        st.warning("Total weight exceeds 1.0. Weights will be normalized.")
        weights = [w / total_weight for w in weights]
        total_weight = sum(weights)

    st.subheader("Weighted Sharpe Ratios")
    weighted_sharpes = []
    sum_weighted_sharpe = 0.0
    for version, weight in zip(versions, weights):
        sharpe_row = sharpes_df[(sharpes_df['Instrument'] == selected_inst) & (sharpes_df['Version'] == version)]
        if not sharpe_row.empty:
            sharpe = sharpe_row['Sharpe Ratio (Gross)'].values[0]
            weighted = sharpe * weight
            weighted_sharpes.append({'Version': version, 'Weight': weight, 'Sharpe Ratio (Gross)': sharpe, 'Weighted Sharpe': weighted})
            sum_weighted_sharpe += weighted

    st.dataframe(pd.DataFrame(weighted_sharpes))
    st.write(f"**Sum of Weighted Sharpe Ratios (rough indicator):** {sum_weighted_sharpe:.4f}")
    st.caption(
        "This is a weighted average of the separate Sharpe ratios, not the Sharpe of the combined "
        "strategy: it ignores diversification between the versions and the forecast diversification "
        f"multiplier, so the real combination is usually better. For {selected_inst}'s actual combined "
        "result see its Combined_forecast_based and Combined_dollar_pnl columns above."
    )

    st.subheader(f"Returns Time Series for {selected_inst} (first 10 rows per version)")
    tabs = st.tabs(versions)
    for i, version in enumerate(versions):
        df = csvs_dictionary[selected_inst][version]
        with tabs[i]:
            if 'forecast*returns' in df.columns:
                st.write(f"**{selected_inst} - {version}**")
                st.dataframe(df['forecast*returns'].head(10))

                daily = df['forecast*returns']
                chart_dates = None
                if 'Date' in df.columns:
                    parsed_dates = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
                    if parsed_dates.notna().any():
                        chart_dates = parsed_dates

                st.caption("Daily forecast*returns")
                st.line_chart(pd.Series(daily.values, index=chart_dates) if chart_dates is not None else daily)

                st.caption("Cumulative performance (running total of forecast*returns)")
                cumulative = daily.fillna(0.0).cumsum()
                st.line_chart(pd.Series(cumulative.values, index=chart_dates) if chart_dates is not None else cumulative)

    top_downloads.download_button(
        label="Download Sharpe Ratios CSV",
        data=sharpes_df.to_csv(index=False).encode('utf-8'),
        file_name='sharpe_ratios_forecast_returns.csv',
        mime='text/csv'
    )

    sharpe_results_path = os.path.join('DATA', 'output_instruments', 'sharpe_results.json')
    sharpes_dict_to_save = sharpes_df.to_dict(orient='records')
    with open(sharpe_results_path, 'w') as f:
        json.dump(sharpes_dict_to_save, f, indent=2)

    sharpes_df.to_csv(SHARPE_RESULTS_CSV_FILE, index=False)

    st.session_state.sharpe_results = {
        "sharpes_df": sharpes_df.to_dict(orient="records"),
        "output_path": sharpe_results_path,
        "csv_output_path": SHARPE_RESULTS_CSV_FILE,
        "portfolio_perf": portfolio_perf,
    }

    returns_list = []
    for version in versions:
        df = csvs_dictionary[selected_inst][version]
        # Use forecast_pct_return when available - same convention as forecast*returns (which is
        # itself now a genuine % price return in every strategy) but /10'd to match position-
        # sizing scale and paired without a shift(-1) look-ahead-looking shift.
        pct_col = 'forecast_pct_return' if 'forecast_pct_return' in df.columns else 'forecast*returns'
        if pct_col in df.columns:
            returns_list.append(df[pct_col].reset_index(drop=True))
    if returns_list:
        returns_matrix = pd.concat(returns_list, axis=1).dropna()
        weights_arr = np.array(weights)
        weights_input = st.text_input(
            "Enter weights as comma-separated values",
            value=",".join(map(str, weights_arr)),
            key=f"{selected_inst}_weights_text_input",
        )
        try:
            parsed = np.array([float(w) for w in weights_input.split(",")])
            if len(parsed) != returns_matrix.shape[1]:
                st.warning(
                    f"Entered {len(parsed)} weight(s) but {selected_inst} has "
                    f"{returns_matrix.shape[1]} version(s) ({', '.join(versions)}) - "
                    "falling back to the equal/adjusted weights above."
                )
                weights_arr = weights_arr / weights_arr.sum()
            else:
                weights_arr = parsed / parsed.sum()
        except Exception:
            weights_arr = np.array(weights)
            weights_arr = weights_arr / weights_arr.sum()

        st.write(f"**Using Weights (normalized):** {weights_arr}")
        portfolio_returns = returns_matrix.dot(weights_arr)
        if portfolio_returns.std() > 0:
            portfolio_sharpe = portfolio_returns.mean() / portfolio_returns.std() * np.sqrt(TRADING_DAYS)
        else:
            portfolio_sharpe = np.nan
        st.subheader(f"Selected instrument ({selected_inst}): blended strategies")
        st.caption("This instrument only, its strategy versions blended with the weights above - "
                   "the whole portfolio is in 'Portfolio performance' further up.")
        st.write(f"**{selected_inst} blended Sharpe Ratio (weighted): {portfolio_sharpe:.4f}**")
        st.caption("Daily weighted portfolio_returns")
        st.line_chart(portfolio_returns, use_container_width=True)
        st.caption("Cumulative performance (running total of weighted portfolio_returns)")
        st.line_chart(portfolio_returns.fillna(0.0).cumsum(), use_container_width=True)
    else:
        st.write("No valid return series found for selected versions.")

    st.session_state.sharpe_done = True
    st.session_state.sharpe_started = False

    show_generated_files([SHARPE_RESULTS_FILE, SHARPE_RESULTS_CSV_FILE, SHARPE_RESULTS_XLSX_FILE], heading="Generated files (Sharpe Ratio)")

