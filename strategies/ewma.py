import os
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from steps.multiplier_utils import diversification_multiplier
from steps.volatility import simple_price_volatility
from steps.pipeline_info import show_multiplier_correlation_audit
from steps.fx_utils import to_usd, DIRECT_QUOTE
from steps.returns import current_price_of, pct_returns
from steps.forecast_scalars import parse_dates, scalar_on
from steps import ewma_point_in_time as pit

FORECAST_SCALARS = {2: 10.6, 4: 7.5, 8: 5.3, 16: 3.75, 32: 2.65, 64: 1.87}
# Speeds Strategy Analysis runs. 2/8 dropped 2026-12-03: over the 49-year Norgate history it lost
# money even before costs (average gross Sharpe -0.02, negative on 9 of 28 instruments) yet passed
# the cost filter on most of them; Carver leaves it out in practice too.
EWMA_SPEEDS = [4, 8, 16, 32, 64]
CAP = 20.0
FDM_CAP = 2.0
TRADING_DAYS = 256
STDEV_LOOKBACK = 36
# Cost filter and speed-combining multiplier from data up to each date (steps/ewma_point_in_time.py,
# 2026-12-09). False = the old full-history versions (one decision / one multiplier for all dates).
POINT_IN_TIME_EWMA = True


def _calc_turnover(capped_forecast, px, st_dev, point_value, exchange_rate,
                    quote_convention=DIRECT_QUOTE, aum=10_000_000):
    """Returns a dict with every intermediate step, plus the final 'turnover' ratio, so the
    caller can save them as columns for validation against a manual/spreadsheet calc.

    aum is deliberately a FIXED notional throughout (not re-derived from cumulative P&L) - this
    is a standalone signal-evaluation backtest, sized at a constant 20%-of-aum daily cash vol
    target the whole way through. That's intentional: fixed notional isolates "is this signal
    good" from money-management/compounding effects, so EWMA can be compared against Carry, or
    one instrument against another, without a strategy that did well early snowballing into
    larger positions later purely from compounding (not from a better signal). Compounding AUM
    off realised P&L belongs only in the real, fund-level simulation - see
    steps/p5_framework_one_function.py::framework_main(), which already does that.
    """
    one_pct_move = px * 0.01
    block_value = one_pct_move * point_value
    price_volatility = st_dev / px * 100  # not rounded - see steps/p5_framework_one_function.py
    icv = price_volatility * block_value
    ivv = to_usd(icv, exchange_rate, quote_convention)
    daily_cash_vol_tgt = aum * 0.2 / 16
    volatility_scalar = daily_cash_vol_tgt / ivv.replace(0.0, np.nan)
    subsystem_pos = volatility_scalar * capped_forecast / 10.0
    target_pos = subsystem_pos.round(0).fillna(0.0)
    current_pos = target_pos.shift()
    trades_needed = target_pos - current_pos

    avg_abs_pos = current_pos.abs().mean()
    years = len(px) / TRADING_DAYS
    if years <= 0 or pd.isna(avg_abs_pos) or avg_abs_pos == 0:
        trades_needed_yearly = np.nan
        turnover = np.nan
    else:
        trades_needed_yearly = trades_needed.abs().sum() / years
        turnover = trades_needed_yearly / (2.0 * avg_abs_pos)

    return {
        'daily_cash_vol_tgt': daily_cash_vol_tgt,
        'aum': aum,
        'one_pct_move': one_pct_move,
        'block_value': block_value,
        'price_volatility_pct': price_volatility,
        'icv': icv,
        'ivv': ivv,
        'volatility_scalar': volatility_scalar,
        'subsystem_pos': subsystem_pos,
        'target_pos': target_pos,
        'current_pos': current_pos,
        'trades_needed': trades_needed,
        'avg_abs_pos': avg_abs_pos,
        'years': years,
        'trades_needed_yearly': trades_needed_yearly,
        'turnover': turnover,
    }


def forecast_variance(px: pd.Series) -> pd.Series:
    """EWMA (36-day) variance of daily price changes; its square root is the forecast normaliser."""
    return (px.diff() ** 2).ewm(alpha=2.0 / (STDEV_LOOKBACK + 1), adjust=False).mean()


def forecast_std_dev(px: pd.Series) -> pd.Series:
    return np.sqrt(forecast_variance(px))


def raw_forecast(px: pd.Series, ewma_fast: int) -> pd.Series:
    """Vol-adjusted crossover (fast - slow EWMA) / forecast_std_dev - the forecast before its
    scalar. Same numbers calc() uses; steps/forecast_scalars.py pools these across instruments."""
    px = pd.to_numeric(px, errors='coerce')
    raw_cross = px.ewm(span=ewma_fast, adjust=False).mean() - px.ewm(span=ewma_fast * 4, adjust=False).mean()
    return raw_cross / forecast_std_dev(px).replace(0.0, np.nan)


def scalar_warmup(ewma_fast: int) -> int:
    """Raw values per instrument left out of the pooled scalar: the slow EWMA starts flat."""
    return max(4 * ewma_fast, 64)


def calc(Inst_name, data, MAParam, standard_cost, exchange_rate=1.0, point_value=50,
         quote_convention=DIRECT_QUOTE, forecast_scalars: dict = None):
    """
    Fast/slow EWMA price crossover, one span per entry in MAParam - fully vectorized
    (pandas .ewm()), unlike the row-by-row version this replaced.

    Applies a trading-cost filter like EWMA Norm: a speed is only saved and used if its
    max-payable-cost (0.13 / turnover) covers standard_cost, otherwise it's discarded as
    too expensive to trade. Writes DATA/output_instruments/{Inst_name}_EWMA{fast}.csv
    for each speed that passes.

    Returns (summary_df, passed) where passed is {fast: {name, cum_series, avg_abs_val_capped_forecast}}
    for the speeds that passed the cost filter.

    forecast_scalars: None = the fixed FORECAST_SCALARS (the old behaviour), or {fast: scalar
    Series by date} from steps/forecast_scalars.pooled_scalar (point in time, pooled across
    instruments), applied by date.
    """
    data = data.copy()
    data['exchange_rate'] = exchange_rate
    data['quote_convention'] = quote_convention
    data['point_value'] = point_value

    px = pd.to_numeric(data['PX_CLOSE_1D'], errors='coerce')
    # Adjusted price change / held-contract price (same as pct_change when there's no current_price column)
    held = current_price_of(data)
    daily_return = pct_returns(px.ffill(), None if held is None else held.ffill())
    # Leave day 1 as NaN (no prior close to diff against) instead of filling it to 0.0 -
    # filling it would seed the variance EWMA with a fake zero-return day 1, damping every
    # subsequent value by a spurious factor of alpha that (with a 36-day lookback, alpha~0.054)
    # takes dozens of observations to decay out. ewm(adjust=False) skips the leading NaN and
    # seeds correctly at the first real day-over-day return, matching a manual/spreadsheet calc.
    returns = px.diff()

    variance = forecast_variance(px)
    std_dev = np.sqrt(variance)
    dates = parse_dates(data['Date']) if 'Date' in data.columns else None
    # Sizing (turnover/position-sizing) uses the simple price volatility calculated in code (std
    # of the last 20 daily price changes, steps/volatility.py) - never the input file's 'st_dev'.
    # std_dev above is only the forecast normaliser (EWMA) and is unchanged.
    turnover_stdev = simple_price_volatility(px)
    point_in_time = POINT_IN_TIME_EWMA and dates is not None and not dates.isna().all()
    if point_in_time:
        from steps.p5_framework_one_function import trade_costs  # same fixed costs as Position Sizing
        half_spread, commission = trade_costs(data)
        cost_by_date = pit.standard_cost_by_date(px, turnover_stdev, point_value, half_spread,
                                                 commission, standard_cost)

    output_folder = os.path.join('DATA', 'output_instruments')
    os.makedirs(output_folder, exist_ok=True)
    # Diagnostics-only file, not a (Date, capped_forecast, forecast*returns) model output -
    # keep it out of output_instruments/ so Validation/PDM/Sharpe's directory scans don't
    # pick it up as a phantom "version" (same reasoning as carry_spans_diagnostics).
    diag_dir = os.path.join(output_folder, 'ewma_diagnostics')
    os.makedirs(diag_dir, exist_ok=True)

    summary_rows = []
    passed = {}

    for ewma_fast in MAParam:
        if ewma_fast not in FORECAST_SCALARS:
            raise ValueError(f"Invalid value for ewma_fast: {ewma_fast}")
        ewma_slow = ewma_fast * 4
        if forecast_scalars is not None and dates is not None and ewma_fast in forecast_scalars:
            forecast_scalar = scalar_on(dates, forecast_scalars[ewma_fast], FORECAST_SCALARS[ewma_fast])
        else:
            forecast_scalar = FORECAST_SCALARS[ewma_fast]

        ema_fast = px.ewm(span=ewma_fast, adjust=False).mean()
        ema_slow = px.ewm(span=ewma_slow, adjust=False).mean()
        raw_cross = ema_fast - ema_slow
        vol_adj_crossover = raw_cross / std_dev.replace(0.0, np.nan)
        forecast = vol_adj_crossover * forecast_scalar
        capped_forecast = forecast.clip(-CAP, CAP)

        forecast_returns = capped_forecast * daily_return.shift(-1)
        cum_series = forecast_returns.fillna(0.0).cumsum()

        # forecast_pct_return: same consistently-defined series as strategies/carry.py's
        # column of the same name, used for rule correlations (FDM) and Sharpe calcs across
        # every strategy. forecast_returns above stays on the raw forecast-units scale
        # deliberately (kept unchanged since it drives turnover/cost-filter/position sizing;
        # also uses a different day-pairing convention - today's forecast x tomorrow's return,
        # via shift(-1) on the return, vs this column's yesterday's forecast x today's return).
        # Divided by 10 to match the position-sizing convention (subsystem_pos = vol_scalar *
        # capped_forecast / 10, "forecast of 10" = 1x normal position) - see strategies/carry.py
        # for the full reasoning. Correlation/FDM/Sharpe/Sortino are scale-invariant so this
        # makes no difference there, but it makes Mean Annual Return/Std Dev/Drawdowns/Worst
        # Day-Month truthful rather than a fictitious ~10x-overlevered version of the strategy.
        forecast_pct_return = (capped_forecast.shift(1) / 10) * daily_return

        turnover_calc = _calc_turnover(capped_forecast, px, turnover_stdev, point_value, exchange_rate,
                                        quote_convention)
        turnover = turnover_calc['turnover']

        gross_std = forecast_returns.std()
        gross_mean = forecast_returns.mean()
        gross_sr = (gross_mean * np.sqrt(TRADING_DAYS) / gross_std) if gross_std else np.nan
        if pd.notna(gross_sr) and gross_sr > 0:
            net_sr = gross_sr - (gross_sr * standard_cost)
        elif pd.notna(gross_sr):
            net_sr = gross_sr + (gross_sr * standard_cost)
        else:
            net_sr = np.nan

        max_payable = 0.13 / turnover if pd.notna(turnover) and turnover > 0 else np.nan
        if point_in_time:
            turnover_to_date = pit.expanding_turnover(turnover_calc['trades_needed'], turnover_calc['current_pos'])
            eligible = pit.eligible_by_date(turnover_to_date, cost_by_date, dates)
            is_good = bool(eligible.any())        # saved if it may trade on any date
            good_now = bool(eligible.iloc[-1])
        else:
            is_good = good_now = pd.notna(max_payable) and max_payable >= standard_cost
            eligible = pd.Series(is_good, index=px.index)
            turnover_to_date = pd.Series(turnover, index=px.index)
            cost_by_date = pd.Series(standard_cost, index=px.index)
        avg_abs_forecast = float(capped_forecast.abs().mean())

        summary_rows.append({
            "Speed (fast/slow)": f"{ewma_fast}/{ewma_slow}",
            "Status": "Good_trade" if good_now else "Expensive_discard",
            "Scalar": float(np.ravel(forecast_scalar)[-1]),  # latest, when it changes by date
            "Turnover": turnover,
            "Max Payable": max_payable,
            "Std Cost": standard_cost,
            "Gross SR": gross_sr,
            "Net SR": net_sr,
            "Avg|Forecast|": avg_abs_forecast,
        })
        if point_in_time:
            summary_rows[-1]["Std Cost (latest, point in time)"] = float(cost_by_date.iloc[-1])
            summary_rows[-1]["Eligible share of days"] = float(eligible.mean())

        if is_good:
            name = f"EWMA{ewma_fast:03d}"
            out_df = pd.DataFrame({
                'Date': data['Date'] if 'Date' in data.columns else pd.NaT,
                'PX_CLOSE_1D': px,
                'ema_fast': ema_fast,
                'ema_slow': ema_slow,
                'raw_cross': raw_cross,
                'variance': variance,
                'std_dev': std_dev,
                'vol_adj_crossover': vol_adj_crossover,
                'forecast_uncapped': forecast,
                'capped_forecast': capped_forecast,
                'daily_return': daily_return,
                'forecast*returns': forecast_returns,
                'forecast_pct_return': forecast_pct_return,
                'cumulative_performance': cum_series,
                'forecast_scalar': forecast_scalar,
                'turnover_stdev': turnover_stdev,
                'exchange_rate': exchange_rate,
                'quote_convention': quote_convention,
                'point_value': point_value,
                'one_pct_move': turnover_calc['one_pct_move'],
                'block_value': turnover_calc['block_value'],
                'price_volatility_pct': turnover_calc['price_volatility_pct'],
                'icv': turnover_calc['icv'],
                'ivv': turnover_calc['ivv'],
                'daily_cash_vol_tgt': turnover_calc['daily_cash_vol_tgt'],
                'aum': turnover_calc['aum'],
                'volatility_scalar': turnover_calc['volatility_scalar'],
                'subsystem_pos': turnover_calc['subsystem_pos'],
                'target_pos': turnover_calc['target_pos'],
                'current_pos': turnover_calc['current_pos'],
                'trades_needed': turnover_calc['trades_needed'],
                'avg_abs_pos': turnover_calc['avg_abs_pos'],
                'years': turnover_calc['years'],
                'trades_needed_yearly': turnover_calc['trades_needed_yearly'],
                'turnover': turnover,
                'signal_sharpe': gross_sr,
                'net_sharpe': net_sr,
                'max_payable_cost': max_payable,
                'standard_cost': standard_cost,
                'status': 'Good_trade',
            })
            if point_in_time:
                out_df['turnover_to_date'] = turnover_to_date
                out_df['standard_cost_by_date'] = cost_by_date
                out_df['eligible'] = eligible
            if held is not None:  # lets the Sharpe page rebuild % returns the same way
                out_df['current_price'] = held.to_numpy()
            out_df.to_csv(os.path.join(output_folder, f'{Inst_name}_{name}.csv'), index=False)
            passed[ewma_fast] = {
                'name': name,
                'cum_series': cum_series.to_numpy(),
                'avg_abs_val_capped_forecast': avg_abs_forecast,
                'capped_forecast': capped_forecast.to_numpy(),
                'forecast*returns': forecast_returns.to_numpy(),
                'forecast_pct_return': forecast_pct_return.to_numpy(),
                'eligible': eligible.to_numpy(dtype=bool),
            }

    summary_df = pd.DataFrame(summary_rows)

    # Remove per-speed files this run didn't write (speed dropped from the list, or now failing
    # the cost filter) - otherwise a stale file from an earlier run stays in output_instruments/
    # and the Sharpe page / later steps keep picking it up.
    for fast in FORECAST_SCALARS:
        if fast not in passed:
            stale = os.path.join(output_folder, f'{Inst_name}_EWMA{fast:03d}.csv')
            if os.path.exists(stale):
                os.remove(stale)
    stale_combined = os.path.join(output_folder, f'{Inst_name}_EWMA_combined.csv')
    if not passed and os.path.exists(stale_combined):
        os.remove(stale_combined)

    if passed:
        speeds = sorted(passed.keys())
        n = len(speeds)
        # Carver's FDM (Forecast Diversification Multiplier): correlate the passing speeds'
        # daily forecast*returns, weight them (equal-weighted here), and scale the blended
        # forecast up by M = 1/sqrt(wTCw) so diversification across less-correlated speeds
        # earns a bigger position-sizing multiplier, capped at 2.0. Negative off-diagonal
        # correlations are floored at zero before the multiplier is calculated (corr_mat itself,
        # the raw matrix, is left untouched for display/diagnostics) - see multiplier_utils.
        forecast_ret_mat = pd.DataFrame({f: passed[f]['forecast*returns'] for f in speeds})
        capped_fc_mat = pd.DataFrame({f: passed[f]['capped_forecast'] for f in speeds})
        corr_mat = forecast_ret_mat.corr()

        weights = np.ones(n) / n
        # NaN correlations (a constant/undefined series) are treated as 0 for the multiplier, as
        # before; the raw matrix shown/saved for audit keeps them as NaN.
        fdm_result = replace(
            diversification_multiplier(corr_mat.fillna(0.0), weights, FDM_CAP), raw_corr=corr_mat
        )
        fdm = fdm_result.multiplier

        if point_in_time:
            # Point in time: eligible speeds by date (cost filter decided yearly from past data),
            # equal weights over them, and the multiplier from correlations of forecast_pct_return
            # (known at each day's close) up to that date - steps/ewma_point_in_time.py.
            eligible_mat = np.column_stack([passed[f]['eligible'] for f in speeds])
            pct_mat = np.column_stack([passed[f]['forecast_pct_return'] for f in speeds])
            fdm = pit.point_in_time_fdm(pct_mat, eligible_mat, FDM_CAP)
            combined, n_used = pit.combine_speeds(capped_fc_mat.to_numpy(dtype=float), eligible_mat, fdm, CAP)
            combined_forecast = pd.Series(combined, index=capped_fc_mat.index)
        else:
            # min_count=1 so a row where every speed is NaN (day 1, before any crossover is
            # defined) correctly stays NaN - pandas' default sum(skipna=True) would otherwise
            # silently treat "nothing to sum" as 0.0, not "undefined".
            weighted_sum = capped_fc_mat.mul(weights, axis=1).sum(axis=1, min_count=1)
            combined_forecast = (fdm * weighted_sum).clip(-CAP, CAP)
        combined_forecast_returns = combined_forecast * daily_return.shift(-1)
        combined_cum = combined_forecast_returns.fillna(0.0).cumsum()
        # /10 here too - same reasoning as the per-speed forecast_pct_return above.
        combined_forecast_pct_return = (combined_forecast.shift(1) / 10) * daily_return

        combined_df = pd.DataFrame({
            'Date': data['Date'] if 'Date' in data.columns else pd.NaT,
            'PX_CLOSE_1D': px,
            'daily_return': daily_return,
            # 'capped_forecast' (not 'combined_forecast') is deliberate: this is the exact
            # column name Sharpe Ratio/Validation's file scans require to recognize a valid
            # model file. Duplicated below as 'combined_forecast' just so it's unambiguous at
            # a glance next to the per-speed forecast_EWMA0xx columns.
            'capped_forecast': combined_forecast,
            'combined_forecast': combined_forecast,
            'forecast*returns': combined_forecast_returns,
            'forecast_pct_return': combined_forecast_pct_return,
            'cumulative_performance': combined_cum,
            'fdm': fdm,
            'n_speeds_combined': n,
            'speeds_combined': ', '.join(f'EWMA{f:03d}' for f in speeds),
        })
        if held is not None:  # lets the Sharpe page rebuild % returns the same way
            combined_df['current_price'] = held.to_numpy()
        if point_in_time:
            combined_df['n_speeds_combined'] = n_used
            n_eligible = np.maximum(eligible_mat.sum(axis=1), 1)
        for i, f in enumerate(speeds):
            combined_df[f'weight_EWMA{f:03d}'] = (eligible_mat[:, i] / n_eligible) if point_in_time else weights[i]
            combined_df[f'forecast_EWMA{f:03d}'] = capped_fc_mat[f].to_numpy()
        combined_df.to_csv(os.path.join(output_folder, f'{Inst_name}_EWMA_combined.csv'), index=False)
        corr_mat.to_csv(os.path.join(diag_dir, f'{Inst_name}_EWMA_speed_correlation.csv'))
        fdm_result.multiplier_corr.to_csv(
            os.path.join(diag_dir, f'{Inst_name}_EWMA_speed_correlation_used_for_multiplier.csv')
        )

        with st.expander(f"EWMA speed correlation & FDM for {Inst_name}", expanded=False):
            st.write(f"Speeds combined: {', '.join(f'EWMA{f:03d}' for f in speeds)} (equal-weighted, {1.0/n:.4f} each)")
            st.write("Correlations are between each speed's daily forecast*returns.")
            show_multiplier_correlation_audit(fdm_result)
            if point_in_time:
                st.write(f"FDM on the latest date (point in time, eligible speeds) = **{float(fdm[-1]):.4f}** "
                         f"(capped at {FDM_CAP:.1f}); the full series is the 'fdm' column of "
                         f"{Inst_name}_EWMA_combined.csv. The matrix above is the full-history one, for reference.")
            else:
                st.write(f"FDM = 1/sqrt(wTCw) = **{fdm:.4f}** (capped at {FDM_CAP:.1f})")

    with st.expander(f"EWMA speed summary for {Inst_name}", expanded=False):
        def highlight_status(row):
            colour = "background-color: #d4edda" if row["Status"] == "Good_trade" else "background-color: #f8d7da"
            return [colour] * len(row)
        st.dataframe(summary_df.style.apply(highlight_status, axis=1), use_container_width=True)
        kept = [r["Speed (fast/slow)"] for r in summary_rows if r["Status"] == "Good_trade"]
        discarded = [r["Speed (fast/slow)"] for r in summary_rows if r["Status"] == "Expensive_discard"]
        st.success(f"Kept: {', '.join(kept) if kept else 'none'}")
        if discarded:
            st.warning(f"Discarded (too expensive to trade): {', '.join(discarded)}")

    summary_df.to_csv(os.path.join(diag_dir, f'{Inst_name}_EWMA_speed_summary.csv'), index=False)

    return summary_df, passed
