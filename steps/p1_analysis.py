import numpy as np
import os
import pandas as pd
import streamlit as st
import time
from collections import namedtuple
from typing import Dict, Iterable

from strategies import break_model, carry, stoch
from strategies import ewma


from strategies import stochastic_breakout as breakout
from strategies import carry_spans_5_20_60_120
from steps.multiplier_utils import diversification_multiplier
from steps.volatility import simple_price_volatility
from steps.pipeline_info import show_multiplier_correlation_audit
from steps.fx_utils import to_usd, DIRECT_QUOTE
from steps.returns import current_price_of, pct_returns, pct_returns_of
from steps.forecast_scalars import parse_dates, pooled_scalar

TRADING_DAYS = 256
EWMA_NORM_RULES = {2: 12.1, 4: 8.53, 8: 5.95, 16: 4.1, 32: 2.79, 64: 1.91}
# EWMA Norm's FDM is a FIXED, pre-tabulated calibration indexed only by how many rules passed the
# cost filter. It is deliberately NOT computed from this app's correlation matrices, so it is
# intentionally separate from the zero-floored, correlation-based multipliers (steps/
# multiplier_utils.py) used everywhere else, and the zero-floor change does not touch it. Checked
# against the data-driven equivalent on AD1_small/RX1_small (6 rules passing): table 1.27 vs
# 1.43-1.45 data-driven, and flooring moved the data-driven figure by at most 0.015 - i.e. the
# table is the more conservative of the two and the floor is not a material driver. Recalibrating
# it needs a broad multi-instrument sample, not this two-instrument pool.
EWMA_NORM_FDM_BY_RULE_COUNT = {
    1: 1.0,
    2: 1.02,
    3: 1.03,
    4: 1.23,
    5: 1.25,
    6: 1.27,
}
FORECAST_CAP = 20.0
MULTIPLIER_CAP = 2.5


INSTRUMENT_SETTINGS = os.path.join('DATA', 'instrument_settings.csv')


def instruments_without_carry(path: str = INSTRUMENT_SETTINGS) -> set:
    """Instruments with USE_CARRY = N in instrument_settings.csv (e.g. seasonal commodities, where
    the near/far gap measures the season rather than carry). Missing file/column/row = carry on."""
    try:
        settings = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return set()
    if 'USE_CARRY' not in settings.columns or 'file_name' not in settings.columns:
        return set()
    off = settings['USE_CARRY'].astype(str).str.strip().str.upper().isin(['N', 'NO', 'FALSE', '0'])
    return set(settings.loc[off, 'file_name'].astype(str))


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def _progress_text(label: str, done: int, total: int, start_time: float) -> str:
    elapsed = time.time() - start_time
    if done > 0 and total > 0:
        eta = elapsed / done * (total - done)
        return (
            f"{label}: {done}/{total} | "
            f"elapsed {_format_seconds(elapsed)} | "
            f"ETA {_format_seconds(eta)}"
        )
    return f"{label}: {done}/{total} | elapsed {_format_seconds(elapsed)} | ETA calculating..."


def _get_ewma_norm_fdm(rule_count: int) -> float:
    if rule_count <= 0:
        return 1.0
    return EWMA_NORM_FDM_BY_RULE_COUNT.get(rule_count, 1.27)


def _calculate_forecast_turnover(
    data: pd.DataFrame,
    forecast: pd.Series,
    exchange_rate: float,
    point_value: float,
    quote_convention: str = DIRECT_QUOTE,
    aum: float = 10000000,
) -> float:
    px = pd.to_numeric(data["PX_CLOSE_1D"], errors="coerce")
    if "st_dev" in data.columns:
        st_dev = pd.to_numeric(data["st_dev"], errors="coerce")
    else:
        st_dev = simple_price_volatility(px)

    one_pct_move = px * 0.01
    block_value = one_pct_move * point_value
    price_volatility = st_dev / px * 100.0
    icv = price_volatility * block_value
    ivv = to_usd(icv, exchange_rate, quote_convention).replace(0.0, np.nan)
    daily_cash_vol_target = aum * 0.2 / 16.0
    volatility_scalar = daily_cash_vol_target / ivv
    subsystem_pos = volatility_scalar * forecast / 10.0
    target_pos = subsystem_pos.round().fillna(0.0)
    current_pos = target_pos.shift().fillna(0.0)
    trades_needed = target_pos - current_pos

    avg_abs_pos = current_pos.abs().mean()
    if pd.isna(avg_abs_pos) or avg_abs_pos == 0:
        return np.nan

    years = len(data) / TRADING_DAYS
    if years <= 0:
        return np.nan

    avg_yearly_lots = trades_needed.abs().sum() / years
    return avg_yearly_lots / (2.0 * avg_abs_pos)


def _compute_ewma_norm(
    data: pd.DataFrame,
    standard_cost: float = 0.0,
    exchange_rate: float = 1.0,
    point_value: float = 1.0,
    quote_convention: str = DIRECT_QUOTE,
) -> pd.DataFrame:
    df = data.copy()
    standard_cost = pd.to_numeric(pd.Series([standard_cost]), errors="coerce").iloc[0]
    exchange_rate = pd.to_numeric(pd.Series([exchange_rate]), errors="coerce").fillna(1.0).iloc[0]
    point_value = pd.to_numeric(pd.Series([point_value]), errors="coerce").fillna(1.0).iloc[0]
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    px = pd.to_numeric(df["PX_CLOSE_1D"], errors="coerce")
    daily_returns = pct_returns(px, current_price_of(df))
    annual_vol = daily_returns.ewm(span=32, adjust=False).std() * np.sqrt(TRADING_DAYS)
    ten_year_vol = annual_vol.rolling(TRADING_DAYS * 10, min_periods=1).mean()
    weighted_vol = 0.3 * ten_year_vol + 0.7 * annual_vol
    # Price-terms volatility uses the held contract's price, not the back-adjusted level (Carver,
    # AFTS strategy 17: sigma_p in price terms = % vol x current price)
    held = current_price_of(df)
    held_price = px if held is None else held.fillna(px)
    daily_price_risk = (weighted_vol / np.sqrt(TRADING_DAYS)) * held_price
    daily_price_risk = daily_price_risk.replace(0.0, np.nan)

    normalised_returns = 100.0 * (px.diff() / daily_price_risk)
    normalised_price = normalised_returns.fillna(0.0).cumsum()

    # sigma_N: daily standard deviation of the NORMALISED price's changes (AFTS strategy 17 trading
    # plan: raw forecast = (EWMA(N) - EWMA(4N)) / sigma_N). By construction it's ~100. Same estimator
    # as the regular EWMA rule's normaliser (strategies/ewma.py: sqrt of 36-day EWMA of squared changes).
    # Note Carver's sample code divides by the instrument's own price volatility instead, which caps
    # most forecasts at +/-20; the book's formula is used here.
    sigma_n = np.sqrt((normalised_price.diff() ** 2).ewm(alpha=2.0 / (36 + 1), adjust=False).mean())
    sigma_n = sigma_n.replace(0.0, np.nan)

    passed_forecasts = []
    cost_rows = []
    for fast_span, scalar in EWMA_NORM_RULES.items():
        slow_span = fast_span * 4
        ewmac = (
            normalised_price.ewm(span=fast_span, adjust=False).mean()
            - normalised_price.ewm(span=slow_span, adjust=False).mean()
        )
        forecast = (ewmac / sigma_n * scalar).clip(-FORECAST_CAP, FORECAST_CAP)
        turnover = _calculate_forecast_turnover(df, forecast, exchange_rate, point_value, quote_convention)
        max_payable = 0.13 / turnover if pd.notna(turnover) and turnover > 0 else np.nan
        cost_pass = (
            pd.isna(standard_cost)
            or standard_cost <= 0
            or (pd.notna(max_payable) and max_payable >= standard_cost)
        )

        df[f"ewma_norm_{fast_span}_forecast"] = forecast
        df[f"ewma_norm_{fast_span}_turnover"] = turnover
        df[f"ewma_norm_{fast_span}_max_payable"] = max_payable
        df[f"ewma_norm_{fast_span}_cost_pass"] = cost_pass
        cost_rows.append(
            {
                "fast_span": fast_span,
                "slow_span": slow_span,
                "scalar": scalar,
                "turnover": turnover,
                "max_payable": max_payable,
                "standard_cost": standard_cost,
                "cost_pass": cost_pass,
            }
        )
        if cost_pass:
            passed_forecasts.append(forecast)

    if not passed_forecasts:
        combined_forecast = pd.Series(np.nan, index=df.index)
    else:
        fdm = _get_ewma_norm_fdm(len(passed_forecasts))
        combined_forecast = (pd.concat(passed_forecasts, axis=1).mean(axis=1) * fdm).clip(
        -FORECAST_CAP, FORECAST_CAP
        )

    df.attrs["ewma_norm_cost_filter"] = cost_rows
    df["normalised_price_ewma_norm"] = normalised_price
    df["capped_forecast"] = combined_forecast
    df["forecast*returns"] = combined_forecast.shift(1) * daily_returns
    df["cum_series"] = df["forecast*returns"].fillna(0.0).cumsum()
    return df


# Forecast scalars estimated from our own data, pooled across instruments and point in time
# (steps/forecast_scalars.py), instead of the fixed table values - those left average |forecast| at
# ~7.5 instead of 10 (2026-12-09). False = the fixed scalars, as before.
POOLED_FORECAST_SCALARS = True


def _pooled_forecast_scalars(instrument_items, framework_dict, speeds, run_ewma=True, run_carry=True):
    """({speed: scalar Series by date}, carry scalar Series by date) from every instrument's raw
    forecasts; also saved to DATA/output_instruments/ewma_diagnostics/pooled_forecast_scalars.csv."""
    raw_ewma = {s: {} for s in speeds}
    raw_c = {}
    skip_carry = instruments_without_carry()
    for name, data in instrument_items:
        if name not in framework_dict:
            continue
        try:
            dates = parse_dates(data['Date'])
            if run_ewma:
                px = pd.to_numeric(data['PX_CLOSE_1D'], errors='coerce')
                for s in speeds:
                    raw_ewma[s][name] = pd.Series(ewma.raw_forecast(px, s).to_numpy(), index=dates)
            if run_carry and name not in skip_carry and 'far' in data.columns and 'near' in data.columns:
                raw_c[name] = pd.Series(carry.raw_carry(data).to_numpy(), index=dates)
        except Exception as ex:
            st.warning(f"Forecast scalars: skipping {name} ({ex})")
    ewma_scalars = {s: pooled_scalar(raw_ewma[s], ewma.FORECAST_SCALARS[s], ewma.scalar_warmup(s))
                    for s in speeds} if run_ewma else None
    carry_scalar = pooled_scalar(raw_c, carry.CARRY_FORECAST_SCALAR, carry.CARRY_SCALAR_WARMUP) \
        if run_carry and raw_c else None

    table = {f'EWMA{s:03d}': v for s, v in (ewma_scalars or {}).items()}
    if carry_scalar is not None:
        table['CARRY'] = carry_scalar
    if table:
        diag = os.path.join('DATA', 'output_instruments', 'ewma_diagnostics')
        os.makedirs(diag, exist_ok=True)
        frame = pd.DataFrame(table).rename_axis('Date')
        frame.to_csv(os.path.join(diag, 'pooled_forecast_scalars.csv'))
        st.subheader("Forecast scalars (pooled across instruments, point in time)")
        st.caption("10 / average |raw forecast| over all instruments up to each date. Latest values; "
                   "the full history is in DATA/output_instruments/ewma_diagnostics/pooled_forecast_scalars.csv.")
        st.dataframe(frame.ffill().iloc[[-1]].round(3))
    return ewma_scalars, carry_scalar


def main_analysis(
                  framework_dict: Dict[str, Dict[str, float]],
                  csvs_dictionary: Dict[str, pd.DataFrame],
                  selected_strategies: Iterable[str] | None = None) -> None:
    """
    Run financial strategy models (EWMA, Breakout, Carry, etc.) on instruments' data.
    Display results using Streamlit.
    """
    if selected_strategies is None:
        selected_strategies = ["EWMA", "CARRY"]
    selected_strategies = {str(s).upper() for s in selected_strategies}

    ModelsList = []
    if "EWMA" in selected_strategies:
        ModelsList.append('ewma')
    if "BREAKOUT" in selected_strategies:
        ModelsList.append('breakout')
    if "CARRY" in selected_strategies:
        ModelsList.append('carry')
    if "EWMA_NORM" in selected_strategies:
        ModelsList.append('ewma_norm')
    if "CARRY_SPANS" in selected_strategies:
        ModelsList.append('carry_spans')

    MAParam = list(ewma.EWMA_SPEEDS)
    BreakParam = [(0.12, 20), (0.16, 20), (0.2, 20), (0.24, 20), (0.28, 20), (0.32, 20)]

    # daily_forecast_pct_return holds each rule's DAILY (not cumulative) forecast_pct_return -
    # ReturnSeriesList below correlates these directly. Correlating cumulative equity curves
    # instead produces misleadingly high, unstable correlations (integrated/non-stationary
    # series tend to look highly correlated regardless of the true daily relationship).
    StrategyResult = namedtuple("StrategyResult", ["name", "daily_forecast_pct_return", "avg_abs_val_capped_forecast"])

    analysis_start = time.time()
    instrument_items = list(csvs_dictionary.items())

    ewma_scalars, carry_scalar = (None, None)
    if POOLED_FORECAST_SCALARS:
        ewma_scalars, carry_scalar = _pooled_forecast_scalars(
            instrument_items, framework_dict, MAParam,
            run_ewma='ewma' in ModelsList, run_carry='carry' in ModelsList)
    total_instruments = len(instrument_items)
    progress_bar = st.progress(0.0)
    progress_status = st.empty()

    for inst_idx, (ins_name, data) in enumerate(instrument_items, start=1):
        progress_status.info(_progress_text("Main analysis instruments", inst_idx - 1, total_instruments, analysis_start))
        st.subheader(f'Instrument name: {ins_name}')

        if ins_name not in framework_dict:
            st.warning(f"No parameters found for {ins_name}")
            progress_bar.progress(inst_idx / total_instruments if total_instruments else 1.0)
            continue

        params = framework_dict[ins_name]
        Inst_name = params['INSTRUMENT']
        Standard_Cost = params['STANDARD_COST']
        exchange_rate = params['EXCHANGE_RATE']
        quote_convention = params.get('QUOTE_CONVENTION', DIRECT_QUOTE)
        if pd.isna(quote_convention):
            quote_convention = DIRECT_QUOTE
        point_value = params['POINT_VALUE']

        st.write(f"--- Analyzing {Inst_name} ---")

        if Inst_name not in csvs_dictionary:
            st.warning(f'No data found for {Inst_name}. Available keys: {list(csvs_dictionary.keys())}')
            continue

        data = csvs_dictionary[Inst_name].copy()

        StrategyName = []
        ReturnSeriesList = []
        AvgCapForecastList = []
        AvgCapForecastDict = {}

        if 'breakout' in ModelsList:
            st.warning("Breakout was selected, but this analysis path does not currently write Breakout model output files.")

        if 'ewma' in ModelsList:
            st.info('Running EWMA Strategy')
            try:
                _ewma_summary, passed_ewma = ewma.calc(
                    Inst_name, data, MAParam, Standard_Cost, exchange_rate, point_value, quote_convention,
                    forecast_scalars=ewma_scalars,
                )
                for _fast, info in passed_ewma.items():
                    res = StrategyResult(
                        name=info['name'],
                        daily_forecast_pct_return=info['forecast_pct_return'],
                        avg_abs_val_capped_forecast=info['avg_abs_val_capped_forecast'],
                    )
                    StrategyName.append(res.name)
                    ReturnSeriesList.append(res.daily_forecast_pct_return)
                    AvgCapForecastList.append(res.avg_abs_val_capped_forecast)
                    AvgCapForecastDict[res.name] = res.avg_abs_val_capped_forecast
                if not passed_ewma:
                    st.warning(f"EWMA generated no forecasts for {Inst_name}; all speeds failed the cost filter.")
            except Exception as ex:
                st.warning(f'EWMA Strategy failed for {Inst_name}: {ex}')

        if 'ewma_norm' in ModelsList:
            st.info('Running EWMA Norm Strategy')
            ewma_norm_output = _compute_ewma_norm(
                data,
                standard_cost=Standard_Cost,
                exchange_rate=exchange_rate,
                point_value=point_value,
                quote_convention=quote_convention,
            )
            cost_filter_df = pd.DataFrame(ewma_norm_output.attrs.get("ewma_norm_cost_filter", []))
            if not cost_filter_df.empty:
                st.write("EWMA Norm cost filter")
                st.dataframe(cost_filter_df)
            forecast_series = ewma_norm_output['capped_forecast']
            if forecast_series.dropna().empty:
                st.warning(f"EWMA Norm generated no forecast values for {Inst_name}; all spans failed the cost filter.")
            else:
                output_folder = os.path.join('DATA', 'output_instruments')
                os.makedirs(output_folder, exist_ok=True)
                ewma_norm_output_path = os.path.join(output_folder, f'{Inst_name}_EWMA_NORM.csv')
                ewma_norm_output.to_csv(ewma_norm_output_path, index=False)

                res = StrategyResult(
                    name="EWMA_NORM",
                    # 'forecast*returns' here is already daily and already yesterday's-forecast
                    # x today's-%-return (see _compute_ewma_norm), so it needs no cumsum/fillna.
                    daily_forecast_pct_return=ewma_norm_output['forecast*returns'].to_numpy(),
                    avg_abs_val_capped_forecast=float(forecast_series.abs().mean()),
                )
                StrategyName.append(res.name)
                ReturnSeriesList.append(res.daily_forecast_pct_return)
                AvgCapForecastList.append(res.avg_abs_val_capped_forecast)
                AvgCapForecastDict[res.name] = res.avg_abs_val_capped_forecast

        carry_has_point_value = pd.notna(point_value) and point_value != 0
        carry_has_tick = (
            'TICK_VALUE' in data.columns and 'TICK_SIZE' in data.columns
            and pd.notna(data['TICK_VALUE'].iloc[0]) and pd.notna(data['TICK_SIZE'].iloc[0])
        )
        carry_switched_off = Inst_name in instruments_without_carry()
        if carry_switched_off and ('carry' in ModelsList or 'carry_spans' in ModelsList):
            st.info(f'Carry is switched off for {Inst_name} (USE_CARRY = N in DATA/instrument_settings.csv)')
        carry_enabled = 'carry' in ModelsList and not carry_switched_off and (carry_has_point_value or carry_has_tick) and (
            'far' in data.columns or ('investing_rate' in data.columns and 'funding_rate' in data.columns)
        )

        if carry_enabled:
            st.info('Running Carry Strategy')
            res = carry.calc(Inst_name, data, exchange_rate, point_value, standard_cost=Standard_Cost,
                              quote_convention=quote_convention, forecast_scalar=carry_scalar)
            StrategyName.append(res.name)
            ReturnSeriesList.append(res.daily_forecast_pct_return)
            AvgCapForecastList.append(res.avg_abs_val_capped_forecast)
            AvgCapForecastDict[res.name] = res.avg_abs_val_capped_forecast
        else:
            if 'carry' in ModelsList and not carry_switched_off and ('far' in data.columns or ('investing_rate' in data.columns and 'funding_rate' in data.columns)):
                st.warning('Skipping Carry Strategy because tick/point value information is missing.')

        carry_spans_enabled = (
            'carry_spans' in ModelsList and not carry_switched_off and (carry_has_point_value or carry_has_tick)
            and 'far' in data.columns and 'near' in data.columns
        )

        if carry_spans_enabled:
            st.info('Running Carry Spans Strategy (spans: %s, distance_years=%.4f)' % (carry_spans_5_20_60_120.CARRY_SPANS, carry.roll_distance(data)))
            try:
                summary_cs, corr_cs, cum_series_cs, forecast_map_cs = carry_spans_5_20_60_120.run_carry_spans(
                    data, Inst_name, distance_years=carry.roll_distance(data),
                    OUT_DIR=os.path.join('DATA', 'output_instruments'),
                )
                spans = carry_spans_5_20_60_120.CARRY_SPANS
                representative_span = 20 if 20 in spans else spans[len(spans) // 2]
                rep_forecast = forecast_map_cs[f"Carry{representative_span}"]

                # Match the (Date, capped_forecast, forecast*returns) shape every other
                # strategy writes, so Validation/PDM/Sharpe can pick this up the same way.
                pct_ret = pct_returns_of(data, fallback_col='near')
                forecast_returns = rep_forecast.shift(1) * pct_ret

                rep_row = summary_cs.loc[summary_cs['span'] == representative_span].iloc[0]
                carry_spans_output = pd.DataFrame({
                    'Date': data['Date'] if 'Date' in data.columns else pd.NaT,
                    'PX_CLOSE_1D': data['PX_CLOSE_1D'] if 'PX_CLOSE_1D' in data.columns else np.nan,
                    'capped_forecast': rep_forecast,
                    'forecast*returns': forecast_returns,
                    'turnover': float(rep_row['turnover']),
                    'standard_cost': Standard_Cost,
                })
                output_folder = os.path.join('DATA', 'output_instruments')
                os.makedirs(output_folder, exist_ok=True)
                carry_spans_output.to_csv(
                    os.path.join(output_folder, f'{Inst_name}_CARRY_SPANS.csv'), index=False
                )

                res = StrategyResult(
                    name="CARRY_SPANS",
                    # forecast_returns here is already daily and already yesterday's-forecast
                    # x today's-%-return (rep_forecast.shift(1) * pct_ret above), so it needs
                    # no cumsum/fillna.
                    daily_forecast_pct_return=forecast_returns.to_numpy(),
                    avg_abs_val_capped_forecast=float(rep_forecast.abs().mean()),
                )
                StrategyName.append(res.name)
                ReturnSeriesList.append(res.daily_forecast_pct_return)
                AvgCapForecastList.append(res.avg_abs_val_capped_forecast)
                AvgCapForecastDict[res.name] = res.avg_abs_val_capped_forecast
            except Exception as ex:
                st.warning(f'Carry Spans Strategy failed for {Inst_name}: {ex}')
        else:
            if 'carry_spans' in ModelsList and not carry_switched_off and 'far' in data.columns and 'near' in data.columns:
                st.warning('Skipping Carry Spans Strategy because tick/point value information is missing.')

        NModels = len(StrategyName)
        if NModels == 0:
            st.warning(f"No strategies generated forecasts for {Inst_name}.")
            continue

        # Correlate daily observations, not cumulative equity curves - pandas' .corr() handles
        # each series' leading NaNs (from shift(1)/cost-filter dropouts) via pairwise-complete
        # correlation automatically.
        CorrMat = pd.DataFrame(ReturnSeriesList).T.corr()

        # Count models by strategy family
        ewma_count = sum(1 for key in AvgCapForecastDict if key.startswith("EWMA") and not key.startswith("EWMA_NORM"))
        carry_count = sum(1 for key in AvgCapForecastDict if key.startswith("CARRY") and not key.startswith("CARRY_SPANS"))
        ewma_norm_count = sum(1 for key in AvgCapForecastDict if key.startswith("EWMA_NORM"))
        carry_spans_count = sum(1 for key in AvgCapForecastDict if key.startswith("CARRY_SPANS"))

        st.write(f"EWMA models count: {ewma_count}")
        st.write(f"CARRY models count: {carry_count}")
        st.write(f"EWMA_NORM models count: {ewma_norm_count}")
        st.write(f"CARRY_SPANS models count: {carry_spans_count}")

        active_family_count = sum(count > 0 for count in [ewma_count, carry_count, ewma_norm_count, carry_spans_count])
        default_family_weight = 1.0 / active_family_count if active_family_count else 0.0
        # Widget keys include which families are active, so the default weights reset when that
        # changes (e.g. carry switched off) instead of keeping a stale 0.5 from an earlier run.
        families_key = ''.join('1' if c else '0' for c in (ewma_count, carry_count, ewma_norm_count, carry_spans_count))

        ewma_weight = st.number_input(
            "EWMA Weight",
            min_value=0.0,
            max_value=1.0,
            value=default_family_weight if ewma_count > 0 else 0.0,
            step=0.01,
            key=f"ewma_weight_{ins_name}_{families_key}",
            disabled=ewma_count == 0,
        )
        carry_weight = st.number_input(
            "CARRY Weight",
            min_value=0.0,
            max_value=1.0,
            value=default_family_weight if carry_count > 0 else 0.0,
            step=0.01,
            key=f"carry_weight_{ins_name}_{families_key}",
            disabled=carry_count == 0,
        )
        ewma_norm_weight = st.number_input(
            "EWMA Norm Weight",
            min_value=0.0,
            max_value=1.0,
            value=default_family_weight if ewma_norm_count > 0 else 0.0,
            step=0.01,
            key=f"ewma_norm_weight_{ins_name}_{families_key}",
            disabled=ewma_norm_count == 0,
        )
        carry_spans_weight = st.number_input(
            "Carry Spans Weight",
            min_value=0.0,
            max_value=1.0,
            value=default_family_weight if carry_spans_count > 0 else 0.0,
            step=0.01,
            key=f"carry_spans_weight_{ins_name}_{families_key}",
            disabled=carry_spans_count == 0,
        )
        biased_weights = {
            'EWMA': ewma_weight,
            'CARRY': carry_weight,
            'EWMA_NORM': ewma_norm_weight,
            'CARRY_SPANS': carry_spans_weight,
        }

        # calculate biased weights for each strategy
        Weights = np.zeros(len(StrategyName))
        for i, name in enumerate(StrategyName):
            if name.startswith("EWMA_NORM") and ewma_norm_count > 0:
                Weights[i] = biased_weights['EWMA_NORM'] / ewma_norm_count
            elif name.startswith("CARRY_SPANS") and carry_spans_count > 0:
                Weights[i] = biased_weights['CARRY_SPANS'] / carry_spans_count
            elif name.startswith("EWMA") and ewma_count > 0:
                Weights[i] = biased_weights['EWMA'] / ewma_count
            elif name.startswith("CARRY") and carry_count > 0:
                Weights[i] = biased_weights['CARRY'] / carry_count
            else:
                Weights[i] = 1.0 / NModels

        if sum(Weights) > 1.0 or sum(Weights) < .99:
            st.error("Weights sum to more than or less than 1.0, please check your weights calculation.")
            continue

        st.write(f"Controlled Weights: {Weights}")
        # Negative off-diagonal correlations are floored at zero for the multiplier only; CorrMat
        # (raw) is what's displayed.
        multiplier_result = diversification_multiplier(CorrMat, Weights, MULTIPLIER_CAP)
        multiplier = multiplier_result.multiplier
        UnweightedForecast = np.dot(Weights, AvgCapForecastList)
        FinalForecast = multiplier * UnweightedForecast

        st.write("### Forecast Results")
        st.write(f"Strategies: {StrategyName}")
        st.write(f"Strategy Weights: {Weights}")
        st.write(f"Multiplier: {multiplier}")
        st.write(f"Unweighted Forecast: {UnweightedForecast}")
        st.write(f"Weighted Forecast: {FinalForecast}")
        show_multiplier_correlation_audit(multiplier_result)

        progress_bar.progress(inst_idx / total_instruments if total_instruments else 1.0)
        progress_status.info(_progress_text("Main analysis instruments", inst_idx, total_instruments, analysis_start))

    progress_bar.progress(1.0)
    progress_status.success(_progress_text("Main analysis instruments", total_instruments, total_instruments, analysis_start))
