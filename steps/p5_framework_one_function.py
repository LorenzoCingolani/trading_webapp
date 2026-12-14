import math
import os
import numpy as np
import pandas as pd
import streamlit as st

from steps.volatility import simple_price_volatility
from steps.fx_utils import to_usd, DIRECT_QUOTE
from steps.pdm_dynamic import to_daily
from steps import cash_interest as ci


def _first_number(data: pd.DataFrame, col: str) -> float:
    if col not in data.columns:
        return np.nan
    values = pd.to_numeric(data[col], errors='coerce').dropna()
    return float(values.iloc[0]) if len(values) else np.nan


def trade_costs(data: pd.DataFrame):
    """(half the bid-ask spread in price points, execution + clearing per contract in the
    instrument's own currency), from the input file's BID/ASK/EXECUTION_COST/CLEARING_COST.
    Same inputs as the Standard Cost. Missing spread -> NaN (caller falls back to half a tick)."""
    half_spread = (_first_number(data, 'ASK') - _first_number(data, 'BID')) / 2
    commission = np.nansum([_first_number(data, 'EXECUTION_COST'), _first_number(data, 'CLEARING_COST')])
    return half_spread, float(commission)


# Carver's position buffering (AFTS strategy 8, afts_code chapter8.apply_buffering_to_positions):
# no trade while the current position is within +/- BUFFER_SIZE x the average position (the
# position at a forecast of +10) around the optimal position; outside it, trade only to the nearest
# edge. 0 = trade to the rounded optimal position every day (the behaviour before 2026-12-03).
BUFFER_SIZE = 0.10
_FROM_SETTINGS = 'settings'


def framework_main(
    fm: dict,
    combinedForcastFolderPath: str,
    csv_dictionary: dict,
    PDM,
    date_format: str,
    aum: float,
    is_markov: bool = False,
    std_dev_days: int = 20,
    buffer_size: float = BUFFER_SIZE,
    instrument_weights: pd.DataFrame = None,
    cash_interest: str | None = _FROM_SETTINGS,
) -> pd.DataFrame:
    """PDM: one number for every day (the old behaviour), or a Series by date - e.g. the weekly
    point-in-time PDM from steps/pdm_dynamic.py, applied from each date onwards.
    instrument_weights: None = fm['INSTRUMENT_WEIGHTS'] on every day (the old behaviour), or a
    DataFrame by date x instrument (pdm_dynamic.active_weights), applied the same way; instruments
    missing from it get weight 0.
    cash_interest: T-bill interest on the account (steps/cash_interest.py): None, '3m' or '1m';
    by default the CASH_INTEREST setting. Credited to AUM each day and written to the
    cash_interest column; total_pnl_today stays the trading P&L only."""
    cash_choice = ci.CASH_INTEREST if cash_interest == _FROM_SETTINGS else cash_interest
    def get_col_data(data: pd.DataFrame, col_name: str, date_col: str = 'Date', date_format: str = '%Y-%m-%d') -> pd.Series:
        if date_col not in data.columns:
            data = data.reset_index().copy()
        if date_col not in data.columns:
            raise ValueError(f"Column '{date_col}' not found in the DataFrame.")
        data.dropna(subset=[date_col], inplace=True)
        data[date_col] = pd.to_datetime(data[date_col], format=date_format)
        data.set_index(date_col, inplace=True)
        return data[col_name]

    aums = []
    navs = []
    all_alpha_forecast, all_px_closes, all_std_dev, all_contracts = {}, {}, {}, {}
    costs_by_instrument = {}
    product_list = list(csv_dictionary.keys())

    st.info("Processing instruments for forecast generation...")
    progress_bar = st.progress(0)
    for idx, instrument in enumerate(product_list):
        st.write(f"Processing {instrument}...")
        try:
            source_data = csv_dictionary[instrument]
            costs_by_instrument[instrument] = trade_costs(source_data)
            if is_markov:
                all_alpha_forecast[instrument] = get_col_data(source_data, 'MarkovAdjFinalForecast')
                all_std_dev[instrument] = get_col_data(source_data, 'PX_CLOSE_1D', 'Date', date_format).rolling(std_dev_days).std()
            else:
                forecast_path = os.path.join(combinedForcastFolderPath, f"{instrument}.csv")
                forecast_data = pd.read_csv(forecast_path)
                all_alpha_forecast[instrument] = get_col_data(forecast_data, 'FinalForecast')
            all_px_closes[instrument] = get_col_data(source_data, 'PX_CLOSE_1D', 'Date', date_format)
            all_std_dev[instrument] = simple_price_volatility(all_px_closes[instrument])
            if 'near_contract' in source_data.reset_index().columns:
                near = get_col_data(source_data, 'near_contract', 'Date', date_format)
                # Contract held at the close: the new one from the close of the day before a
                # switch - same rule as current_price in tools/build_from_norgate.py
                all_contracts[instrument] = near.shift(-1).fillna(near)
        except Exception as ex:
            st.warning(f'Complete data is not available for {instrument}: {ex}')
        progress_bar.progress((idx + 1) / len(product_list))

    alpha_forecast_df = pd.concat(all_alpha_forecast.values(), axis=1, keys=all_alpha_forecast.keys())
    px_close_df = pd.concat(all_px_closes.values(), axis=1, keys=all_px_closes.keys())
    std_dev_df = pd.concat(all_std_dev.values(), axis=1, keys=all_std_dev.keys())

    # A day with no price for an instrument (e.g. a US holiday when Eurex is open): keep its
    # position and last close, instead of closing to 0 and reopening the next day (which lost
    # the move across the holiday and paid a round trip for nothing).
    has_price = px_close_df.notna()
    px_close_df = px_close_df.ffill()
    std_dev_df = std_dev_df.ffill()
    alpha_forecast_df = alpha_forecast_df.ffill()

    if not isinstance(fm, pd.DataFrame):
        fm = pd.DataFrame(fm).T
    fm = fm[fm['INSTRUMENT'].isin(all_alpha_forecast.keys())]
    # One instrument order for everything below. Series built from fm (weights, point values) and
    # from the price/forecast tables used to come in different orders (fm follows input_main.csv,
    # the tables follow the input files), and pandas sorts mixed-order results alphabetically - so
    # when input_main.csv wasn't alphabetical, positions were handed to the wrong instruments
    # (found 2026-12-03 after MNQ -> NQ: NG/NIY/NQ got each other's positions) and the output
    # columns were mislabelled.
    order = [i for i in alpha_forecast_df.columns if i in fm.index]
    fm = fm.loc[order]
    alpha_forecast_df, px_close_df, std_dev_df, has_price = (
        t[order] for t in (alpha_forecast_df, px_close_df, std_dev_df, has_price)
    )

    # Trading cost per contract traded: fill at the close +/- half the spread, plus execution +
    # clearing. Replaces the old flat 1% placeholder fill.
    tick_sizes = pd.to_numeric(fm['TICK_SIZE'], errors='coerce')
    half_spread = pd.Series({i: costs_by_instrument.get(i, (np.nan, 0.0))[0] for i in fm.index}, dtype=float)
    no_spread = half_spread.index[half_spread.isna() | (half_spread <= 0)].tolist()
    if no_spread:
        st.warning("No BID/ASK in the input file for " + ", ".join(no_spread) +
                   " - assuming a 1-tick spread for trading costs.")
        half_spread[no_spread] = tick_sizes[no_spread] / 2
    commission = pd.Series({i: costs_by_instrument.get(i, (np.nan, 0.0))[1] for i in fm.index}, dtype=float)

    # PDM and instrument weights by date (row i of these = date_list[i] below). A single PDM /
    # fm's weights give the same number on every day, exactly as before.
    dates = alpha_forecast_df.index
    if isinstance(PDM, pd.Series):
        pdm_by_date = to_daily(PDM.to_frame('PDM'), dates)['PDM'].to_numpy(dtype=float)
    else:
        pdm_by_date = np.full(len(dates), PDM, dtype=object)
    if instrument_weights is None:
        static_w = fm['INSTRUMENT_WEIGHTS']
        weights_by_date = None
    else:
        weights_by_date = to_daily(instrument_weights.reindex(columns=order), dates).fillna(0.0)

    trades = []
    current_pos = pd.Series([0] * fm.shape[0], index=fm.index)
    alpha_current_pos = pd.Series([0] * fm.shape[0], index=fm.index)
    px_closes_prev = pd.Series([np.nan] * fm.shape[0], index=fm.index)

    st.info("Running forecast calculations...")
    date_list = list(alpha_forecast_df.index)
    interest_factor = ci.daily_interest_factors(date_list, cash_choice)
    interests = []
    progress_bar2 = st.progress(0)

    for idx, date in enumerate(date_list):
        alpha_forecast = alpha_forecast_df.loc[date].astype(float)
        px_closes = px_close_df.loc[date].astype(float)
        std_dev = std_dev_df.loc[date].astype(float)

        one_perc_change = px_closes * 0.01
        block_value = one_perc_change * fm['POINT_VALUE']
        # Not rounded: price cancels out (icv = std_dev x point_value), so sizing is right for any
        # back-adjusted price level. Rounding to 2 decimals broke that on long histories, where
        # the adjusted price drifts far from the held one (HO goes to -11x): tiny vol % rounded to
        # 0.00 (division by zero) or was off by up to ~40%.
        price_volatility = (std_dev / px_closes) * 100
        icv = price_volatility * block_value
        quote_convention = fm['QUOTE_CONVENTION'] if 'QUOTE_CONVENTION' in fm.columns else DIRECT_QUOTE
        # A day with zero volatility (price hasn't moved yet) can't be sized: NaN -> no position
        ivv = pd.to_numeric(to_usd(icv, fm['EXCHANGE_RATE'], quote_convention), errors='coerce').replace(0.0, np.nan)

        # Same aum snapshot (as of the start of this day, before today's P&L) feeds both -
        # vol_scalar is what actually sizes today's position, and cash_vol_tgt_daily is just
        # that same calc's numerator, shown for reference. They must match within a row:
        # cash_vol_tgt_daily / ivv == vol_scalar. AUM still updates with P&L below exactly as
        # before - this only fixes which row displays which AUM snapshot, not whether AUM
        # compounds day to day.
        cash_vol_tgt_daily = [aum * 0.2 / math.sqrt(256)] * len(alpha_forecast)
        vol_scalar = (aum * 0.2 / math.sqrt(256)) / ivv
        pos_contracts = vol_scalar * alpha_forecast / 10
        pdm_t = pdm_by_date[idx]
        w_t = static_w if weights_by_date is None else weights_by_date.iloc[idx]
        optimal_pos = pd.to_numeric(pos_contracts * pdm_t * w_t, errors='coerce')
        # Buffering (see BUFFER_SIZE): zone = optimal +/- buffer_size x average position (forecast
        # +10), edges rounded; keep the current position inside the zone, else move to the nearest
        # edge. With buffer_size 0 both edges are the rounded optimal position.
        average_pos = pd.to_numeric(vol_scalar * pdm_t * w_t, errors='coerce').abs()
        buffer_lower = (optimal_pos - buffer_size * average_pos).round()
        buffer_upper = (optimal_pos + buffer_size * average_pos).round()
        target_pos = alpha_current_pos.astype(float).clip(lower=buffer_lower, upper=buffer_upper)
        target_pos = target_pos.where(optimal_pos.notna(), 0.0).fillna(0).round().astype(int)  # can't size: 0
        target_pos = target_pos.where(has_price.loc[date], alpha_current_pos).astype(int)  # no price: hold
        trades_needed = target_pos - alpha_current_pos
        trades_needed = pd.to_numeric(trades_needed, errors='coerce').round().fillna(0).astype(int)

        # Buy at the close + half the spread, sell at the close - half the spread
        execution_price = px_closes + np.sign(trades_needed) * half_spread

        daily_instrument_pnls = []
        for ind, trade in trades_needed.items():
            if pd.isna(trade):
                daily_instrument_pnls.append(np.nan)
            else:
                # tick_value is in the instrument's own currency (e.g. EUR for RX1) - converted
                # to the portfolio's base currency (USD) here, same EXCHANGE_RATE conversion
                # already applied to ICV->IVV for sizing above. Previously this P&L was summed
                # into a USD AUM unconverted, as if 1 unit of local currency = 1 USD.
                quote_convention_ind = fm.loc[ind]['QUOTE_CONVENTION'] if 'QUOTE_CONVENTION' in fm.columns else DIRECT_QUOTE
                tick_value = to_usd(fm.loc[ind]['TICK_VALUE'], fm.loc[ind]['EXCHANGE_RATE'], quote_convention_ind)
                tick_size = fm.loc[ind]['TICK_SIZE']
                # Trading cost: spread paid on the fill + execution/clearing per contract
                commission_usd = to_usd(commission[ind], fm.loc[ind]['EXCHANGE_RATE'], quote_convention_ind)
                pnl_1 = ((px_closes[ind] - execution_price[ind]) * tick_value / tick_size * trade
                         - commission_usd * abs(trade))
                daily_instrument_pnls.append(pnl_1)

        daily_current_pnls = []
        for ind, cur_pos in current_pos.items():
            if not np.isnan(px_closes_prev[ind]):
                # Same currency conversion as above - tick_value -> portfolio base currency.
                quote_convention_ind = fm.loc[ind]['QUOTE_CONVENTION'] if 'QUOTE_CONVENTION' in fm.columns else DIRECT_QUOTE
                tick_value = to_usd(fm.loc[ind]['TICK_VALUE'], fm.loc[ind]['EXCHANGE_RATE'], quote_convention_ind)
                tick_size = fm.loc[ind]['TICK_SIZE']
                pnl_2 = (px_closes[ind] - px_closes_prev[ind]) * tick_value / tick_size * cur_pos
                daily_current_pnls.append(pnl_2)
            else:
                daily_current_pnls.append(0)

        # AUM updates with today's P&L here, after today's sizing decision is already locked
        # in above - this is what makes tomorrow's vol_scalar/cash_vol_tgt_daily reflect
        # today's result, i.e. AUM still compounds day to day exactly as before.
        # Both legs: mark-to-market on yesterday's position + today's trading costs. Plus interest
        # on yesterday's AUM since yesterday (0 when cash interest is off).
        interest = aum * interest_factor[idx]
        interests.append(interest)
        aum += np.nansum(daily_current_pnls) + np.nansum(daily_instrument_pnls) + interest
        aums.append(aum)
        nav = aum.copy()
        navs.append(nav)

        px_closes_prev = px_closes

        values = [
            alpha_forecast, px_closes, one_perc_change, block_value, price_volatility,
            cash_vol_tgt_daily, std_dev, icv, ivv, vol_scalar,
            pos_contracts, trades_needed, pd.to_numeric(w_t, errors='coerce'),
            optimal_pos, buffer_lower, buffer_upper, target_pos,
            execution_price, daily_instrument_pnls, daily_current_pnls,
            alpha_current_pos
        ]

        output = []
        # Columns are labelled in `order` (see above), so every Series is put in that order by name
        ret = np.array([list(val.reindex(order)) if isinstance(val, pd.Series) else list(val) for val in values])
        for j in range(ret.shape[1]):
            for i in range(ret.shape[0]):
                output.append(ret[i][j])
        trades.append(output)

        # By instrument name, not by position in the list
        held_pos = target_pos.reindex(fm.index).fillna(0)
        alpha_current_pos = held_pos.copy()
        current_pos = held_pos.copy()

        progress_bar2.progress((idx + 1) / len(date_list))

    out = [
        'markov_forecast' if is_markov else 'alpha_forecast',
        'px_close',  # back-adjusted PX_CLOSE_1D - the price the P&L is calculated from
        'one_perc_change', 'block_value', 'price_volatility',
        'cash_vol_daily', 'std_dev', 'icv', 'ivv', 'vol_scalar',
        'markov_subsystem_position' if is_markov else 'alpha_subsystem_position',
        'markov_trades_needed' if is_markov else 'alpha_trades_needed',
        'instrument_weight',  # the weight used that day (fixed, or rescaled over active instruments)
        'optimal_pos', 'buffer_lower', 'buffer_upper',  # unrounded optimal (x PDM x weight) and the buffer zone
        'markov_target_pos' if is_markov else 'alpha_target_pos',
        'execution_price',
        'pnl_intraday_trades', 'pnl_carried_forward',
        'alpha_current_pos'
    ]

    val_cols = alpha_forecast_df.columns.tolist()
    new_cols = [f'{col}_{feature}' for col in val_cols for feature in out]

    trades_df = pd.DataFrame.from_records(
        trades,
        index=alpha_forecast_df.index,
        columns=new_cols
    )
    # Positions and trades are whole contracts: write them as integers, not -29.0
    pos_cols = [c for c in new_cols if c.endswith(('_trades_needed', '_target_pos', '_current_pos'))]
    trades_df[pos_cols] = trades_df[pos_cols].round().astype('Int64')
    # Which contract the target position is in (e.g. 6E-2026Z), next to the target
    # All added in one go: inserting them one at a time fragments the frame (PerformanceWarning).
    target_suffix = 'markov_target_pos' if is_markov else 'alpha_target_pos'
    contract_after = {}   # target column -> its contract column
    contract_cols = {}
    for inst, contracts in all_contracts.items():
        target_col = f'{inst}_{target_suffix}'
        if target_col in trades_df.columns:
            held = contracts[~contracts.index.duplicated(keep='last')].reindex(trades_df.index).ffill()
            contract_after[target_col] = f'{inst}_contract'
            contract_cols[f'{inst}_contract'] = held.to_numpy()
    if contract_cols:
        order = []
        for col in trades_df.columns:
            order.append(col)
            if col in contract_after:
                order.append(contract_after[col])
        trades_df = pd.concat([trades_df, pd.DataFrame(contract_cols, index=trades_df.index)], axis=1)[order]
    # Portfolio-level breakdown, so you don't have to manually sum the per-instrument pnl
    # columns yourself:
    # - total_pnl_intraday_trades: trading costs of the day's trades (half spread + execution
    #   + clearing per contract) - always <= 0
    # - total_pnl_carried_forward: mark-to-market on positions held overnight (gross P&L)
    # - total_pnl_today: both together (net trading P&L)
    # - cash_interest: T-bill interest on the account (0 when off); AUM moves by
    #   total_pnl_today + cash_interest
    instrument_trade_pnl_cols = [c for c in new_cols if c.endswith('_pnl_intraday_trades')]
    carried_forward_pnl_cols = [c for c in new_cols if c.endswith('_pnl_carried_forward')]
    totals = pd.DataFrame(index=trades_df.index)
    totals['total_pnl_intraday_trades'] = trades_df[instrument_trade_pnl_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1, skipna=True)
    totals['total_pnl_carried_forward'] = trades_df[carried_forward_pnl_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1, skipna=True)
    totals['total_pnl_today'] = totals['total_pnl_carried_forward'] + totals['total_pnl_intraday_trades']

    totals['cash_interest'] = interests
    totals['cash_interest_basis'] = ci.basis_code(cash_choice)   # which rate (or 'none'), for labels
    totals['PDM'] = pd.to_numeric(pd.Series(pdm_by_date, index=trades_df.index), errors='coerce')
    totals['AUM'] = aums
    totals['NAV'] = navs
    trades_df = pd.concat([trades_df, totals], axis=1)

    st.success("Forecast calculations complete!")
    st.write("Preview of generated trades/orders:")
    st.dataframe(trades_df.head(20))

    return trades_df
