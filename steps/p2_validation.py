import os
import re
import pandas as pd
import numpy as np
import time
from datetime import timedelta, datetime
import streamlit as st


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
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

from steps.multiplier_utils import diversification_multiplier
from steps.pipeline_info import show_multiplier_correlation_audit

REQUIRED_MODEL_COLUMNS = ['Date', 'capped_forecast', 'forecast*returns']
FORECAST_CAP = 20.0
FDM_CAP = 2.5
# Individual EWMA speed files (EWMA002, EWMA004, ...) are excluded from the blend whenever
# an EWMA_combined file exists for the same commodity, so EWMA counts as one model (its FDM-
# blended forecast) rather than once per speed plus once combined - see the "so on that day
# I only see part of it" discussion: without this, EWMA was diluting Carry's weight 7x over.
_EWMA_SPEED_RE = re.compile(r'^EWMA\d{3}$')

# Weight of each rule in the combined forecast. Renormalised over the rules an instrument actually
# has, so instruments without carry stay at 100% EWMA. A rule not listed here gets the average
# weight of the listed rules it is combined with. A weight of 0 switches the rule off: an
# instrument with no rule left gets no combined forecast and is left out of Position Sizing (e.g.
# {'EWMA_combined': 0, 'CARRY': 1} = carry only, on the instruments that have carry).
# 50/50 (2026-12-09): walk-forward with annual forecast scalars. 60/40 (Carver's trend tilt) was
# worse in 17 of 20 years 2000-2019. 40/60 was better 2000-2019 (Sharpe +0.10, bootstrap 95%
# [+0.04, +0.16]), but in 2020-2024 the gain faded to +0.04 (95% [-0.09, +0.17]), so equal weights.
STRATEGY_WEIGHTS = {'EWMA_combined': 0.5, 'CARRY': 0.5}


def model_weights(model_names: list[str], strategy_weights: dict | None = None) -> np.ndarray:
    """Weights for `model_names` (summing to 1) from STRATEGY_WEIGHTS; all zeros when every rule
    the instrument has is switched off (weight 0)."""
    table = STRATEGY_WEIGHTS if strategy_weights is None else strategy_weights
    known = [table[m] for m in model_names if m in table]
    fill = float(np.mean(known)) if known else 1.0
    raw = np.array([table.get(m, fill) for m in model_names], dtype=float)
    if raw.sum() <= 0:
        return np.zeros(len(model_names))
    return raw / raw.sum()


def load_commodity_data(commodity: str, CsvFolder: str) -> dict:
    all_output_files = os.listdir(CsvFolder)
    st.info(f'All output files: {all_output_files}')

    matching_files = {}
    for filename in all_output_files:
        if filename.startswith(commodity) and filename.endswith('.csv'):
            model_name = filename.replace(f'{commodity}_', '').replace('.csv', '')
            matching_files[model_name] = filename

    has_combined_ewma = 'EWMA_combined' in matching_files
    all_data = {}
    skipped = []

    for model_name, filename in matching_files.items():
        if has_combined_ewma and _EWMA_SPEED_RE.match(model_name):
            skipped.append(f"{filename} (superseded by EWMA_combined)")
            continue

        data = pd.read_csv(os.path.join(CsvFolder, filename))
        missing = [c for c in REQUIRED_MODEL_COLUMNS if c not in data.columns]
        if missing:
            skipped.append(f"{filename} (missing {', '.join(missing)})")
            continue

        st.write(f"Loading file: {filename}")
        data.dropna(subset=['Date'], inplace=True)

        try:
            data['Date'] = pd.to_datetime(data['Date'], format="%d/%m/%Y")
        except ValueError:
            data['Date'] = pd.to_datetime(data['Date'], format='mixed', dayfirst=True)

        all_data[model_name] = data

    if skipped:
        st.caption("Skipped non-model files: " + ", ".join(skipped))

    return all_data

def _return_series(commodity_data: list[pd.DataFrame]) -> list[np.ndarray]:
    # Correlation (for the FDM-style Multiplier) is estimated from forecast_pct_return - a
    # consistently-defined percentage-return series across every strategy, /10'd to match
    # position-sizing scale and paired without forecast*returns' shift(-1) on the return. Falls
    # back to forecast*returns for any model file that doesn't have forecast_pct_return yet.
    return [
        (data['forecast_pct_return'] if 'forecast_pct_return' in data.columns else data['forecast*returns']).values
        for data in commodity_data
    ]


def multiplier_audit(commodity_data: list[pd.DataFrame], Weights: np.ndarray, model_names: list[str] | None = None):
    """The multiplier calculation on whatever history is passed in, returned in full (raw matrix,
    floored matrix used, w'Cw, uncapped/capped multiplier) for display/audit."""
    raw_corr = pd.DataFrame(_return_series(commodity_data)).T.corr()
    if model_names is not None:
        raw_corr.index = raw_corr.columns = model_names
    return diversification_multiplier(raw_corr, Weights, FDM_CAP)


def forecast(commodity_data: list[pd.DataFrame], Weights: np.ndarray) -> tuple[float, float]:
    # Negative off-diagonal correlations are floored at zero inside diversification_multiplier
    # (the raw matrix is only used for display - see multiplier_audit).
    M = multiplier_audit(commodity_data, Weights).multiplier
    # FinalForecast is built from forecast VALUES (capped_forecast), never forecast RETURNS -
    # this is the critical methodological boundary: forecast_pct_return only ever feeds the
    # correlation/Multiplier above, position sizing always uses capped_forecast.
    CapForecastList = [data['capped_forecast'].iloc[-1] for data in commodity_data]

    UnweightedForecast = np.dot(Weights, CapForecastList)
    FinalForecast = np.clip(M * UnweightedForecast, -FORECAST_CAP, FORECAST_CAP)

    return FinalForecast, M

def expanding_corr(series: list[np.ndarray]) -> np.ndarray:
    """Correlation matrix of rows 0..t for every t, shape (T, k, k) - the same numbers as
    pd.DataFrame(series).T.iloc[:t+1].corr() (pairwise-complete Pearson; NaN where fewer than 2
    common observations or a zero variance), computed in one pass with running sums instead of
    re-correlating the whole history every day (O(T) instead of O(T^2))."""
    x = np.column_stack([np.asarray(s, dtype=float) for s in series])
    T, k = x.shape
    out = np.full((T, k, k), np.nan)
    for i in range(k):
        for j in range(i, k):
            both = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
            a, b = np.where(both, x[:, i], 0.0), np.where(both, x[:, j], 0.0)
            n = np.cumsum(both)
            # shift by the first common value so the running sums stay well conditioned
            first = np.flatnonzero(both)
            if first.size:
                a = np.where(both, a - x[first[0], i], 0.0)
                b = np.where(both, b - x[first[0], j], 0.0)
            sa, sb = np.cumsum(a), np.cumsum(b)
            with np.errstate(invalid='ignore', divide='ignore'):
                cov = np.cumsum(a * b) - sa * sb / n
                va = np.cumsum(a * a) - sa * sa / n
                vb = np.cumsum(b * b) - sb * sb / n
                # pandas gives NaN for a zero variance; running sums leave ~1e-16 residue instead
                tiny = 1e-12 * np.maximum(np.cumsum(a * a) + np.cumsum(b * b), 1e-300)
                ok = (n >= 2) & (va > tiny) & (vb > tiny)
                r = np.where(ok, cov / np.sqrt(np.where(ok, va * vb, 1.0)), np.nan)
            out[:, i, j] = out[:, j, i] = np.clip(r, -1.0, 1.0)
    return out


def _same_sorted_dates(frames: list[pd.DataFrame]) -> bool:
    d0 = frames[0]['Date'].reset_index(drop=True)
    return (d0.is_monotonic_increasing and d0.is_unique
            and all(f['Date'].reset_index(drop=True).equals(d0) for f in frames[1:]))


def validation_main(inst_names: list[str],
                    control_dictionary: dict,
                    validation_days: int,
                    CsvFolder: str,
                    output_dir: str = os.path.join('DATA', 'combinedForecast')) -> None:
    # output_dir: where the combined-forecast files go (emptied first). The Robustness page's
    # weight sweep passes its own folder so the app's DATA/combinedForecast isn't overwritten.
    os.makedirs(output_dir, exist_ok=True)
    # remove old files
    for file in os.listdir(output_dir):
        os.remove(os.path.join(output_dir, file))

    st.header("Validation Progress")
    overall_start = time.time()
    total_instruments = len(inst_names)
    overall_bar = st.progress(0.0)
    overall_status = st.empty()
    current_status = st.empty()

    for inst_idx, ins_name in enumerate(inst_names, start=1):
        overall_status.info(_progress_text("Overall instruments", inst_idx - 1, total_instruments, overall_start))
        st.subheader(f"Instrument: {ins_name}")
        commodity_parameters = control_dictionary.get(ins_name)
        if not commodity_parameters:
            st.warning(f"No parameters found for {ins_name}")
            overall_bar.progress(inst_idx / total_instruments if total_instruments else 1.0)
            continue

        PrCode = commodity_parameters['INSTRUMENT']
        st.write(f"Processing {ins_name} ({PrCode})")

        commodity_data = load_commodity_data(PrCode, CsvFolder)
        NModels = len(commodity_data)

        if NModels == 0:
            st.warning(f"No models found for {PrCode}")
            continue

        st.write(f"Number of models found: {NModels}")
        st.write(f"Model names: {list(commodity_data.keys())}")

        Weights = model_weights(list(commodity_data.keys()))
        # Rules switched off (weight 0) are left out entirely, so their NaNs (e.g. before carry
        # data starts) can't reach the combined forecast; nothing left -> no file for this instrument.
        switched_off = [k for k, w in zip(commodity_data, Weights) if w == 0]
        if switched_off:
            commodity_data = {k: v for k, v in commodity_data.items() if k not in switched_off}
            st.write("Switched off (weight 0): " + ", ".join(switched_off))
            if not commodity_data:
                st.info(f"No active rule for {PrCode}: no combined forecast, left out of Position Sizing.")
                overall_bar.progress(inst_idx / total_instruments if total_instruments else 1.0)
                continue
            Weights = model_weights(list(commodity_data.keys()))
            NModels = len(commodity_data)
        st.write("Rule weights: " + ", ".join(f"{k} {w:.0%}" for k, w in zip(commodity_data, Weights)))

        model1 = list(commodity_data.values())[0]
        start_date = (
            model1['Date'].iloc[1]
            if validation_days == -1
            else model1['Date'].max() - timedelta(days=validation_days)
        )

        val_days = model1[model1['Date'] >= start_date]['Date']
        validation_data = []

        days_list = val_days.tolist()
        day_count = len(days_list)
        instrument_start = time.time()
        day_bar = st.progress(0.0)
        day_status = st.empty()

        frames = list(commodity_data.values())
        fast = _same_sorted_dates(frames)
        if fast:
            # Same result as the per-day loop below, without re-correlating the whole history
            # every day: row t of each model is exactly the 'Date <= day' subset's last row.
            corr_by_day = expanding_corr(_return_series(frames))
            forecasts_by_day = np.column_stack([f['capped_forecast'].to_numpy(dtype=float) for f in frames])
            first_row = int(np.flatnonzero((model1['Date'] >= start_date).to_numpy())[0])

        for day_idx, day in enumerate(days_list, start=1):
            if fast:
                t = first_row + day_idx - 1
                M = diversification_multiplier(corr_by_day[t], Weights, FDM_CAP).multiplier
                final = np.clip(M * np.dot(Weights, forecasts_by_day[t]), -FORECAST_CAP, FORECAST_CAP)
                validation_data.append((day, final, M))
            else:
                # <= day, not < day: today's forecast is already known as of today's close and is
                # what combines with the other models' today's forecasts to size today's position -
                # using yesterday's forecasts here was an unintended extra day of lag on top of the
                # shift(-1) each strategy already applies internally, not a deliberate no-lookahead.
                commodity_subset = [df[df['Date'] <= day] for df in frames]
                forecasted_value = forecast(commodity_subset, Weights)
                validation_data.append((day, *forecasted_value))
            if day_idx == 1 or day_idx == day_count or day_idx % 25 == 0:
                day_bar.progress(day_idx / day_count if day_count else 1.0)
                day_status.info(_progress_text(f"{ins_name} validation days", day_idx, day_count, instrument_start))

        day_bar.progress(1.0)
        day_status.success(_progress_text(f"{ins_name} validation days", day_count, day_count, instrument_start))

        output = pd.DataFrame(validation_data, columns=['Date', 'FinalForecast', 'Multiplier'])

        for key, data in commodity_data.items():
            output[f'{key}_forecast'] = data[data['Date'] >= start_date]['capped_forecast'].values

        output_path = os.path.join(output_dir, f'{PrCode}.csv')
        output.to_csv(output_path, index=False)
        st.success(f"Saved forecast to: {output_path}")
        # SHOW OUTPUT with header
        
        # Show a preview of the output
        st.header(f"Combined Forecast Output for {ins_name} rows {output.shape[0]} columns {output.shape[1]}")
        with st.expander(f"Show combined forecast output for {ins_name}"):
            st.dataframe(output)

        with st.expander(f"Show FDM correlation audit for {ins_name} (final day, full history)"):
            show_multiplier_correlation_audit(
                multiplier_audit(list(commodity_data.values()), Weights, list(commodity_data.keys()))
            )

        overall_bar.progress(inst_idx / total_instruments if total_instruments else 1.0)
        overall_status.info(_progress_text("Overall instruments", inst_idx, total_instruments, overall_start))
        current_status.success(f"Finished {ins_name} in {_format_seconds(time.time() - instrument_start)}")

    overall_bar.progress(1.0)
    overall_status.success(_progress_text("Overall instruments", total_instruments, total_instruments, overall_start))
