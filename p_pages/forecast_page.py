import streamlit as st
import os
import pandas as pd
from steps.p5_framework_one_function import framework_main, BUFFER_SIZE
from steps.pdm_dynamic import pdm_and_weights, daily_returns_from_inputs, save_history
from p_pages.pdm_page import show_pdm_history
from steps.pipeline_info import show_active_instruments, show_step_explanation, show_source_paths, show_generated_files

def run():
    st.title("Position Sizing")
    show_source_paths([
        "steps/p5_framework_one_function.py :: framework_main()",
        "steps/pdm_dynamic.py :: pdm_and_weights()",
    ])

    show_active_instruments()
    show_step_explanation(
        "For each active instrument: sizes a target position from its combined forecast, scaled to a "
        "20% annualized volatility target on the portfolio AUM ($10,000,000 by default), then multiplies "
        "by the Portfolio Diversification Multiplier (PDM) and the instrument's weight - both point in "
        "time: each week the PDM uses only the weekly returns up to that week, over the instruments "
        "trading then (at least 26 weeks of data), and their weights are rescaled to sum to 1, so "
        "instruments that don't exist yet don't hold weight. Saved weekly to "
        "`DATA/order_folder/PDM_history.csv`. "
        f"Buffering (Carver): no trade while the current position is within ±{BUFFER_SIZE:.0%} of the "
        "average position (the position at a forecast of +10) around that optimal position; outside it, "
        "trade only to the nearest edge (columns `optimal_pos`, `buffer_lower`, `buffer_upper`). "
        "Computes daily P&L from position changes and price moves, tracks running NAV, and writes an "
        "orders CSV to `DATA/order_folder/`."
    )

    if 'forecast_started' not in st.session_state:
        st.session_state.forecast_started = False
    if 'forecast_done' not in st.session_state:
        st.session_state.forecast_done = False
    if 'forecast_results' not in st.session_state:
        st.session_state.forecast_results = {}

    if st.session_state.forecast_done:
        st.success("Position Sizing already generated. Use Run Position Sizing Again to rerun.")
        results = st.session_state.forecast_results
        if results:
            st.write("Point-in-time PDM, latest week:", results.get("PDM"))
            st.write("Order file saved to:", results.get("output_path"))
            if results.get("order_head") is not None:
                st.dataframe(results["order_head"])
        show_generated_files(os.path.join('DATA', 'order_folder'), heading="Generated files (Position Sizing/Orders)")
        if st.button("Run Position Sizing Again", key="rerun_forecast"):
            st.session_state.forecast_started = False
            st.session_state.forecast_done = False
            st.session_state.forecast_results = {}
            st.rerun()
        return

    if st.button("Run Position Sizing", key="run_forecast", type="primary"):
        st.session_state.forecast_started = True

    if not st.session_state.forecast_started:
        st.info("Press Run Position Sizing to generate forecasts and order files.")
        return

    csv_path = os.path.join('DATA', 'output_instruments', 'control_output.csv')
    json_path = os.path.join('DATA', 'output_instruments', 'control_output.json')
    input_folder = os.path.join('DATA', 'input_instruments')
    forecast_folder = os.path.join('DATA', 'combinedForecast')
    output_path = os.path.join('DATA', 'order_folder', 'orders_time.csv')
    output_path = output_path.replace('time', pd.Timestamp.now().strftime('%Y%m%d_%H%M%S'))
    st.info(f"Output path: {output_path}")

    if os.path.exists(csv_path):
        control_df = pd.read_csv(csv_path)
        control = {}
        for _, row in control_df.iterrows():
            instrument = row['INSTRUMENT']
            values = row.drop(labels=['INSTRUMENT']).to_dict()
            values['INSTRUMENT'] = instrument
            control[instrument] = values
    elif os.path.exists(json_path):
        try:
            control_df = pd.read_json(json_path, orient='index')
            control_df = control_df.reset_index().rename(columns={'index': 'INSTRUMENT'})
            control = {}
            for _, row in control_df.iterrows():
                instrument = row['INSTRUMENT']
                control[instrument] = row.drop(labels=['INSTRUMENT']).to_dict()
        except Exception as e:
            st.error(f"Failed to read legacy JSON control file: {e}")
            return
    else:
        st.error('No control output found. Expected one of:\n  DATA/output_instruments/control_output.csv\n  DATA/output_instruments/control_output.json')
        return

    # Use the weights currently saved on the Settings tab, not the copy control_output.csv took when
    # Strategy Analysis last ran (stale if weights were changed since - gave a NaN PDM).
    weights_csv = os.path.join('DATA', 'input_main', 'input_main.csv')
    if os.path.exists(weights_csv):
        weights_df = pd.read_csv(weights_csv)
        current_weights = dict(zip(weights_df['INSTRUMENT'], weights_df['INSTRUMENT_WEIGHTS']))
        for instrument in control:
            if instrument in current_weights:
                control[instrument]['INSTRUMENT_WEIGHTS'] = current_weights[instrument]

    csvs_dictionary = {}
    for file in os.listdir(input_folder):
        if file.endswith('.csv'):
            instrument_name = file[:-4]
            if instrument_name in control:
                df = pd.read_csv(os.path.join(input_folder, file))
                csvs_dictionary[instrument_name] = df

    # Instruments with no combined forecast (every rule switched off for them in
    # steps/p2_validation.STRATEGY_WEIGHTS, e.g. carry only and the instrument has no carry) are left
    # out, so their instrument weight is shared among the others instead of sitting idle.
    no_forecast = [i for i in csvs_dictionary if not os.path.exists(os.path.join(forecast_folder, f'{i}.csv'))]
    if no_forecast:
        st.info("No combined forecast, left out: " + ", ".join(no_forecast))
        csvs_dictionary = {k: v for k, v in csvs_dictionary.items() if k not in no_forecast}
        if not csvs_dictionary:
            st.error("Stopped: no instrument has a combined forecast. Run Combined Forecast first.")
            return

    aum = 10_000_000
    date_format = "%d/%m/%Y"
    base_weights = {inst: control[inst].get('INSTRUMENT_WEIGHTS') for inst in csvs_dictionary}
    no_weight = [inst for inst, w in base_weights.items() if w is None or pd.isna(w)]
    if no_weight:
        st.error("Stopped: no instrument weight for " + ", ".join(no_weight) +
                 ". Set weights on the Settings tab and save.")
        return

    # Point-in-time PDM and weights (steps/pdm_dynamic.py): each week only the data up to that
    # week, over the instruments trading then, weights rescaled over them. Replaces the single
    # full-history PDM with fixed weights, which used future data.
    pdm_weekly, weights_weekly = pdm_and_weights(daily_returns_from_inputs(csvs_dictionary, date_format), base_weights)
    if pdm_weekly['PDM'].dropna().empty:
        st.error("Stopped: PDM could not be calculated, so no positions or orders were generated.")
        return
    save_history(pdm_weekly, weights_weekly, os.path.join('DATA', 'order_folder'))
    show_pdm_history(pdm_weekly)
    PDM = float(pdm_weekly['PDM'].dropna().iloc[-1])

    order_file = framework_main(control, forecast_folder, csvs_dictionary, pdm_weekly['PDM'], date_format, aum,
                                is_markov=False, instrument_weights=weights_weekly)
    order_file.to_csv(output_path)

    st.success("Forecasting and order file generated!")
    st.dataframe(order_file)

    st.session_state.forecast_results = {
        "PDM": PDM,
        "output_path": output_path,
        "order_head": order_file.head().to_dict(orient="records")
    }
    st.session_state.forecast_done = True
    st.session_state.forecast_started = False

    show_generated_files(os.path.join('DATA', 'order_folder'), heading="Generated files (Forecast/Orders)")
