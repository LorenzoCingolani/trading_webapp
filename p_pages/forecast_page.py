import streamlit as st
import os
import pandas as pd
from steps.p5_framework_one_function import framework_main, BUFFER_SIZE
from steps.p3_pdm import pdm_main
from steps.pipeline_info import show_active_instruments, show_step_explanation, show_source_paths, show_generated_files

def run():
    st.title("Position Sizing")
    show_source_paths([
        "steps/p5_framework_one_function.py :: framework_main()",
        "steps/p3_pdm.py :: pdm_main()",
    ])

    show_active_instruments()
    show_step_explanation(
        "For each active instrument: sizes a target position from its combined forecast, scaled to a "
        "20% annualized volatility target on the portfolio AUM ($10,000,000 by default), then multiplies "
        "by the Portfolio Diversification Multiplier (PDM, see the PDM tab) and the instrument's weight. "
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
            st.write("PDM calculated successfully. its value is:", results.get("PDM"))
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

    aum = 10_000_000
    PDM = pdm_main(control, csvs_dictionary)
    if pd.isna(PDM):
        st.error("Stopped: PDM could not be calculated, so no positions or orders were generated.")
        return

    st.write("PDM calculated successfully. its value is:", PDM)
    date_format = "%d/%m/%Y"

    order_file = framework_main(control, forecast_folder, csvs_dictionary, PDM, date_format, aum, is_markov=False)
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
