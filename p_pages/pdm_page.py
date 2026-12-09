import streamlit as st
import os
import pandas as pd
from steps.p3_pdm import pdm_main, PDM_UPPER_BOUND
from steps.pdm_dynamic import pdm_and_weights, daily_returns_from_inputs, MIN_WEEKS
from steps.pipeline_info import show_active_instruments, show_step_explanation, show_source_paths, show_generated_files

PDM_OUTPUT_FILE = os.path.join('DATA', 'combinedForecast', 'PDM_portfolio.h5')

INPUT_MAIN_CSV = os.path.join('DATA', 'input_main', 'input_main.csv')

def show_pdm_history(pdm_weekly: pd.DataFrame) -> None:
    """Latest point-in-time PDM and its history (weekly), with the number of active instruments."""
    last = pdm_weekly.dropna(subset=['PDM']).iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("PDM (latest week)", f"{last['PDM']:.4f}")
    c2.metric("Uncapped PDM", f"{last['PDM_uncapped']:.4f}")
    c3.metric("Active instruments", int(last['n_active']))
    st.caption("Point-in-time PDM by week (only data up to each week), and how many instruments were active.")
    st.line_chart(pdm_weekly[['PDM', 'PDM_uncapped']])
    st.line_chart(pdm_weekly['n_active'])


def run():
    st.title("PDM (view)")
    show_source_paths(["steps/pdm_dynamic.py :: pdm_and_weights()", "steps/p3_pdm.py :: pdm_main()"])
    input_folder = os.path.join('DATA', 'input_instruments')

    show_active_instruments()
    st.info("For viewing only - no need to run this before Position Sizing, which calculates the "
            "point-in-time PDM and weights itself every time it runs. Use this page to inspect the PDM "
            "history, the active instruments and the correlation matrices.")
    show_step_explanation(
        "Portfolio Diversification Multiplier = `1 / sqrt(wᵀCw)`, where `w` are the instrument weights "
        "and `C` is the correlation matrix of weekly % price changes across the active instruments above, "
        "with negative correlations floored at zero before use (both the raw and the floored matrix are shown). "
        "Point in time: each week uses only the returns up to that week, over the instruments with at "
        f"least {MIN_WEEKS} weeks of data, with their weights rescaled to sum to 1. "
        f"Rewards a less-correlated portfolio with a bigger position-sizing multiplier, capped at "
        f"{PDM_UPPER_BOUND:.1f}. If any active instrument is missing a weight, the result is NaN - "
        "set weights for all active instruments on the Settings tab first."
    )

    if 'pdm_started' not in st.session_state:
        st.session_state.pdm_started = False
    if 'pdm_done' not in st.session_state:
        st.session_state.pdm_done = False
    if 'pdm_results' not in st.session_state:
        st.session_state.pdm_results = {}

    if st.session_state.pdm_done:
        st.success("PDM already calculated. Use Run PDM Again to rerun.")
        results = st.session_state.pdm_results
        if results:
            if results.get("pdm_weekly") is not None:
                st.subheader("Point-in-time PDM (used by Position Sizing)")
                show_pdm_history(results["pdm_weekly"])
            st.metric("Full-history PDM (reference)", f"{results.get('pdm_result', 0):.4f}")
        show_generated_files([PDM_OUTPUT_FILE], heading="Generated files (PDM)")
        if st.button("Run PDM Again", key="rerun_pdm"):
            st.session_state.pdm_started = False
            st.session_state.pdm_done = False
            st.session_state.pdm_results = {}
            st.rerun()
        return

    if st.button("Run PDM", key="run_pdm", type="primary"):
        st.session_state.pdm_started = True

    if not st.session_state.pdm_started:
        st.info("Press Run PDM to view the portfolio diversification multiplier.")
        return

    if not os.path.exists(INPUT_MAIN_CSV):
        st.error('No instrument weights found. Set weights for your active instruments on the Settings tab first.')
        return

    weights_df = pd.read_csv(INPUT_MAIN_CSV)
    weights_map = dict(zip(weights_df.get('INSTRUMENT', []), weights_df.get('INSTRUMENT_WEIGHTS', [])))

    csvs_dictionary = {}
    control = {}
    missing_weights = []

    for file in os.listdir(input_folder):
        if not file.endswith('.csv'):
            continue
        instrument_name = file[:-4]
        weight = weights_map.get(instrument_name)
        if weight is None or pd.isna(weight):
            missing_weights.append(instrument_name)
            continue
        csvs_dictionary[instrument_name] = pd.read_csv(os.path.join(input_folder, file))
        control[instrument_name] = {'INSTRUMENT_WEIGHTS': weight}

    if missing_weights:
        st.warning(
            "Skipping instruments with no weight set: " + ", ".join(missing_weights) +
            ". Set their weights on the Settings tab to include them."
        )

    if not csvs_dictionary:
        st.error(
            "No active instrument has a weight set, so PDM can't be calculated. "
            "Go to the Settings tab to activate instruments and set their weights."
        )
        return

    # Point-in-time PDM first - what Position Sizing uses. Built before pdm_main, which re-indexes
    # the input tables in place.
    st.subheader("Point-in-time PDM (used by Position Sizing)")
    base_weights = {inst: control[inst]['INSTRUMENT_WEIGHTS'] for inst in csvs_dictionary}
    pdm_weekly, _ = pdm_and_weights(daily_returns_from_inputs(csvs_dictionary), base_weights)
    show_pdm_history(pdm_weekly)

    st.subheader("Full-history PDM (reference only)")
    st.caption("One correlation matrix over the whole history (dates every instrument shares). It uses "
               "future data, so Position Sizing no longer uses it; it's kept for comparison.")
    pdm_result = pdm_main(control, csvs_dictionary)
    st.success("PDM process complete.")
    st.write("PDM result:", pdm_result)
    st.metric("Full-history PDM (reference)", f"{pdm_result:.4f}")

    st.session_state.pdm_results = {"pdm_result": pdm_result, "pdm_weekly": pdm_weekly}
    st.session_state.pdm_done = True
    st.session_state.pdm_started = False

    show_generated_files([PDM_OUTPUT_FILE], heading="Generated files (PDM)")
