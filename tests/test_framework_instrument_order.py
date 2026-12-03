"""Position Sizing must not depend on the order instruments are listed in (input_main.csv /
the settings dict). Regression test for 2026-12-03: after MNQ -> NQ, input_main.csv was no longer
alphabetical and NG/NIY/NQ were handed each other's positions."""
import numpy as np
import pandas as pd
import pytest

from steps.p5_framework_one_function import framework_main

INSTRUMENTS = {
    # name: (point value = tick value / tick size, price level, daily move size)
    'AAA': (50.0, 4000.0, 30.0),
    'NG': (10000.0, 3.0, 0.08),
    'NQ': (20.0, 20000.0, 200.0),
}


def _make_inputs(tmp_path):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range('2024-01-01', periods=120)
    csvs, fm = {}, {}
    folder = tmp_path / 'combinedForecast'
    folder.mkdir()
    for name, (pv, level, move) in INSTRUMENTS.items():
        px = level + np.cumsum(rng.normal(0, move, len(dates)))
        csvs[name] = pd.DataFrame({
            'Date': dates.strftime('%d/%m/%Y'), 'PX_CLOSE_1D': px,
            'BID': px[-1], 'ASK': px[-1], 'EXECUTION_COST': 0.0, 'CLEARING_COST': 0.0,
        })
        pd.DataFrame({'Date': dates.strftime('%Y-%m-%d'),
                      'FinalForecast': np.clip(rng.normal(0, 10, len(dates)), -20, 20)}
                     ).to_csv(folder / f'{name}.csv', index=False)
        fm[name] = {'INSTRUMENT': name, 'INSTRUMENT_WEIGHTS': 1 / 3, 'POINT_VALUE': pv,
                    'TICK_VALUE': pv * 0.01, 'TICK_SIZE': 0.01, 'EXCHANGE_RATE': 1.0,
                    'QUOTE_CONVENTION': 'XXXUSD'}
    return csvs, fm, str(folder)


def _run(csvs, fm, folder, fm_order, csv_order):
    return framework_main({k: fm[k] for k in fm_order}, folder, {k: csvs[k] for k in csv_order},
                          2.0, '%d/%m/%Y', 10_000_000)


def test_results_do_not_depend_on_instrument_order(tmp_path):
    csvs, fm, folder = _make_inputs(tmp_path)
    alphabetical = _run(csvs, fm, folder, ['AAA', 'NG', 'NQ'], ['AAA', 'NG', 'NQ'])
    shuffled = _run(csvs, fm, folder, ['NQ', 'AAA', 'NG'], ['AAA', 'NG', 'NQ'])

    np.testing.assert_allclose(shuffled['AUM'], alphabetical['AUM'])
    for name in INSTRUMENTS:
        for col in ('alpha_target_pos', 'pnl_carried_forward', 'px_close'):
            np.testing.assert_allclose(shuffled[f'{name}_{col}'].astype(float),
                                       alphabetical[f'{name}_{col}'].astype(float), err_msg=f'{name}_{col}')

    # Each instrument's P&L is its own price change x point value x the position it held
    for name, (pv, _, _) in INSTRUMENTS.items():
        expected = shuffled[f'{name}_px_close'].diff() * pv * shuffled[f'{name}_alpha_current_pos'].astype(float)
        np.testing.assert_allclose(shuffled[f'{name}_pnl_carried_forward'].iloc[1:], expected.iloc[1:],
                                   rtol=1e-9, atol=1e-6)
