"""Position Sizing buffering (steps/p5_framework_one_function.BUFFER_SIZE) against Carver's own
afts_code chapter8.apply_buffer, and buffer 0 = the previous trade-to-rounded-target behaviour."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

from steps.p5_framework_one_function import framework_main
from test_framework_instrument_order import INSTRUMENTS, _make_inputs  # same tests/ folder

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'chapters'))
try:
    from chapter8 import apply_buffer  # Carver's code imports its siblings by bare name
except ImportError:  # chapters/ (third-party) not present: skip only the comparison with Carver
    apply_buffer = None


def _run(tmp_path, buffer_size):
    csvs, fm, folder = _make_inputs(tmp_path)
    return framework_main(fm, folder, csvs, 2.0, '%d/%m/%Y', 10_000_000, buffer_size=buffer_size)


def test_buffer_zero_trades_to_rounded_optimal(tmp_path):
    out = _run(tmp_path, 0.0)
    for name in INSTRUMENTS:
        optimal = out[f'{name}_optimal_pos'].astype(float)
        expected = optimal.round().fillna(0)
        np.testing.assert_array_equal(out[f'{name}_alpha_target_pos'].astype(float), expected, err_msg=name)


@pytest.mark.skipif(apply_buffer is None, reason="chapters/ (Carver's afts_code) not present")
def test_buffer_matches_carver_apply_buffer(tmp_path):
    out = _run(tmp_path, 0.10)
    for name in INSTRUMENTS:
        optimal = out[f'{name}_optimal_pos'].astype(float).reset_index(drop=True)
        lower = out[f'{name}_buffer_lower'].astype(float).reset_index(drop=True)
        upper = out[f'{name}_buffer_upper'].astype(float).reset_index(drop=True)
        target = out[f'{name}_alpha_target_pos'].astype(float).reset_index(drop=True)
        start = int(optimal.first_valid_index())  # before that there's no vol yet -> position 0
        assert (target.iloc[:start] == 0).all()
        # Carver starts from the first optimal position; ours starts from 0 and moves to the nearest
        # edge, so compare from the day after both have the same position.
        carver = apply_buffer(optimal.iloc[start:].reset_index(drop=True),
                              upper.iloc[start:].reset_index(drop=True),
                              lower.iloc[start:].reset_index(drop=True))
        ours = target.iloc[start:].reset_index(drop=True)
        same = np.flatnonzero(ours.to_numpy() == carver.to_numpy())
        assert len(same), name
        k = same[0]
        np.testing.assert_array_equal(ours.iloc[k:].to_numpy(), carver.iloc[k:].to_numpy(), err_msg=name)
        # and always inside the zone
        assert ((target.iloc[start:] >= lower.iloc[start:]) & (target.iloc[start:] <= upper.iloc[start:])).all()


def test_buffer_reduces_trading(tmp_path):
    (tmp_path / 'a').mkdir(), (tmp_path / 'b').mkdir()
    no_buffer = _run(tmp_path / 'a', 0.0)
    buffered = _run(tmp_path / 'b', 0.10)  # same inputs (fixed random seed)
    for name in INSTRUMENTS:
        col = f'{name}_alpha_trades_needed'
        assert buffered[col].abs().sum() < no_buffer[col].abs().sum(), name
