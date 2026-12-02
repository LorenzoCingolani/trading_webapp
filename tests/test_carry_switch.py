import os

import pandas as pd
import pytest

from steps.p1_analysis import INSTRUMENT_SETTINGS, instruments_without_carry


def test_reads_n_flags(tmp_path):
    p = tmp_path / 'settings.csv'
    pd.DataFrame({'file_name': ['ES', 'NG', 'ZC', 'GC'],
                  'USE_CARRY': ['Y', 'N', ' no ', 'y']}).to_csv(p, index=False)
    assert instruments_without_carry(str(p)) == {'NG', 'ZC'}


def test_missing_file_or_column_means_carry_on(tmp_path):
    assert instruments_without_carry(str(tmp_path / 'missing.csv')) == set()
    p = tmp_path / 'old.csv'
    pd.DataFrame({'file_name': ['ES'], 'spread_ticks': [1]}).to_csv(p, index=False)
    assert instruments_without_carry(str(p)) == set()


@pytest.mark.skipif(not os.path.exists(INSTRUMENT_SETTINGS), reason='no DATA/instrument_settings.csv (e.g. code-only copy)')
def test_project_settings():
    assert {'NG', 'HO', 'ZC', 'ZS', 'ZW', 'SB', 'LE'} <= instruments_without_carry()
    assert not {'ES', 'ZN', '6E', 'GC', 'CL'} & instruments_without_carry()
