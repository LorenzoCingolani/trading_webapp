import pandas as pd
import pytest

from p_pages.sharpe_ratio_page import _portfolio_turnover_from_orders


def test_portfolio_turnover_hand_checked():
    # A: idle for 2 days, then from its first trade: positions 0,10,10,0 (|trades| 10+0+10 = 20)
    #    over 4 days -> 20 / (4/256) = 1280, / (2 x mean|pos| 5) = 128
    # B: trades from day 1: positions 0,4,4,4,4,4 (|trades| 4) over 6 days -> 4 / (6/256) / (2 x 20/6) = 25.6
    df = pd.DataFrame({
        'A_alpha_current_pos':   [0, 0, 0, 10, 10, 0],
        'A_alpha_trades_needed': [0, 0, 10, 0, -10, 0],
        'B_alpha_current_pos':   [0, 4, 4, 4, 4, 4],
        'B_alpha_trades_needed': [4, 0, 0, 0, 0, 0],
    })
    assert _portfolio_turnover_from_orders(df, {'A': 0.5}) == pytest.approx(128)
    assert _portfolio_turnover_from_orders(df, {'B': 0.5}) == pytest.approx(25.6)
    assert _portfolio_turnover_from_orders(df, {'A': 0.25, 'B': 0.75}) == pytest.approx(0.25 * 128 + 0.75 * 25.6)
    assert _portfolio_turnover_from_orders(df, {'A': 0.5, 'MISSING': 0.5}) == pytest.approx(128)
