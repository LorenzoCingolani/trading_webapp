import numpy as np
import pandas as pd
import pytest

from p_pages.sharpe_ratio_page import portfolio_performance


def test_portfolio_performance_hand_checked():
    # AUM 100 -> 110 -> 99 -> 120: net returns +10%, -10%, +21.2121%; costs 1 per day after day 1.
    dates = pd.to_datetime(['2019-12-30', '2019-12-31', '2020-01-02', '2020-01-03'])
    aum = [100.0, 110.0, 99.0, 120.0]
    net = [0.0, 10.0, -11.0, 21.0]
    df = pd.DataFrame({'AUM': aum, 'total_pnl_today': net,
                       'total_pnl_carried_forward': [0.0, 11.0, -10.0, 22.0]}, index=dates)

    perf = portfolio_performance(df)
    curve, s = perf['curve'], perf['summary']

    expected_net = pd.Series([np.nan, 0.10, -0.10, 21.0 / 99.0])
    np.testing.assert_allclose(curve['net_return'], expected_net)
    np.testing.assert_allclose(curve['Drawdown'], [0.0, 0.0, -0.10, 0.0])
    r = expected_net.dropna()
    assert s['Sharpe (net)'] == pytest.approx(r.mean() / r.std() * 16)
    assert s['Max drawdown'] == pytest.approx(-0.10)
    assert s['End AUM'] == 120.0

    decades = perf['decades'].set_index('Decade')
    assert list(decades.index) == ['2010s', '2020s']
    # 2020s: two returns (-10%, +21.2%); its own drawdown starts from its first AUM (99)
    assert decades.loc['2020s', 'Max drawdown (within decade)'] == pytest.approx(0.0)
