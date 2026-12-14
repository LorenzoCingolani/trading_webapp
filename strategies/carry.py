import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
from . import save
from collections import namedtuple
import os
import streamlit as st
from steps.fx_utils import to_usd, DIRECT_QUOTE
from steps.returns import pct_returns_of


def _ewma_variance(sqreturns, decay):
    """variance[1] = sqreturns[1]; variance[i] = decay[i]*sqreturns[i] + (1-decay[i])*variance[i-1].
    Row 0 stays NaN. Same recursion as the old row-by-row data.loc loop (a NaN carries forward the
    same way), on numpy arrays - the .loc version took ~10s per instrument."""
    sq = np.asarray(sqreturns, dtype=float)
    a = np.asarray(decay, dtype=float)
    out = np.full(len(sq), np.nan)
    if len(sq) > 1:
        out[1] = sq[1]
        for i in range(2, len(sq)):
            out[i] = a[i] * sq[i] + (1 - a[i]) * out[i - 1]
    return out


def _running_sum_from_row1(values):
    """cum[1] = values[1]; cum[i] = values[i] + cum[i-1]. Row 0 stays NaN, and a NaN carries forward
    (unlike cumsum) - same as the old row-by-row data.loc loop."""
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) > 1:
        out[1] = v[1]
        for i in range(2, len(v)):
            out[i] = v[i] + out[i - 1]
    return out



def calc(Inst_name,data, exchange_rate=1.0, point_value=50, standard_cost=0.0,
          quote_convention=DIRECT_QUOTE, forecast_scalar=None):
    """forecast_scalar: None = fixed 30 (the old behaviour), or a Series by date (point-in-time
    pooled scalar from steps/forecast_scalars.py), applied by date."""
    if forecast_scalar is not None:
        from steps.forecast_scalars import parse_dates, scalar_on
        forecast_scalar = scalar_on(parse_dates(data['Date']), forecast_scalar, CARRY_FORECAST_SCALAR)

    #data=pd.read_csv(filename)

    data['exchange_rate'] = exchange_rate
    data['quote_convention'] = quote_convention
    data['point_value'] = point_value

    if ('investing_rate' in data.columns) and ('funding_rate' in data.columns):
        hout = carry_foreign(data, standard_cost)  # (no pooled scalar: not used by any input file)
    elif 'far' in data.columns:
        hout = carry_commodity(data, standard_cost, forecast_scalar)
    else:
        raise NameError(
            'Input file should include eith the column "far" or the columns '+
            '"investing_rate" and "funding_rate"')
    out_csv = os.path.join('DATA', 'output_instruments',f'{Inst_name}_{hout.name}.csv')
    out_plot = os.path.join('DATA', 'output_plots',f'{Inst_name}_{hout.name}.png')

    data.to_csv(out_csv)
    st.write(f"Saving results to {out_csv}")
    # show data with proper headers and size
    st.header(f"Carry Strategy Results for {Inst_name} Rows: {data.shape[0]} Columns: {data.shape[1]} data is")
    st.dataframe(data)
    
    plot_cum_series(np.arange(1,data.shape[0]+1), hout.cum_series, out_plot, Inst_name)

    return hout
  


def carry_foreign(data, standard_cost=0.0):

    ### create output
    hout=CARRYout()
    hout.TH=save.TimeHistory()
    hout.TH.st_dev=np.array(data['st_dev'])
    hout.px_close=np.array(data['near'])
    hout.TH.start_date=data.Date[0]

    data['stdev_lookback']=36
    stdev_lookback= data['stdev_lookback']
    data['stdev_decay']=2/(stdev_lookback+1)
    data['returns']=data['near'].diff()
    data.loc[data.index[0], 'returns'] = 0
    data['sqreturns']=data['returns']*data['returns']

    # Seed day 1's variance with its own observed sqreturns (same fix already applied in
    # strategies/ewma.py and carry_commodity() below) - the previous arbitrary constant (1.)
    # damped every subsequent value by a spurious factor that takes dozens of observations to
    # decay out, same bug already found and fixed elsewhere.
    data['variance'] = _ewma_variance(data['sqreturns'], data['stdev_decay'])

    # 'stdev' (no underscore) is the EWMA-decayed forecast-normalization volatility, kept
    # separate from 'st_dev' (the simple, non-decayed sizing volatility already in `data` from
    # the caller) - same naming split as carry_commodity(). Previously this overwrote 'st_dev',
    # which silently fed the decayed value into ICV/price_volatility_pct instead of the
    # intended simple one.
    data['stdev']=data['variance']**.5
    data['stdev_yearly']=data['stdev']*16
    data['price_diff'] = data['investing_rate']-data['funding_rate']
    data['raw_curry'] = data['price_diff'] / data['stdev_yearly']

    avg_abs_val_raw_curry = abs(data['raw_curry']).mean()
   # forecast_scalar = 10. / avg_abs_val_raw_curry
    forecast_scalar = 30

    data['forecast'] = forecast_scalar * data['raw_curry']
    data['capped_forecast']=data['forecast'].clip(-20,+20)


    # near_pct_change: the daily % return of the held position, saved as its own column for
    # validation. Files with current_price (back-adjusted, from tools/merge_near_far.py): adjusted
    # PX_CLOSE_1D change / held-contract price, so roll jumps don't count as returns. Older files
    # without it: near.pct_change() as before.
    data['near_pct_change'] = pct_returns_of(data, fallback_col='near')

    # forecast*returns: today's capped forecast x tomorrow's realized % price return of the
    # traded instrument - same shape as strategies/ewma.py's own forecast*returns
    # (capped_forecast * daily_return.shift(-1)), not the curve-implied net_exp_ret. No /10,
    # matching EWMA's convention (that belongs only to position sizing).
    data['forecast*returns'] = data['capped_forecast'] * data['near_pct_change'].shift(-1)

    # forecast_pct_return: consistently-defined percentage-return series used for rule
    # correlations (FDM) and Sharpe calcs across EVERY strategy (Carry and EWMA alike).
    # Yesterday's forecast (shift(1), no look-ahead) x today's realized % price return, divided
    # by 10 to match the position-sizing convention (subsystem_pos = vol_scalar *
    # capped_forecast / 10, "forecast of 10" = 1x normal position). Correlation/FDM/Sharpe/
    # Sortino are scale-invariant so the /10 makes no difference there, but it makes Mean Annual
    # Return/Std Dev/Drawdowns/Worst Day-Month truthful - without it they represent a fictitious
    # ~10x-overlevered version of the strategy nobody actually trades. Same convention as
    # EWMA's forecast_pct_return, just paired on the opposite row (yesterday's forecast x
    # today's return here, vs today's forecast x tomorrow's return in forecast*returns above -
    # both pair the same (forecast, next realized return), just dated on different rows).
    data['forecast_pct_return'] = (data['capped_forecast'].shift(1) / 10) * data['near_pct_change']

    data['cum_series'] = _running_sum_from_row1(data['forecast*returns'])

    #sr=yearly_mean/yearly_stdev
    cum_series_stdev= np.std(data['forecast*returns'])
    cum_series_mean=np.mean(data['forecast*returns'])
    cum_series_sr=cum_series_mean*(math.sqrt(252))/cum_series_stdev
    cum_series=data['cum_series']

    #carry['forecast*return'] = data['capped_forecast']*data['return'].shift(-1)

    # aum is deliberately FIXED throughout (not compounded off realised P&L) - this is a
    # standalone signal-evaluation backtest, sized at a constant 20%-of-aum daily cash vol
    # target the whole way. Isolates "is this signal good" from compounding/money-management
    # effects, so Carry is comparable to EWMA on a level footing. Compounding AUM belongs only
    # in the real fund-level simulation - steps/p5_framework_one_function.py::framework_main().
    aum=10000000
    data['1%_move'] = data['near']*0.01
    # data['point_value']=1/data['near']
    data['block_value']=data['1%_move']*data['point_value']

    # volatility: alias of st_dev (the "AA" input to price_volatility_pct below), saved under
    # this name too so the sizing volatility is labelled explicitly, not just as st_dev.
    data['volatility'] = data['st_dev']
    # price_volatility_pct: volatility expressed as a % of price (= AA/C*100) - same
    # formula/column name as strategies/ewma.py's price_volatility_pct, saved here too for
    # consistency.
    data['price_volatility_pct'] = (data['volatility'] / data['near'] * 100).round(2)
    data['ICV']=data['st_dev']*data['point_value']
    # data['exchange_rate'] = 1
    data['IVV']=to_usd(data['ICV'], data['exchange_rate'], data['quote_convention'])

    data['Daily_Cash_Vol_Tgt']=aum*.2/16

    # A day with zero volatility (e.g. SI 03/04/1980: limit moves of exactly 100 a day) can't be
    # sized: NaN -> no position that day, as in strategies/ewma.py and framework_main. Dividing
    # by 0 gave an infinite position and a NaN turnover (inf / inf).
    data['Volatility_Scalar']=data['Daily_Cash_Vol_Tgt']/data['IVV'].replace(0.0, np.nan)

    data['Subsystem_Pos']=(data['Volatility_Scalar']*data['forecast'])/10

    data['Current_pos'] = data['Subsystem_Pos'].shift()
    data['trades_needed']=data['Subsystem_Pos']-data['Current_pos']
    avg_abs_valtgtpos= abs(data['Current_pos']).mean()
    sum_abs_trades_needed= abs(data['trades_needed']).sum()
    years=data.shape[0] / 256
    trades_needed_yearly=sum_abs_trades_needed/years
    turnover=trades_needed_yearly/(2*avg_abs_valtgtpos)

    data['turnover'] = turnover
    data['standard_cost'] = standard_cost

    # saving
    hout.forecast_ret_sr=cum_series_sr
    hout.forecast_scalar=forecast_scalar
    hout.turnover=turnover
    hout.years=years
    hout.cum_series=np.array(cum_series[:])
    # Daily (not cumulative) forecast_pct_return, for cross-strategy correlation/FDM inputs
    # (main_analysis()'s ReturnSeriesList) - correlating cumulative equity curves instead of
    # daily observations produces misleadingly high, unstable correlations.
    hout.daily_forecast_pct_return=np.array(data['forecast_pct_return'])

    return hout


DEFAULT_ROLL_DISTANCE_YEARS = 1 / 12


def roll_distance(data):
    """Years between the near and far contracts = 1 / ROLLS_PER_YEAR (12 monthly, 4 quarterly),
    read from the input file's ROLLS_PER_YEAR column (first row, like the cost columns). Falls back
    to 1/12 when the column is missing/empty/non-positive - which is only right for monthly rolls."""
    if 'ROLLS_PER_YEAR' in data.columns:
        rolls = pd.to_numeric(data['ROLLS_PER_YEAR'], errors='coerce').iloc[0]
        if pd.notna(rolls) and rolls > 0:
            return 1.0 / float(rolls)
    return DEFAULT_ROLL_DISTANCE_YEARS


CARRY_FORECAST_SCALAR = 30.0
CARRY_SCALAR_WARMUP = 64  # raw values per instrument left out of the pooled scalar (vol warm-up)


def raw_carry(data) -> pd.Series:
    """Raw carry forecast (before its scalar) for a near/far input file, without modifying `data` -
    the same numbers carry_commodity() uses. steps/forecast_scalars.py pools these."""
    d = data.copy()
    _add_raw_carry_columns(d)
    return d['raw_carry']


def carry_commodity(data, standard_cost=0.0, forecast_scalar=None):
    """forecast_scalar: None = the fixed CARRY_FORECAST_SCALAR (the old behaviour), or an array
    with one scalar per row (point-in-time pooled scalar, steps/forecast_scalars.py)."""

    ### create output
    hout=CARRYout()
    hout.TH=save.TimeHistory()
    hout.TH.st_dev=np.array(data['st_dev'])
    hout.px_close=np.array(data['near'])
    hout.far=np.array(data['far'])
    hout.TH.start_date=data.Date[0]

    _add_raw_carry_columns(data)

    if forecast_scalar is None:
        forecast_scalar = CARRY_FORECAST_SCALAR
    data['forecast_scalar']=forecast_scalar

    data['forecast']= data['forecast_scalar']*data['raw_carry']
    data['capped_forecast']=data['forecast'].clip(-20,+20)
    forecast_scalar = float(np.ravel(forecast_scalar)[-1])  # latest, for the summary

    avg_abs_val_capped_forecast_carry = abs(data['capped_forecast']).mean()
    return _carry_commodity_rest(data, hout, forecast_scalar, avg_abs_val_capped_forecast_carry, standard_cost)


def _add_raw_carry_columns(data) -> None:
    data['stdev_lookback']=36
    stdev_lookback= data['stdev_lookback']
    data['stdev_decay']=2/(stdev_lookback+1)
    # Daily price changes for the carry volatility: from the back-adjusted PX_CLOSE_1D, so roll
    # jumps in raw 'near' don't inflate it (Carver: spread from raw prices, vol from adjusted).
    # The spread below still uses raw near - far.
    vol_price = data['PX_CLOSE_1D'] if 'PX_CLOSE_1D' in data.columns else data['near']
    data['returns'] = pd.to_numeric(vol_price, errors='coerce').diff()
    data.loc[data.index[0], 'returns'] = 0


    data['sqreturns']=data['returns']*data['returns']
    if 'ROLLS_PER_YEAR' not in data.columns:
        st.warning("ROLLS_PER_YEAR column not found in this instrument's input file - Carry assumes "
                   "monthly rolls (distance 1/12), which is wrong for quarterly-rolling instruments.")
    data['distance']=roll_distance(data)
    valid_prices = (data['near'] != 0) & (data['far'] != 0)
    # Carry = held (near) - later (far), as Carver (AFTS chapter10.calculate_annualised_carry:
    # PRICE - CARRY): contango (far > near) -> negative -> short, backwardation -> long. This was
    # far - near until 2026-12-03; the 49-year Norgate backtest showed that losing on 20 of 21
    # instruments (average carry Sharpe -0.36, worst in bonds and FX).
    data['price_diff'] = np.where(valid_prices, data['near'] - data['far'], 0.0)
    # Days with no far price (the next contract didn't trade, e.g. ZT before ~2008): keep the last
    # known spread instead of a NaN forecast - a NaN combined forecast sizes the position to 0, so
    # the backtest would close and reopen the whole position on missing data. Days before the first
    # far price stay NaN.
    data['price_diff'] = data['price_diff'].ffill()
    data['net_exp_ret']=data['price_diff']/data['distance']

    # Percentage equivalent of price_diff/net_exp_ret, kept as a companion column (same
    # preserve-and-add pattern as forecast_pct_return) - raw_carry/capped_forecast still build
    # from net_exp_ret unchanged, per the earlier deliberate decision to keep the carry signal
    # itself on the raw price basis.
    data['pct_diff'] = pd.Series(np.where(valid_prices, (data['near'] - data['far']) / data['near'], 0.0),
                                 index=data.index).ffill()
    data['pct_net_exp_ret'] = data['pct_diff'] / data['distance']

    data['stdev_decay']=2/(data['stdev_lookback']+1)
    data['variance'] = _ewma_variance(data['sqreturns'], data['stdev_decay'])
    data['stdev']=data['variance']**.5
    data['stdev_yearly']=data['stdev']*16 
    data['raw_carry']=data['net_exp_ret']/data['stdev_yearly']


def _carry_commodity_rest(data, hout, forecast_scalar, avg_abs_val_capped_forecast_carry, standard_cost):

    # near_pct_change: the daily % return of the held position, saved as its own column for
    # validation. Files with current_price (back-adjusted, from tools/merge_near_far.py): adjusted
    # PX_CLOSE_1D change / held-contract price, so roll jumps don't count as returns. Older files
    # without it: near.pct_change() as before.
    data['near_pct_change'] = pct_returns_of(data, fallback_col='near')

    # forecast*returns: today's capped forecast x tomorrow's realized % price return of the
    # traded instrument - same shape as strategies/ewma.py's own forecast*returns
    # (capped_forecast * daily_return.shift(-1)), not the curve-implied net_exp_ret/pct_net_exp_ret.
    # No /10, matching EWMA's convention (that belongs only to position sizing).
    data['forecast*returns'] = data['capped_forecast'] * data['near_pct_change'].shift(-1)

    # forecast_pct_return: consistently-defined percentage-return series used for rule
    # correlations (FDM) and Sharpe calcs across EVERY strategy (Carry and EWMA alike).
    # Yesterday's forecast (shift(1), no look-ahead) x today's realized % price return, divided
    # by 10 to match the position-sizing convention (subsystem_pos = vol_scalar *
    # capped_forecast / 10, "forecast of 10" = 1x normal position). Correlation/FDM/Sharpe/
    # Sortino are scale-invariant so the /10 makes no difference there, but it makes Mean Annual
    # Return/Std Dev/Drawdowns/Worst Day-Month truthful - without it they represent a fictitious
    # ~10x-overlevered version of the strategy nobody actually trades. Same convention as
    # EWMA's forecast_pct_return, just paired on the opposite row (yesterday's forecast x
    # today's return here, vs today's forecast x tomorrow's return in forecast*returns above -
    # both pair the same (forecast, next realized return), just dated on different rows).
    data['forecast_pct_return'] = (data['capped_forecast'].shift(1) / 10) * data['near_pct_change']

    # Forecast Return Shart-Ratio
    forecast_ret_stedv=np.std( data['forecast*returns'][1:-1].values )
    forecast_ret_mean=np.mean( data['forecast*returns'][1:-1].values )
    forecast_ret_sr=forecast_ret_mean*np.sqrt(252)/forecast_ret_stedv 

    #data['cum_series']=data n ['forecast*returns']+data['forecast*returns']
    data['cum_series_carry'] = _running_sum_from_row1(data['forecast*returns'])

    #sr=yearly_mean/yearly_stdev
    cum_series_stedv_carry= np.std(data['cum_series_carry'])*16
    cum_series_mean_carry=np.mean(data['cum_series_carry'])/2.9087
    cum_series_sr_carry=cum_series_mean_carry/cum_series_stedv_carry
    cum_series_carry=data['cum_series_carry']

    # aum is deliberately FIXED throughout (not compounded off realised P&L) - this is a
    # standalone signal-evaluation backtest, sized at a constant 20%-of-aum daily cash vol
    # target the whole way. Isolates "is this signal good" from compounding/money-management
    # effects, so Carry is comparable to EWMA on a level footing. Compounding AUM belongs only
    # in the real fund-level simulation - steps/p5_framework_one_function.py::framework_main().
    aum=10000000
    data['1%_move'] = data['near']*0.01
    # data['point_value']=1000
    data['block_value']=data['1%_move']*data['point_value']
    # volatility: alias of st_dev (the "AA" input to price_volatility_pct below), saved under
    # this name too so the sizing volatility is labelled explicitly, not just as st_dev.
    data['volatility'] = data['st_dev']
    # price_volatility_pct: volatility expressed as a % of price (= AA/C*100) - same
    # formula/column name as strategies/ewma.py's price_volatility_pct, saved here too for
    # consistency even though ICV below is computed directly from st_dev without this
    # intermediate step.
    data['price_volatility_pct'] = (data['volatility'] / data['near'] * 100).round(2)
    data['ICV']=data['st_dev']*data['point_value']
    # data['exchange_rate'] = 1
    data['IVV']=to_usd(data['ICV'], data['exchange_rate'], data['quote_convention'])
    data['Daily_Cash_Vol_Tgt']=aum*.2/16
    # A day with zero volatility (e.g. SI 03/04/1980: limit moves of exactly 100 a day) can't be
    # sized: NaN -> no position that day, as in strategies/ewma.py and framework_main. Dividing
    # by 0 gave an infinite position and a NaN turnover (inf / inf).
    data['Volatility_Scalar']=data['Daily_Cash_Vol_Tgt']/data['IVV'].replace(0.0, np.nan)
    data['Subsystem_Pos']=data['Volatility_Scalar']*data['capped_forecast']/10
    # answer = str(round(answer, 2))
    # breakout['Tgt_Pos'] =  round(breakout['Subsystem_Pos'], 3)
    data['Target_Pos'] = data['Subsystem_Pos'].round(decimals=0)
    data['Current_pos'] = data['Subsystem_Pos'].shift()
    data['trades_needed']=(data['Subsystem_Pos']-data['Current_pos']).round()


    # Carver's turnover formula: (sum(abs(trades_needed)) / years) / (2 * avg(abs(current_position)))
    carry_avg_abs_val_currentPos = abs(data['Current_pos']).mean() #denominator
    carry_sum_abs_tradesNeeded = abs(data['trades_needed']).sum() #numerator
    years = data.shape[0] / 256
    trades_needed_yearly = carry_sum_abs_tradesNeeded/years
    turnover_carry = trades_needed_yearly/(2*carry_avg_abs_val_currentPos)

    data['turnover'] = turnover_carry
    data['standard_cost'] = standard_cost

    # saving
    hout.avg_abs_val_capped_forecast=avg_abs_val_capped_forecast_carry
    hout.forecast_ret_sr=forecast_ret_sr
    hout.forecast_scalar=forecast_scalar
    hout.turnover=turnover_carry
    hout.years=years
    hout.cum_series=np.array(cum_series_carry[:])
    # Daily (not cumulative) forecast_pct_return, for cross-strategy correlation/FDM inputs
    # (main_analysis()'s ReturnSeriesList) - correlating cumulative equity curves instead of
    # daily observations produces misleadingly high, unstable correlations.
    hout.daily_forecast_pct_return=np.array(data['forecast_pct_return'])

    return hout








# def write_csv(Res,fname):
#     '''
#     write csv
#     '''

#     # open file
#     fout=open(fname,'w')
#     print('Saving into %s' %fname)

#     ### write scalar input
#     fout.write('CARRY'+'\n')

#     fout.write('AvgAbsFor' + ',%.4f'%Res.avg_abs_val_capped_forecast + '\n')
#     fout.write('ForecastReturnSR' + ',%.4f'%Res.forecast_ret_sr + '\n')
#     fout.write('Turnover' +',%.1f'%Res.turnover + '\n')
#     fout.write('ForecastScalar' +',%.4f'%Res.forecast_scalar + '\n')
#     fout.write('Years' + ',%d'%Res.years + '\n')
#     fout.write('CumSeriesLength' + ',%d'%Res.cum_series + '\n')


#     ### write results (array)
#     # check all series have the same length - raise error otherwise
#     Ncum=Res[5]

#     # convert arrays into matrloc (to facilitate writing)
#     M=np.array(Res[6])
#     # write line by line
#     for ii in range(Ncum):
#         fout.write( 'CumSeriesEntry%.5d' %(ii+1) )
#         fout.write(',%.4f'%M[ii] + '\n')
#     fout.close()


class CARRYout():
    '''
    Class specific to store EWMA data. requires MA parameter to be specified.
    '''
    def __init__(self):
        self.model='CARRY'
        self.name=self.model







def plot_cum_series(Days, CumSeries, figname, inst_name):
    with st.expander(f"Show Carry Cumulative Series Plot for {inst_name}", expanded=False):
        fig = plt.figure('Cum Series plot')
        ax = fig.add_subplot(111)
        ax.plot(Days, CumSeries)
        ax.set_xlabel('days')
        ax.set_ylabel('P & L')
        st.pyplot(fig)
        plt.close()
        # Optionally still save the figure if needed
        fig.savefig(figname)
    return



if __name__=='__main__':
    exchange_rate = 1.025
    point_value = 1250
    Res=calc(filename='./Files/all_in_1year/Instruments/ER1.csv', exchange_rate=exchange_rate, point_value=point_value)
