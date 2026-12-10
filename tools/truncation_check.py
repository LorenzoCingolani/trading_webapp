"""Full-pipeline truncation check: is the backtest point in time (no look-ahead)?

For each cut-off year it cuts every input instrument at 31 December of that year, runs the whole
pipeline (Strategy Analysis -> Combined Forecast -> Position Sizing, the same code and settings as
the app) on the cut data and on the full data, and checks that everything up to the cut-off is
identical: each EWMA speed's eligibility, every forecast and forecast scalar, the speed-combining
and EWMA+carry multipliers, the PDM, instrument weights, positions, trades and daily P&L. A value
that is NaN in one run only, a file or instrument present in one run only, or a missing date also
counts as a failure. If anything uses data from after a date, the cut run differs there.

HOW TO RUN (from the repo folder, in the trading_env Python):

    python tools/truncation_check.py --work C:/temp/trunc_check
    python tools/truncation_check.py --work C:/temp/trunc_check --cuts 1989 1999 2009 2019 --compare-only

- --work: folder for the runs (created; one sub-folder per run). Nothing under DATA/ is written.
- --cuts: cut-off years (default 1989 1999 2009 2019).
- --compare-only: reuse the runs already in --work, only compare.
The runs go in parallel; the full-history one takes ~15-20 minutes. Exit code 0 = all cut-offs pass.

Last result (2026-12-10, point-in-time EWMA, pooled scalars, 50/50): all four cut-offs identical.
The check flagged the old full-history EWMA speed multiplier when run on the code before that fix.
"""
import argparse
import glob
import logging
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-9  # relative tolerance; the runs are expected to agree exactly


# ---------------------------------------------------------------- one pipeline run (in a sub-folder)
def run_pipeline() -> None:
    """Run the app's pipeline in the current folder (which holds its own DATA/), as the pages do."""
    sys.path.insert(0, REPO)
    logging.disable(logging.WARNING)
    warnings.filterwarnings('ignore')
    from steps import p1_analysis
    from steps.p2_validation import validation_main
    from steps.p5_framework_one_function import framework_main
    from steps.pdm_dynamic import pdm_and_weights
    from steps.returns import current_price_of, pct_returns
    from steps.volatility import simple_price_volatility
    from p_pages.main_analysis_page import _calc_standard_cost

    # Strategy Analysis (p_pages/main_analysis_page.py)
    os.makedirs(os.path.join('DATA', 'output_instruments'), exist_ok=True)
    w = pd.read_csv(os.path.join('DATA', 'input_main', 'input_main.csv'))
    control = {r['INSTRUMENT']: {'INSTRUMENT_WEIGHTS': r['INSTRUMENT_WEIGHTS']} for _, r in w.iterrows()}
    csvs = {}
    folder = os.path.join('DATA', 'input_instruments')
    for f in sorted(os.listdir(folder)):
        if not f.endswith('.csv'):
            continue
        df = pd.read_csv(os.path.join(folder, f))
        df['st_dev'] = simple_price_volatility(df['PX_CLOSE_1D'])
        name = f[:-4]
        csvs[name] = df
        control.setdefault(name, {})
        control[name].update({
            'INSTRUMENT': name, 'CURRENCY': df['CRNCY'].iloc[0], 'EXCHANGE': df['EXCHANGE'].iloc[0],
            'SECTYPE': df['SECTYPE'].iloc[0], 'TICK_SIZE': df['TICK_SIZE'].iloc[0],
            'TICK_VALUE': df['TICK_VALUE'].iloc[0], 'POINT_VALUE': df['POINT_VALUE'].iloc[0],
            'CONTRACT_VALUE': (df['current_price'].dropna().iloc[-1] if 'current_price' in df.columns
                               else df['PX_CLOSE_1D'].iloc[0]) * df['POINT_VALUE'].iloc[0],
            'EXCHANGE_RATE': df['Exchange rate'].iloc[0],
            'QUOTE_CONVENTION': df['QUOTE_CONVENTION'].iloc[0] if 'QUOTE_CONVENTION' in df.columns else 'XXXUSD',
            'STANDARD_COST': _calc_standard_cost(df, df['POINT_VALUE'].iloc[0]),
        })
    p1_analysis.main_analysis(control, csvs, ['EWMA', 'CARRY'])
    control_csv = os.path.join('DATA', 'output_instruments', 'control_output.csv')
    pd.DataFrame([{'INSTRUMENT': k, **v} for k, v in control.items()]).to_csv(control_csv, index=False)
    print('strategy analysis done', flush=True)

    # Combined Forecast (p_pages/validation_page.py)
    ctl = {}
    for _, row in pd.read_csv(control_csv).iterrows():
        v = row.drop(labels=['INSTRUMENT']).to_dict()
        v['INSTRUMENT'] = row['INSTRUMENT']
        ctl[row['INSTRUMENT']] = v
    validation_main(list(csvs), ctl, -1, os.path.join('DATA', 'output_instruments'))
    print('combined forecast done', flush=True)

    # Position Sizing (p_pages/forecast_page.py): point-in-time PDM and instrument weights
    weights = dict(zip(w.INSTRUMENT, w.INSTRUMENT_WEIGHTS))
    sized = {k: v for k, v in csvs.items() if k in ctl and k in weights
             and os.path.exists(os.path.join('DATA', 'combinedForecast', f'{k}.csv'))}
    rets = {}
    for k, d in sized.items():
        d2 = d.copy()
        d2['Date'] = pd.to_datetime(d2['Date'], format='%d/%m/%Y')
        d2 = d2.set_index('Date')
        held = current_price_of(d2)
        rets[k] = pct_returns(d2['PX_CLOSE_1D'], d2['PX_CLOSE_1D'] if held is None else held)
    pdm, wts = pdm_and_weights(pd.concat(rets.values(), axis=1, keys=rets.keys()).sort_index(),
                               {k: weights[k] for k in sized})
    orders = framework_main({k: dict(v) for k, v in ctl.items()}, os.path.join('DATA', 'combinedForecast'),
                            {k: v.copy() for k, v in sized.items()}, pdm['PDM'], '%d/%m/%Y', 10_000_000,
                            instrument_weights=wts)
    orders.to_csv('orders.csv')
    print('position sizing done', flush=True)


# ---------------------------------------------------------------- set up and launch the runs
def make_run_folder(run_dir: str, cut) -> None:
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    data = os.path.join(run_dir, 'DATA')
    os.makedirs(os.path.join(data, 'output_plots'))
    os.makedirs(os.path.join(data, 'input_instruments'))
    shutil.copytree(os.path.join(REPO, 'DATA', 'input_main'), os.path.join(data, 'input_main'))
    shutil.copy(os.path.join(REPO, 'DATA', 'instrument_settings.csv'), data)
    src = os.path.join(REPO, 'DATA', 'input_instruments')
    for f in os.listdir(src):
        if not f.endswith('.csv'):
            continue
        d = pd.read_csv(os.path.join(src, f))
        if cut is not None:
            d = d[pd.to_datetime(d['Date'], format='%d/%m/%Y') <= f'{cut}-12-31']
        if len(d):
            d.to_csv(os.path.join(data, 'input_instruments', f), index=False)


def launch_runs(work: str, cuts: list[int]) -> None:
    runs = {'full': None, **{str(c): c for c in cuts}}
    procs = {}
    for name, cut in runs.items():
        run_dir = os.path.join(work, f'run_{name}')
        make_run_folder(run_dir, cut)
        log = open(os.path.join(run_dir, 'log.txt'), 'w')
        procs[name] = (subprocess.Popen([sys.executable, '-W', 'ignore', os.path.abspath(__file__), '--run-pipeline'],
                                        cwd=run_dir, stdout=log, stderr=subprocess.STDOUT), log)
        print(f'started run {name}' + (f' (data to {cut}-12-31)' if cut else ' (full history)'), flush=True)
    failed = []
    for name, (p, log) in procs.items():
        p.wait()
        log.close()
        print(f'run {name} finished (exit {p.returncode})', flush=True)
        if p.returncode:
            failed.append(name)
    if failed:
        sys.exit(f'runs failed: {failed} - see log.txt in their folders under {work}')


# ---------------------------------------------------------------- comparison
def _dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    d = pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce')
    if d.isna().all():
        d = pd.to_datetime(df['Date'], errors='coerce')
    return pd.DatetimeIndex(d)


def compare(work: str, cut: int) -> list[str]:
    end = pd.Timestamp(f'{cut}-12-31')
    full, part = os.path.join(work, 'run_full'), os.path.join(work, f'run_{cut}')
    problems = []

    def check(label, a: pd.Series, b: pd.Series):
        a, b = a[a.index <= end], b[b.index <= end]
        if not a.index.equals(b.index):
            problems.append(f'{label}: dates differ (full run {len(a)}, cut run {len(b)})')
            idx = a.index.intersection(b.index)
            a, b = a.reindex(idx), b.reindex(idx)
        if a.dtype == bool or b.dtype == bool or a.dtype == object or b.dtype == object:
            n = int((a.astype(str) != b.astype(str)).sum())
            if n:
                problems.append(f'{label}: {n} values differ')
            return
        a, b = pd.to_numeric(a, errors='coerce'), pd.to_numeric(b, errors='coerce')
        nan_only_one = int((a.isna() != b.isna()).sum())
        diff = (a - b).abs()
        bad = int((diff / np.maximum(1.0, a.abs()) > TOL).sum())
        if nan_only_one:
            problems.append(f'{label}: {nan_only_one} dates NaN in one run only')
        if bad:
            problems.append(f'{label}: {bad} values differ, max abs diff {diff.max():.4g}')

    # 1. Strategy Analysis outputs
    of, op = os.path.join(full, 'DATA', 'output_instruments'), os.path.join(part, 'DATA', 'output_instruments')
    insts = {f[:-4] for f in os.listdir(os.path.join(part, 'DATA', 'input_instruments'))}
    files_full = {os.path.basename(p) for p in glob.glob(os.path.join(of, '*.csv'))
                  if os.path.basename(p).split('_')[0] in insts} - {'control_output.csv'}
    files_part = {os.path.basename(p) for p in glob.glob(os.path.join(op, '*.csv'))} - {'control_output.csv'}
    for n in sorted(files_part - files_full):
        problems.append(f'{n}: only in the cut run')
    for n in sorted(files_full - files_part):
        a = pd.read_csv(os.path.join(of, n))
        if 'eligible' in a and not a.loc[(_dates(a) <= end), 'eligible'].astype(str).eq('True').any():
            continue  # an EWMA speed never eligible before the cut is correctly absent from the cut run
        problems.append(f'{n}: only in the full run')
    cols = ['capped_forecast', 'forecast_scalar', 'eligible', 'fdm', 'n_speeds_combined',
            'forecast_pct_return', 'turnover_to_date', 'standard_cost_by_date']
    for n in sorted(files_full & files_part):
        a, b = pd.read_csv(os.path.join(of, n)), pd.read_csv(os.path.join(op, n))
        a.index, b.index = _dates(a), _dates(b)
        for c in cols + [c for c in a.columns if c.startswith('weight_EWMA')]:
            if c in a.columns and c in b.columns:
                check(f'{n}/{c}', a[c], b[c])
            elif c in a.columns or c in b.columns:
                problems.append(f'{n}/{c}: column in one run only')
    scal = os.path.join('ewma_diagnostics', 'pooled_forecast_scalars.csv')
    sa = pd.read_csv(os.path.join(of, scal), index_col=0, parse_dates=True)
    sb = pd.read_csv(os.path.join(op, scal), index_col=0, parse_dates=True)
    for c in sa.columns:
        check(f'pooled_forecast_scalars/{c}', sa[c], sb[c])

    # 2. Combined Forecast
    for p in sorted(glob.glob(os.path.join(part, 'DATA', 'combinedForecast', '*.csv'))):
        n = os.path.basename(p)
        q = os.path.join(full, 'DATA', 'combinedForecast', n)
        if not os.path.exists(q):
            problems.append(f'combinedForecast/{n}: only in the cut run')
            continue
        a, b = pd.read_csv(q), pd.read_csv(p)
        a.index, b.index = pd.to_datetime(a['Date']), pd.to_datetime(b['Date'])
        for c in a.columns.drop('Date'):
            if c in b.columns:
                check(f'combinedForecast/{n}/{c}', a[c], b[c])
            else:
                problems.append(f'combinedForecast/{n}/{c}: column only in the full run')

    # 3. Position Sizing
    oa = pd.read_csv(os.path.join(full, 'orders.csv'), index_col=0, parse_dates=True, low_memory=False)
    ob = pd.read_csv(os.path.join(part, 'orders.csv'), index_col=0, parse_dates=True, low_memory=False)
    ia = {c[:-len('_alpha_current_pos')] for c in oa.columns if c.endswith('_alpha_current_pos')}
    ib = {c[:-len('_alpha_current_pos')] for c in ob.columns if c.endswith('_alpha_current_pos')}
    for i in sorted(ib - ia):
        problems.append(f'orders: {i} only in the cut run')
    for i in sorted(ia - ib):
        if oa.loc[oa.index <= end, f'{i}_alpha_current_pos'].fillna(0).abs().sum() > 0:
            problems.append(f'orders: {i} held positions before the cut but is missing from the cut run')
    per_inst = ['alpha_forecast', 'alpha_target_pos', 'alpha_current_pos', 'alpha_trades_needed',
                'instrument_weight', 'optimal_pos', 'vol_scalar', 'pnl_intraday_trades', 'pnl_carried_forward']
    for i in sorted(ia & ib):
        for c in per_inst:
            k = f'{i}_{c}'
            if k in oa.columns:
                check(f'orders/{k}', oa[k], ob[k])
    for c in ['total_pnl_today', 'total_pnl_intraday_trades', 'total_pnl_carried_forward', 'PDM', 'AUM']:
        check(f'orders/{c}', oa[c], ob[c])
    print(f'cut {cut}: {len(files_full & files_part)} strategy files, {len(ia & ib)} instruments, '
          f'{int((oa.index <= end).sum())} dates compared')
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', help='folder for the runs (not under DATA/)')
    ap.add_argument('--cuts', type=int, nargs='+', default=[1989, 1999, 2009, 2019])
    ap.add_argument('--compare-only', action='store_true')
    ap.add_argument('--run-pipeline', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.run_pipeline:
        run_pipeline()
        return
    if not args.work:
        ap.error('--work is required')
    work = os.path.abspath(args.work)
    if os.path.commonpath([work, os.path.join(REPO, 'DATA')]) == os.path.join(REPO, 'DATA'):
        ap.error('--work must not be inside DATA/')
    os.makedirs(work, exist_ok=True)
    if not args.compare_only:
        launch_runs(work, args.cuts)
    all_ok = True
    for cut in args.cuts:
        problems = compare(work, cut)
        if problems:
            all_ok = False
            print(f'  FAIL - {len(problems)} problems:')
            for p in problems[:40]:
                print('   ', p)
            if len(problems) > 40:
                print(f'    ... and {len(problems) - 40} more')
        else:
            print('  PASS - identical up to the cut-off')
    print('ALL CUT-OFFS PASS' if all_ok else 'SOME CUT-OFFS FAIL')
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
