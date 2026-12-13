"""EWMA/carry weight sweep: rerun Combined Forecast and Position Sizing with different rule splits.

For each EWMA weight given (carry = 1 - EWMA weight) this runs, in its own process:
  Combined Forecast  - steps/p2_validation.validation_main with STRATEGY_WEIGHTS set to that split,
                       on the Strategy Analysis outputs already in DATA/output_instruments
                       (those don't depend on the rule weights, so Strategy Analysis isn't rerun);
  Position Sizing    - the same steps as p_pages/forecast_page.py: point-in-time PDM and instrument
                       weights, framework_main, $10m starting AUM.

Each sweep is a BATCH in its own new folder, DATA/robustness/sweep/batches/<start time>/, one
sub-folder per split (combinedForecast/, orders.csv, log.txt, meta.json) and batch.json. The
Robustness page shows only the PUBLISHED batch, named in DATA/robustness/sweep/published.json.
A new batch is published only when every split in it finished successfully; until then, and if
any split fails, the previous published results stay in place and on the page. After a new batch
is published, older published batches are deleted (failed batches are kept for their logs).

The app's own DATA/combinedForecast and DATA/order_folder are not touched, and the default split
in steps/p2_validation.STRATEGY_WEIGHTS (50/50) is not changed.

HOW TO RUN (from the repo folder, in the trading_env Python), or press the button on the
Robustness page:

    python tools/weight_sweep.py --ewma 0.6 0.5 0.4

The splits run in parallel; the batch takes roughly as long as the two pages together.
"""
import argparse
import datetime as dt
import json
import logging
import os
import shutil
import subprocess
import sys
import traceback
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from steps.robustness import (BATCH_FILE, PUBLISHED_FILE, batch_folder_root, published_batch,  # noqa: E402
                              read_json, sweep_label, sweep_name, write_json)

SWEEP_ROOT = os.path.join(REPO, 'DATA', 'robustness', 'sweep')
DATE_FORMAT = '%d/%m/%Y'
AUM = 10_000_000

# Only these columns of framework_main's output are kept (the Robustness page and later checks
# need nothing else; the full file is ~90 MB per run).
_KEEP_TOTALS = ['AUM', 'PDM', 'total_pnl_today', 'total_pnl_carried_forward', 'total_pnl_intraday_trades',
                'cash_interest']
_KEEP_SUFFIXES = ['_alpha_forecast', '_alpha_current_pos', '_alpha_trades_needed', '_instrument_weight',
                  '_pnl_intraday_trades', '_pnl_carried_forward']


def _now() -> str:
    return dt.datetime.now().isoformat(timespec='seconds')


def _update(path: str, **updates) -> None:
    meta = read_json(path) or {}
    meta.update(updates)
    write_json(path, meta)


def _git_commit() -> str:
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'steps', 'strategies', 'p_pages', 'tools'],
                               cwd=REPO, capture_output=True, text=True)
        changed = [l for l in dirty.stdout.splitlines() if not l.endswith('.pyc')]
        return out.stdout.strip() + (' + uncommitted changes' if changed else '')
    except OSError:
        return 'unknown'


# ---------------------------------------------------------------- one split
def run_one(ewma_weight: float, folder: str) -> None:
    """One split, into folder; run with the repo folder as the working folder."""
    logging.disable(logging.WARNING)
    warnings.filterwarnings('ignore')
    import pandas as pd
    import steps.p2_validation as p2
    from steps.app_settings import get_setting
    from steps.p5_framework_one_function import framework_main
    from steps.pdm_dynamic import daily_returns_from_inputs, pdm_and_weights, save_history

    meta_path = os.path.join(folder, 'meta.json')
    forecast_folder = os.path.join(folder, 'combinedForecast')
    output_instruments = os.path.join('DATA', 'output_instruments')
    control_csv = os.path.join(output_instruments, 'control_output.csv')
    weights = {'EWMA_combined': ewma_weight, 'CARRY': round(1.0 - ewma_weight, 10)}
    _update(meta_path, status='running', ewma_weight=ewma_weight, carry_weight=weights['CARRY'],
            label=sweep_label(ewma_weight), started=_now(), pid=os.getpid(), code_version=_git_commit(),
            strategy_analysis_outputs=dt.datetime.fromtimestamp(os.path.getmtime(control_csv)).isoformat(timespec='seconds'))
    try:
        # Combined Forecast (p_pages/validation_page.py)
        control = {}
        for _, row in pd.read_csv(control_csv).iterrows():
            v = row.drop(labels=['INSTRUMENT']).to_dict()
            v['INSTRUMENT'] = row['INSTRUMENT']
            control[row['INSTRUMENT']] = v
        input_folder = os.path.join('DATA', 'input_instruments')
        names = [f[:-4] for f in os.listdir(input_folder) if f.endswith('.csv')]
        p2.STRATEGY_WEIGHTS = weights
        p2.validation_main(names, control, get_setting('validation_sample_size', -1), output_instruments,
                           output_dir=forecast_folder)
        print('combined forecast done', flush=True)

        # Position Sizing (p_pages/forecast_page.py)
        w = pd.read_csv(os.path.join('DATA', 'input_main', 'input_main.csv'))
        current_weights = dict(zip(w['INSTRUMENT'], w['INSTRUMENT_WEIGHTS']))
        for inst in control:
            if inst in current_weights:
                control[inst]['INSTRUMENT_WEIGHTS'] = current_weights[inst]
        csvs = {n: pd.read_csv(os.path.join(input_folder, f'{n}.csv')) for n in names if n in control}
        left_out = sorted(n for n in csvs if not os.path.exists(os.path.join(forecast_folder, f'{n}.csv')))
        csvs = {k: v for k, v in csvs.items() if k not in left_out}
        base_weights = {i: control[i].get('INSTRUMENT_WEIGHTS') for i in csvs}
        missing = [i for i, x in base_weights.items() if x is None or pd.isna(x)]
        if missing:
            raise ValueError(f'no instrument weight for {missing}')
        pdm_weekly, weights_weekly = pdm_and_weights(daily_returns_from_inputs(csvs, DATE_FORMAT), base_weights)
        save_history(pdm_weekly, weights_weekly, folder)
        orders = framework_main(control, forecast_folder, csvs, pdm_weekly['PDM'], DATE_FORMAT, AUM,
                                is_markov=False, instrument_weights=weights_weekly)
        keep = [c for c in orders.columns if c in _KEEP_TOTALS or any(c.endswith(s) for s in _KEEP_SUFFIXES)]
        orders[keep].to_csv(os.path.join(folder, 'orders.csv'))
        print('position sizing done', flush=True)
        _update(meta_path, status='done', finished=_now(), instruments=len(csvs), left_out=left_out)
    except BaseException:
        traceback.print_exc()
        _update(meta_path, status='failed', finished=_now())
        raise


def _split_command(ewma_weight: float, folder: str) -> list[str]:
    return [sys.executable, '-W', 'ignore', os.path.abspath(__file__), '--run-one', str(ewma_weight), '--folder', folder]


# ---------------------------------------------------------------- one batch (all splits)
def run_batch(batch_dir: str, ewma_weights: list[float], sweep_root: str = SWEEP_ROOT,
              split_command=_split_command) -> bool:
    """Run every split of a batch in parallel, wait, and publish the batch only if all of them
    finished successfully (exit code 0, status 'done' and an orders.csv). Returns True if published.
    split_command(ewma_weight, split_folder) gives the command line for one split."""
    batch_file = os.path.join(batch_dir, BATCH_FILE)
    _update(batch_file, status='running', coordinator_pid=os.getpid())
    procs = {}
    for we in ewma_weights:
        folder = os.path.join(batch_dir, sweep_name(we))
        os.makedirs(folder, exist_ok=True)
        write_json(os.path.join(folder, 'meta.json'), {'status': 'starting', 'ewma_weight': we,
                                                       'carry_weight': round(1.0 - we, 10),
                                                       'label': sweep_label(we), 'started': _now()})
        with open(os.path.join(folder, 'log.txt'), 'w') as log:
            procs[we] = (subprocess.Popen(split_command(we, folder), cwd=REPO, stdout=log, stderr=subprocess.STDOUT),
                         folder)
    failed = []
    for we, (p, folder) in procs.items():
        code = p.wait()
        meta = read_json(os.path.join(folder, 'meta.json')) or {}
        if code != 0 or meta.get('status') != 'done' or not os.path.exists(os.path.join(folder, 'orders.csv')):
            failed.append(sweep_label(we))
            if meta.get('status') != 'failed':
                _update(os.path.join(folder, 'meta.json'), status='failed', finished=_now(), exit_code=code)
    if failed:
        _update(batch_file, status='failed', finished=_now(), failed_splits=failed)
        return False
    publish(batch_dir, sweep_root)
    return True


def publish(batch_dir: str, sweep_root: str = SWEEP_ROOT) -> None:
    """Point published.json at this batch (one atomic file replace), then delete the batches that
    were published before it."""
    _update(os.path.join(batch_dir, BATCH_FILE), status='published', finished=_now())
    write_json(os.path.join(sweep_root, PUBLISHED_FILE),
               {'batch': os.path.basename(batch_dir), 'published': _now()})
    root = batch_folder_root(sweep_root)
    for name in os.listdir(root):
        other = os.path.join(root, name)
        if name == os.path.basename(batch_dir) or not os.path.isdir(other):
            continue
        if (read_json(os.path.join(other, BATCH_FILE)) or {}).get('status') == 'published':
            shutil.rmtree(other, ignore_errors=True)


def new_batch(ewma_weights: list[float], sweep_root: str = SWEEP_ROOT) -> str:
    """Create the folder of a new batch (never an existing one) and its batch.json."""
    root = batch_folder_root(sweep_root)
    os.makedirs(root, exist_ok=True)
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    name, k = stamp, 1
    while os.path.exists(os.path.join(root, name)):
        k += 1
        name = f'{stamp}_{k}'
    batch_dir = os.path.join(root, name)
    os.makedirs(batch_dir)
    write_json(os.path.join(batch_dir, BATCH_FILE), {
        'status': 'starting', 'ewma_weights': list(ewma_weights), 'started': _now(),
        'previous_published': (published_batch(sweep_root) or {}).get('batch')})
    return batch_dir


def launch(ewma_weights: list[float], wait: bool = False, sweep_root: str = SWEEP_ROOT) -> str:
    """Start a new batch in a background process (detached, so it carries on if the app page is
    closed or reruns). Returns the batch folder."""
    batch_dir = new_batch(ewma_weights, sweep_root)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    cmd = [sys.executable, '-W', 'ignore', os.path.abspath(__file__), '--batch', batch_dir,
           '--ewma', *[str(w) for w in ewma_weights]]
    with open(os.path.join(batch_dir, 'coordinator_log.txt'), 'w') as log:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    if wait and p.wait() != 0:
        sys.exit(f'batch not published - see the logs in {batch_dir}')
    return batch_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ewma', type=float, nargs='+', default=[0.6, 0.5, 0.4], help='EWMA weights (carry = 1 - EWMA)')
    ap.add_argument('--run-one', type=float, help=argparse.SUPPRESS)
    ap.add_argument('--folder', help=argparse.SUPPRESS)
    ap.add_argument('--batch', help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.chdir(REPO)
    if args.run_one is not None:
        run_one(args.run_one, args.folder)
        return
    if any(not 0.0 <= w <= 1.0 for w in args.ewma):
        ap.error('EWMA weights must be between 0 and 1')
    if args.batch:
        try:
            ok = run_batch(args.batch, args.ewma)
        except BaseException:
            traceback.print_exc()
            _update(os.path.join(args.batch, BATCH_FILE), status='failed', finished=_now())
            raise
        print('published' if ok else 'NOT published - a split failed; previous results kept', flush=True)
        sys.exit(0 if ok else 1)
    batch_dir = launch(args.ewma, wait=True)
    print('published:', batch_dir)


if __name__ == '__main__':
    main()
