import os

import numpy as np
import pandas as pd
import streamlit as st

from steps import robustness as rb
from steps.pipeline_info import show_source_paths, show_step_explanation

ORDER_FOLDER = os.path.join('DATA', 'order_folder')
ROBUSTNESS_FOLDER = os.path.join('DATA', 'robustness')
SWEEP_FOLDER = os.path.join(ROBUSTNESS_FOLDER, 'sweep')
CACHE_FOLDER = os.path.join(ROBUSTNESS_FOLDER, 'cache')
SWEEP_WEIGHTS = [0.6, 0.5, 0.4]  # EWMA weight; carry = 1 - EWMA


# ---------------------------------------------------------------- cached calculations
# Keyed on the file's path and modification time, so a rerun of a run is picked up.
def _mtime(path: str) -> float:
    return os.path.getmtime(path)


@st.cache_data(show_spinner=False, max_entries=20)
def _load(path: str, mtime: float):
    return rb.read_run_cached(path, CACHE_FOLDER)


@st.cache_data(show_spinner=False, max_entries=20)
def _cash_label(path: str, mtime: float) -> str:
    return rb.cash_label(_load(path, mtime)[0])


@st.cache_data(show_spinner=False, max_entries=20)
def _yearly(path: str, mtime: float) -> pd.DataFrame:
    daily, inst_year = _load(path, mtime)
    return rb.yearly_table(daily, inst_year)


@st.cache_data(show_spinner=False, max_entries=20)
def _periods(path: str, mtime: float) -> pd.DataFrame:
    daily, inst_year = _load(path, mtime)
    key = rb.file_key(path, extra=f'periods|v{rb.CACHE_VERSION}|{rb.N_BOOT}|{rb.MEAN_BLOCK}|{rb.SEED}')
    return rb.cached_frame(CACHE_FOLDER, key, lambda: rb.period_summary(daily, inst_year))


@st.cache_data(show_spinner=False, max_entries=20)
def _paired(path_a: str, mtime_a: float, path_b: str, mtime_b: float) -> pd.DataFrame:
    key = rb.file_key(path_a, path_b, extra=f'paired|v{rb.CACHE_VERSION}|{rb.N_BOOT}|{rb.MEAN_BLOCK}|{rb.SEED}')
    return rb.cached_frame(CACHE_FOLDER, key,
                           lambda: rb.paired_summary(_load(path_a, mtime_a)[0], _load(path_b, mtime_b)[0]))


@st.cache_data(show_spinner=False, max_entries=5)
def _walk_forward(paths: tuple, mtimes: tuple, labels: tuple, min_years: int):
    runs = {lab: _load(p, m)[0] for p, m, lab in zip(paths, mtimes, labels)}
    choices, daily = rb.walk_forward(runs, min_years)
    if daily.empty:
        return choices, daily, pd.DataFrame(), pd.DataFrame()
    # The stitched series has no positions of its own, so no turnover; costs are the chosen run's.
    wf_daily = daily[['Date', 'net_return', 'cost_return', 'cash_return', 'total_return']]
    empty_iy = pd.DataFrame(columns=['year', 'instrument', 'trades_abs', 'pos_abs_sum', 'days', 'weight_sum'])
    yearly = rb.yearly_table(wf_daily, empty_iy).drop(columns=['Turnover'])
    yearly = yearly.merge(choices[['Year', 'Chosen']], on='Year', how='left')
    first, last = int(choices['Year'].min()), int(choices['Year'].max())
    periods = [(f'{first}-{last}', None, None)] + [p for p in rb.default_periods(wf_daily.dropna(subset=['net_return']))[1:]]
    summary = rb.period_summary(wf_daily, empty_iy, periods).drop(columns=['Turnover'])
    return choices, yearly, summary, wf_daily


# ---------------------------------------------------------------- display helpers
_PCT = '{:.1%}'


_SHARPE = rb.TRADING_SHARPE
_RATIO_NOTE = (f"**{rb.TRADING_SHARPE}**: net futures returns (after trading costs) before cash interest. "
               f"**{rb.TOTAL_SHARPE}**: net futures returns plus credited T-bill interest. Both are mean / "
               "standard deviation of daily returns × √256 with nothing subtracted; they are equal for a run "
               "without interest. Net trading return + interest earned = total return.")


def _cash_caption(label: str) -> None:
    st.caption(f"Cash assumption: **{label}**")


def _show_yearly(yearly: pd.DataFrame, turnover: bool = True) -> None:
    y = yearly.rename(columns={'Sharpe (net)': _SHARPE})
    fmt = {'Net trading return': _PCT, 'Interest earned': _PCT, 'Total return': _PCT, _SHARPE: '{:.2f}',
           rb.TOTAL_SHARPE: '{:.2f}', 'Volatility': _PCT, 'Max drawdown': _PCT,
           'Turnover': '{:.1f}', 'Costs': '{:.2%}'}
    st.dataframe(y.style.format({k: v for k, v in fmt.items() if k in y.columns}, na_rep='-'),
                 use_container_width=True, hide_index=True, height=min(38 + 35 * len(y), 600))


def _ci(v: float, lo: float, hi: float, f: str) -> str:
    if not np.isfinite(v):
        return '-'
    return f'{f.format(v)}  [{f.format(lo)}, {f.format(hi)}]'


def _show_periods(summary: pd.DataFrame) -> None:
    if summary.empty:
        st.info('Not enough data for a period summary.')
        return
    out = pd.DataFrame({
        'Period': summary['Period'], 'From': summary['From'], 'To': summary['To'],
        'Years': summary['Years'].map('{:.1f}'.format),
        f'{_SHARPE} [95%]': [_ci(r['Sharpe (net)'], r['Sharpe low'], r['Sharpe high'], '{:.2f}') for _, r in summary.iterrows()],
        rb.TOTAL_SHARPE: summary[rb.TOTAL_SHARPE].map('{:.2f}'.format),
        'Net trading return (a year)': summary['Net trading return (a year)'].map('{:.1%}'.format),
        'Interest earned (a year)': summary['Interest earned (a year)'].map('{:.1%}'.format),
        'Total return (a year)': summary['Total return (a year)'].map('{:.1%}'.format),
        'CAGR [95%]': [_ci(r['CAGR'], r['CAGR low'], r['CAGR high'], '{:.1%}') for _, r in summary.iterrows()],
        'Max drawdown [95%]': [_ci(r['Max drawdown'], r['Max DD low'], r['Max DD high'], '{:.1%}') for _, r in summary.iterrows()],
        'Volatility': summary['Volatility'].map('{:.1%}'.format),
    })
    if 'Turnover' in summary.columns:
        out['Turnover'] = summary['Turnover'].map(lambda x: f'{x:.1f}' if np.isfinite(x) else '-')
    out['Costs (a year)'] = summary['Costs (a year)'].map('{:.2%}'.format)
    st.dataframe(out, use_container_width=True, hide_index=True)
    st.caption(_RATIO_NOTE + " Returns 'a year' = the period's sum / its calendar years (they add up); "
               "CAGR and drawdowns compound the total returns.")


# ---------------------------------------------------------------- weight sweep
_ACTIVE = ('starting', 'running')


def _split_rows(b: dict) -> pd.DataFrame:
    return pd.DataFrame([{'Split': m.get('label', m['name']), 'Status': m.get('status', '?'),
                          'Started': m.get('started', ''), 'Finished': m.get('finished', ''),
                          'Instruments': m.get('instruments'),
                          'Strategy Analysis outputs from': m.get('strategy_analysis_outputs', ''),
                          'Code': m.get('code_version', '')} for m in b['splits']])


def _show_logs(b: dict) -> None:
    for m in b['splits']:
        if m.get('status') == 'done':
            continue
        log = os.path.join(m['folder'], 'log.txt')
        tail = ''
        if os.path.exists(log):
            with open(log, encoding='utf-8', errors='replace') as f:
                tail = f.read()[-3000:]
        with st.expander(f"Log: {m.get('label', m['name'])} ({m.get('status')})",
                         expanded=m.get('status') == 'failed'):
            st.code(tail or '(empty so far)')


def _sweep_section(all_batches: list[dict]) -> None:
    st.subheader("EWMA / carry weight sweep")
    st.caption(
        "Reruns Combined Forecast and Position Sizing with EWMA/carry at 60/40, 50/50 and 40/60, on the "
        "Strategy Analysis outputs now in `DATA/output_instruments` (the rule weights don't change "
        "those). Each sweep is a new batch in its own folder under "
        f"`{SWEEP_FOLDER}/batches/`, the three splits in parallel background processes. The tables "
        "on this page use the last **published** batch only: a new batch replaces it only when all "
        "three splits finish successfully, so while a sweep runs, or if it fails, the previous "
        "results stay here. Your `DATA/combinedForecast`, your orders files and the default split "
        "(50/50 in `steps/p2_validation.STRATEGY_WEIGHTS`) are not changed. Same as "
        "`python tools/weight_sweep.py`."
    )
    published = next((b for b in all_batches if b['published']), None)
    newer = [b for b in all_batches if not b['published'] and
             (published is None or b['name'] > published['name'])]
    if published is not None:
        st.markdown(f"**Published results**: batch `{published['name']}`, finished {published.get('finished', '')}")
        st.dataframe(_split_rows(published), use_container_width=True, hide_index=True)
    else:
        st.info("No sweep results published yet.")
    for b in newer[:1]:
        status = b.get('status')
        if status in _ACTIVE:
            st.info(f"Batch `{b['name']}` is running (started {b.get('started', '')}). The results above "
                    "stay in use until all three splits of it have finished successfully.")
        elif status in ('failed', 'stopped'):
            failed = ", ".join(b.get('failed_splits', [])) or "see the logs"
            st.warning(f"Batch `{b['name']}` {'failed' if status == 'failed' else 'stopped before finishing'} "
                       f"({failed}); it was not published"
                       + (" and the previous results above are still in use." if published else "."))
        st.dataframe(_split_rows(b), use_container_width=True, hide_index=True)
        _show_logs(b)


def _launch_sweep() -> None:
    import sys
    sys.path.insert(0, os.path.abspath('.'))
    from tools.weight_sweep import launch
    launch(SWEEP_WEIGHTS)


# ---------------------------------------------------------------- page
def run():
    st.title("Robustness")

    all_batches = rb.batches(SWEEP_FOLDER)
    running = [b for b in all_batches if b.get('status') in _ACTIVE]
    c1, c2, _ = st.columns([2, 1, 3])
    with c1:
        label = "Run 60/40, 50/50, 40/60 weight sweep" + (" again" if all_batches else "")
        if st.button(label, key="robustness_sweep_run", type="primary", disabled=bool(running),
                     help="Disabled while a sweep is running." if running else
                     "Runs in a new folder; the current results stay until the new ones have all finished."):
            _launch_sweep()
            st.rerun()
    with c2:
        if st.button("Refresh", key="robustness_refresh"):
            st.rerun()
    if running:
        st.info(f"Weight sweep running (batch `{running[0]['name']}`). The published results below stay in "
                "use until it has finished successfully. Press Refresh to update; it carries on if you "
                "leave this page.")

    show_step_explanation(
        "All figures come from each run's **saved daily results** (the orders file Position Sizing "
        "writes), so they are the portfolio's actual net returns, after the trading costs the "
        "simulation charged:\n\n"
        "- **Daily net return** = that day's P&L after costs / the previous day's AUM (as on "
        "Performance Metrics).\n"
        "- **Cash interest**: each run states its cash assumption (none, or US 3-month / 1-month "
        "T-bill interest on the account, steps/cash_interest.py). **Net trading return** = P&L after "
        "costs; **interest earned** = T-bill interest; **total return** = both (the change in AUM).\n"
        "- **Two Sharpe ratios side by side, both with a 0% benchmark** (mean / standard deviation of "
        "daily returns × √256, nothing subtracted): **Trading-Only Sharpe** from the net futures returns "
        "before cash interest; **Total Return Sharpe** from the net futures returns plus credited T-bill "
        "interest. Equal for a run without interest.\n"
        "- **Year-by-year**: net trading return, interest earned and total return (each as a % of the "
        "AUM at the start of the year, so they add up), the two ratios, realised volatility of the "
        "trading returns (× √256), max drawdown within the year (total returns), turnover (Carver: "
        "|trades| a year / (2 × average |position|) per instrument, "
        "averaged with the instrument weights the simulation used), costs (charged costs as a % of "
        "capital over the year).\n"
        "- **Period summary**: the same measures over full history, up to 1999, 2000-2019 and 2020 "
        "on, with **95% stationary block-bootstrap intervals** for Sharpe, CAGR and max drawdown: "
        "5,000 resamples of the period's daily returns in blocks of consecutive days with random "
        "lengths (mean 20 days), fixed seed. The drawdown interval is the rougher one: a drawdown "
        "builds over months, longer than the blocks.\n"
        "- **Paired comparison**: Sharpe(A) − Sharpe(B) on the dates both runs have, with the 95% "
        "interval from resampling the SAME days for both runs. When the interval excludes 0 the "
        "difference is unlikely to be luck of the sample.\n"
        "- **Annual weight-selection walk-forward** (needs a published sweep): each year uses the "
        "EWMA/carry blend with the best net Sharpe on all earlier years. Its returns exclude the "
        "cost of switching blends. Shown separately; it is a test of choosing the blend, not a "
        "result of any one run."
    )
    show_source_paths(["steps/robustness.py", "tools/weight_sweep.py",
                       "steps/p2_validation.py :: validation_main()",
                       "steps/p5_framework_one_function.py :: framework_main()"])

    runs = rb.list_runs(ORDER_FOLDER, SWEEP_FOLDER)
    if not runs:
        st.info("No saved runs yet. Run Position Sizing, or the weight sweep above.")
        _sweep_section(all_batches)
        return
    by_id = {r['id']: r for r in runs}

    # ---- per-run tables
    st.subheader("Saved runs")
    ps_runs = [r['id'] for r in runs if r['kind'] == 'position_sizing']
    default = ps_runs[:1] + [r['id'] for r in runs if r['kind'] == 'sweep']
    chosen = st.multiselect("Runs to show", options=list(by_id), default=default,
                            format_func=lambda i: by_id[i]['label'], key="robustness_runs")
    if ps_runs:
        st.caption("Position Sizing runs don't record which EWMA/carry split they used; it is the "
                   "split that was set when you ran it (50/50 unless you changed STRATEGY_WEIGHTS).")
    for rid in chosen:
        r = by_id[rid]
        cash = _cash_label(r['path'], _mtime(r['path']))
        with st.expander(f"{r['label']}  |  cash: {cash}", expanded=len(chosen) == 1):
            with st.spinner("Reading the run and bootstrapping..."):
                yearly = _yearly(r['path'], _mtime(r['path']))
                summary = _periods(r['path'], _mtime(r['path']))
            _cash_caption(cash)
            st.markdown("**Period summary** (observed, with 95% bootstrap interval)")
            _show_periods(summary)
            st.markdown("**Year by year** (net of costs)")
            _show_yearly(yearly)
            st.download_button("Download year-by-year CSV", yearly.to_csv(index=False).encode('utf-8'),
                               file_name=f"yearly_{rid.split(':')[-1].replace('.csv', '')}.csv",
                               key=f"dl_yearly_{rid}")

    # ---- paired comparison
    st.subheader("Paired Sharpe difference")
    if len(runs) < 2:
        st.info("Needs two saved runs.")
    else:
        ids = list(by_id)
        sweep_ids = [r['id'] for r in runs if r['kind'] == 'sweep']
        a_default = next((i for i in sweep_ids if by_id[i]['meta'].get('ewma_weight') == 0.4), ids[0])
        b_default = next((i for i in sweep_ids if by_id[i]['meta'].get('ewma_weight') == 0.5),
                         ids[1] if ids[0] == a_default else ids[0])
        ca, cb = st.columns(2)
        a = ca.selectbox("Run A", ids, index=ids.index(a_default), format_func=lambda i: by_id[i]['label'],
                         key="robustness_pair_a")
        b = cb.selectbox("Run B", ids, index=ids.index(b_default), format_func=lambda i: by_id[i]['label'],
                         key="robustness_pair_b")
        if a == b:
            st.info("Pick two different runs.")
        else:
            with st.spinner("Paired bootstrap..."):
                pair = _paired(by_id[a]['path'], _mtime(by_id[a]['path']), by_id[b]['path'], _mtime(by_id[b]['path']))
            if pair.empty:
                st.info("The two runs have too few dates in common.")
            else:
                st.caption("Common dates only. Interval: 95% paired stationary block bootstrap (same "
                           "resampled days for A and B, mean block 20 days, 5,000 resamples). Sharpe A / B "
                           f"= {rb.TRADING_SHARPE}. Cash assumption - A: "
                           f"{_cash_label(by_id[a]['path'], _mtime(by_id[a]['path']))}; B: "
                           f"{_cash_label(by_id[b]['path'], _mtime(by_id[b]['path']))}.")
                st.dataframe(pair.style.format({
                    'Sharpe A': '{:.2f}', 'Sharpe B': '{:.2f}', 'A - B': '{:+.2f}', 'Low': '{:+.2f}',
                    'High': '{:+.2f}', 'Resamples with A higher': '{:.0%}', 'Correlation': '{:.2f}'}),
                    use_container_width=True, hide_index=True)

    _sweep_section(all_batches)

    # ---- anchored walk-forward over the sweep runs
    st.subheader("Annual weight-selection walk-forward (anchored) - returns exclude the cost of switching blends")
    sweep_runs = [r for r in runs if r['kind'] == 'sweep']
    if len(sweep_runs) < 2:
        st.info("Needs a published weight sweep.")
        return
    min_years = st.number_input("Years of history before the first choice", 5, 30, 10, 1, key="robustness_wf_min")
    with st.spinner("Walk-forward..."):
        choices, wf_yearly, wf_summary, wf_daily = _walk_forward(
            tuple(r['path'] for r in sweep_runs), tuple(_mtime(r['path']) for r in sweep_runs),
            tuple(r['meta']['label'] for r in sweep_runs), int(min_years))
    if choices.empty:
        st.info("Not enough history for that setting.")
        return
    st.caption(
        "Each year from the first choice on, the EWMA/carry blend with the best net Sharpe on all "
        "earlier years (the window starts at the first date and grows a year at a time), then that "
        "blend's net returns for the year, from the published sweep runs. **The returns below exclude "
        "the cost of switching blends**: each blend's own trading costs are included, but the trades "
        "needed to move from one blend's positions to another's at a switch are not charged, so these "
        "figures are slightly flattering. This is a test of choosing the blend; it is separate from "
        "the year-by-year tables above, which are each one point-in-time run with a fixed blend."
    )
    wf_cash = sorted({_cash_label(r['path'], _mtime(r['path'])) for r in sweep_runs})
    _cash_caption(" / ".join(wf_cash) + ("  (the sweep runs differ - check before comparing)" if len(wf_cash) > 1 else ""))
    counts = choices['Chosen'].value_counts()
    st.write("Chosen: " + ", ".join(f"{k} in {v} years" for k, v in counts.items()))
    st.markdown("**Walk-forward period summary** (observed, with 95% bootstrap interval; excludes switching costs)")
    _show_periods(wf_summary)
    st.markdown("**Walk-forward year by year** (net of each blend's costs, excludes switching costs)")
    _show_yearly(wf_yearly)
    with st.expander("Each run's Sharpe to date at every choice"):
        st.dataframe(choices.style.format({c: '{:.2f}' for c in choices.columns if c.startswith('Sharpe')}),
                     use_container_width=True, hide_index=True)
    fixed = next((r for r in sweep_runs if r['meta'].get('ewma_weight') == 0.5), None)
    if fixed is not None:
        fixed_daily = _load(fixed['path'], _mtime(fixed['path']))[0]
        fixed_daily = fixed_daily[fixed_daily['Date'] >= wf_daily['Date'].iloc[1]]
        pair = rb.paired_summary(wf_daily.dropna(subset=['net_return']), fixed_daily.dropna(subset=['net_return']),
                                 [('Walk-forward years', None, None)])
        if not pair.empty:
            p = pair.iloc[0]
            st.write(f"Walk-forward (excluding switching costs) vs fixed 50/50 over the same years: Sharpe {p['Sharpe A']:.2f} vs "
                     f"{p['Sharpe B']:.2f}, difference {p['A - B']:+.2f} [95%: {p['Low']:+.2f}, {p['High']:+.2f}].")
