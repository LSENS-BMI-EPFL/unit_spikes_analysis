#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/figures/roc_sl_examples.py
@time: 2026-12-02

Check figure for the spontaneous-lick (SL) responsiveness tests of roc_session.py (sl_lick, sl_jaw): events, windows and
example neurons, both anchors.
  Row 1  behaviour of the SL events: piezo licks around each SL onset (lick-aligned), jaw onset marked; jaw - lick latency.
  Rows   example neurons (strong positive, strong negative, not significant, discordant between anchors): raster + PSTH,
         lick-aligned (left) and jaw-aligned (right), with the test windows shaded:
           SL baseline  -1 .. -0.5 s before the lick (subtracted from both sides)
           lick anchor  pre -400..-200 ms vs post 0..+100 ms around the lick
           jaw anchor   pre -300..-200 ms vs post -50..+50 ms around the jaw onset
         title: AUC / selectivity / p / n events from the session's _roc.csv
Output: combined_results_ks4/roc/figures/sl_examples_<session>.png / .pdf
Run (haas): PYTHONPATH=<ephys_utilities>:<NWB_reader> .venv/bin/python roc_analysis/figures/roc_sl_examples.py [--session ...]
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                                     # roc_analysis/ (roc_session)
import roc_session as H                 # noqa: E402

RES = pathlib.Path('/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4')
NWB = pathlib.Path('/mnt/lsens-analysis/Axel_Bisi/NWB_ks4')
OUT = RES / 'roc' / 'figures'
SPAN = (-1.2, 0.5)
BIN = 0.02
COL = {'base': '0.85', 'pre': '#9ecae1', 'post': '#fdae6b'}


def shade(ax, kind, base_rel=None):
    w = H.WIN
    ax.axvspan(*w[f'sl_{kind}_pre'], color=COL['pre'], lw=0, zorder=0, alpha=0.8)
    ax.axvspan(*w[f'sl_{kind}_post'], color=COL['post'], lw=0, zorder=0, alpha=0.8)
    ax.axvline(0, color='k', lw=0.6)


def raster_psth(ax_r, ax_p, spikes, anchors, kind, order, extra=None, extra_c='r'):
    a = anchors[order]
    keep = np.arange(0, len(a), max(1, len(a) // 200))                  # raster: ~200 events shown (PSTH: all)
    for i, t in enumerate(a[keep]):
        s = spikes[np.searchsorted(spikes, t + SPAN[0]):np.searchsorted(spikes, t + SPAN[1])] - t
        ax_r.plot(s, np.full(len(s), i), '|', color='k', ms=1.5, mew=0.3)
    if extra is not None:
        ax_r.plot(extra[order][keep], np.arange(len(keep)), '.', color=extra_c, ms=1.0)
    ax_r.set_ylim(-1, len(keep))
    ax_r.set_xlim(*SPAN)
    ax_r.invert_yaxis()
    ax_r.set_xticklabels([])
    e = np.arange(SPAN[0], SPAN[1] + 1e-9, BIN)
    c = np.array([np.histogram(spikes[np.searchsorted(spikes, t + SPAN[0]):np.searchsorted(spikes, t + SPAN[1])] - t,
                               e)[0] for t in a]) / BIN
    m, se = c.mean(0), c.std(0) / np.sqrt(len(a))
    x = (e[:-1] + e[1:]) / 2
    shade(ax_p, kind)
    if kind == 'lick':
        shade(ax_r, kind)
    else:
        shade(ax_r, kind, base_rel=True)
    ax_p.fill_between(x, m - se, m + se, color='k', alpha=0.25, lw=0)
    ax_p.plot(x, m, color='k', lw=0.8)
    ax_p.set_xlim(*SPAN)
    ax_p.set_ylabel('spikes/s', fontsize=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default='AB150_20241219_144646')
    a = ap.parse_args()
    sid, mouse = a.session, a.session[:5]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6, 'axes.spines.top': False, 'axes.spines.right': False})
    S = H.load_session(NWB / f'{sid}.nwb')
    P = H.prep_session(NWB / f'{sid}.nwb', 0)
    sl, slj = P['sl'], P['sl_jaw']
    ok = np.isfinite(slj)
    lat = slj - sl                                                     # jaw onset relative to the lick (<= 0)
    res = sorted(RES.glob(f'{mouse}/whisker_*/roc_analysis/{mouse}_roc.csv'))
    A = pd.read_csv(res[0], low_memory=False)
    A = A[A.session_id == sid]
    T = A[A.analysis_type.isin(['sl_lick', 'sl_jaw']) & (A.variant == 'all')].pivot_table(
        index='neuron_id', columns='analysis_type', values=['selectivity', 'p_two', 'auc', 'raw_rate', 'n_1'])
    T = T[T[('p_two', 'sl_jaw')].notna() & T[('p_two', 'sl_lick')].notna()]
    good = set(A.loc[A.bc_label.isin(['good', 'mua']), 'neuron_id'])
    T = T[T.index.isin(good)]
    sj, sk, pj, pk = (T[(v, t)] for v, t in (('selectivity', 'sl_jaw'), ('selectivity', 'sl_lick'),
                                             ('p_two', 'sl_jaw'), ('p_two', 'sl_lick')))
    picks = [('positive', ((pj < .05) & (pk < .05) & (sj > 0)), sj),
             ('negative', ((pj < .05) & (pk < .05) & (sj < 0)), -sj),
             ('not significant', ((pj > .5) & (pk > .5)), -(T[('raw_rate', 'sl_jaw')] - T[('raw_rate', 'sl_jaw')].median()).abs()),
             ('jaw only', ((pj < .05) & (pk > .2)), sj.abs())]
    rows = []
    for lab, m, score in picks:
        if m.any():
            rows.append((lab, score[m].idxmax()))
    units = S['units'].reset_index(drop=True)
    area = units.set_index('neuron_id').get('ccf_atlas_acronym')
    row_of = {n: i for i, n in enumerate(units.neuron_id)}
    order_l = np.argsort(lat)                                         # lick-aligned rows sorted by jaw latency
    fig = plt.figure(figsize=(7.2, 1.6 + 1.9 * len(rows)))
    gs = fig.add_gridspec(1 + len(rows), 2, height_ratios=[1.2] + [1.7] * len(rows), hspace=0.8, wspace=0.22,
                          left=0.08, right=0.98, top=0.92, bottom=0.04)
    # behaviour
    ax = fig.add_subplot(gs[0, 0])
    licks = S['licks']
    sub = order_l[ok[order_l]][:: max(1, ok.sum() // 150)]
    for i, k in enumerate(sub):
        l = licks[(licks > sl[k] + SPAN[0]) & (licks < sl[k] + SPAN[1])] - sl[k]
        ax.plot(l, np.full(len(l), i), '|', color='#3182bd', ms=1.5, mew=0.5)
        ax.plot(lat[k], i, '.', color='r', ms=1.5)
    shade(ax, 'lick')
    ax.set_xlim(*SPAN)
    ax.invert_yaxis()
    ax.set_title(f'SL events, lick-aligned ({ok.sum()}/{len(sl)} with jaw onset)\npiezo licks (blue), jaw onset (red)',
                 loc='left', fontsize=6)
    ax.set_ylabel('SL event')
    ax.set_xlabel('time from SL lick (s)')
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(lat[ok] * 1000, bins=np.arange(-1000, 1, 20), color='0.4')
    ax.set_xlabel('jaw onset - lick (ms)')
    ax.set_ylabel('SL events')
    ax.set_title(f'Jaw onset - SL lick (median {np.nanmedian(lat) * 1000:.0f} ms)\nopening continuous with the lick, search -1000..0 ms',
                 loc='left', fontsize=6)
    # neurons
    for r, (lab, nid) in enumerate(rows):
        sp = S['spikes'][row_of[nid]]
        for c, kind in enumerate(['lick', 'jaw']):
            sub_gs = gs[1 + r, c].subgridspec(2, 1, height_ratios=[2, 1], hspace=0.08)
            ar, apx = fig.add_subplot(sub_gs[0]), fig.add_subplot(sub_gs[1])
            if kind == 'lick':
                raster_psth(ar, apx, sp, sl[ok], 'lick', np.argsort(lat[ok]), extra=lat[ok], extra_c='r')
            else:
                raster_psth(ar, apx, sp, slj[ok], 'jaw', np.argsort(lat[ok]), extra=-lat[ok], extra_c='#3182bd')
            t = f'sl_{kind}'
            ar.set_title(f"{lab}: neuron {nid} ({area.get(nid, '?')}), {kind}-aligned\nAUC {T.loc[nid, ('auc', t)]:.2f}, "
                         f"sel {T.loc[nid, ('selectivity', t)]:+.2f}, p {T.loc[nid, ('p_two', t)]:.3f}, "
                         f"n {int(T.loc[nid, ('n_1', t)])}, raw {T.loc[nid, ('raw_rate', t)]:.1f} Hz",
                         loc='left', fontsize=5.5, linespacing=1.1)
            if r == len(rows) - 1:
                apx.set_xlabel(f'time from SL {"lick" if kind == "lick" else "jaw onset"} (s)')
    fig.suptitle(f'{sid}: spontaneous-lick responsiveness, lick anchor (left) and jaw anchor (right)\n'
                 f'raw rates; blue: pre window; orange: post window; '
                 f'raster dots: jaw onset (left) / lick (right); rasters subsampled to ~200 events', fontsize=6.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'sl_examples_{sid}.{ext}', dpi=200)
    print(OUT / f'sl_examples_{sid}.png', rows)


if __name__ == '__main__':
    main()
