#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/decision/roc_decision_psth.py
@time: 2026-11-30

Population PSTHs of the roc_decision.py labels per trial type, stimulus- and jaw-aligned, with the test windows shaded;
then per area (rastermap v2 area of the neuron) for the decision-like classes.
Trials, anchors (incl. the pseudo jaw onsets of misses / CRs, same seed and draw order as roc_decision.run_session),
spontaneous-lick jaw onsets and the per-trial baseline (rates minus the trial's -1 s..-15 ms baseline; SLs: -1..-0.5 s
before the lick) as in roc_decision. 10 ms bins; bins overlapping the whisker dead zone (-10..+5 ms around a whisker onset)
are left out per trial. Per neuron: sign-aligned by its label's test (positive = lick / stimulus / hit side higher; lab
classes: the lab hit vs miss window with the largest |selectivity|) and soft-normalised (divided by max |PSTH| over all
panels + SOFT spks/s). Mean +- SEM across neurons; good + MUA, testable.
Labels: sensory, lick_predictive, gated, lab_decision, lab_gated, and 'none' (testable, no label; <= N_NONE per session).
Area pages: per class, areas (v2 'area') with >= MIN_AREA_N neurons of the class from >= MIN_AREA_MICE mice, up to
MAX_AREAS by count; soft-normalised.
Output: combined_results_ks4/roc_decision/roc_decision_psths_<tag>.pdf and roc_decision_psths_<tag>.npz (per neuron).
Run (haas, after roc_decision.py): same env as roc_decision.py; roc_decision_psth.py --sessions <ids> --n-proc 20
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                       # decision/ + roc_analysis/ (roc_core, run_roc)
import roc_core as C                                                  # noqa: E402
import roc_decision as D                                              # noqa: E402

BIN = 0.010
T_STIM, T_JAW = (-0.200, 0.500), (-0.400, 0.300)
SOFT, N_NONE = 5.0, 100
LABS = ['sensory', 'lick_predictive', 'gated', 'gated_auditory', 'gated_auditory_strict', 'lab_decision', 'lab_gated',
        'none']
AREA_CLASSES = ['lick_predictive', 'gated', 'gated_auditory', 'lab_decision', 'lab_gated']
MIN_AREA_N, MIN_AREA_MICE, MAX_AREAS = 25, 4, 8
SIGN_TEST = {'sensory': 'whisker_sensory', 'lick_predictive': 'whisker_choice_jaw', 'gated': 'whisker_choice_jaw',
             'gated_auditory': 'auditory_hit_vs_fa_jaw', 'gated_auditory_strict': 'auditory_hit_vs_fa_jaw',
             'lab_decision': 'lab_hit_vs_miss_*', 'lab_gated': 'lab_hit_vs_miss_*', 'none': None}
CONDS = ['hit', 'miss', 'fa', 'cr', 'ahit', 'sl']                     # sl: jaw-aligned only
COLORS = {'hit': '#1a7f37', 'miss': '#8fd19e', 'fa': '#222222', 'cr': '#9a9a9a', 'ahit': '#2b59c3', 'sl': '#e07b00'}
NAMES = {'hit': 'W hit', 'miss': 'W miss', 'fa': 'FA', 'cr': 'CR', 'ahit': 'A hit', 'sl': 'spont. lick'}
SHADE = {'stim': [(0.0, 0.200, 'lab hit/miss 4 x 50 ms', '#f0eef7'), (0.005, 0.035, 'sensory 5-35', '#d9d4ec')],
         'jaw': [(-0.200, 0.0, 'lab hit/FA, motor pre', '#f0eef7'), (0.0, 0.200, 'lab motor post', '#f0eef7'),
                 (-0.050, 0.0, 'main [-50, 0]', '#d9d4ec')]}
V2_TESTS = pathlib.Path('/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4/rastermap_variants/v2/main/'
                            'metacluster_description/decision_neurons/neuron_tests.parquet')


def edges(tr):
    return np.arange(tr[0], tr[1] + BIN / 2, BIN)


def psth(spikes, anchor, tr, dead=None, base=None):
    """(U, n_bins) mean over trials of binned rate minus the trial baseline; bins overlapping the dead zone left out"""
    e = edges(tr)
    nb = len(e) - 1
    if not len(anchor):
        return np.full((len(spikes), nb), np.nan)
    E = anchor[:, None] + e[None, :]
    mask = np.ones((len(anchor), nb), bool)
    if dead is not None:
        lo, hi = dead[:, None] + C.DEAD[0], dead[:, None] + C.DEAD[1]
        mask &= ~((E[:, :-1] < hi) & (E[:, 1:] > lo) & np.isfinite(dead)[:, None])
    out = np.empty((len(spikes), nb))
    for u, s in enumerate(spikes):
        c = np.diff(np.searchsorted(s, E), axis=1) / BIN
        if base is not None:
            c = c - base[u][:, None]
        c = np.where(mask, c, np.nan)
        with np.errstate(all='ignore'):
            out[u] = np.nanmean(c, 0)
    return out


def label_signs(selr, n):
    out = {}
    for lb, t in SIGN_TEST.items():
        if t is None:
            out[lb] = np.ones(n)
        elif t.endswith('*'):
            cols = [c for c in selr.columns if c.startswith(t[:-1])]
            if not cols:
                out[lb] = np.full(n, np.nan)
                continue
            v = selr[cols].to_numpy(float)
            i = np.argmax(np.nan_to_num(np.abs(v), nan=-1.0), 1)
            out[lb] = np.sign(v[np.arange(n), i])
        else:                                     # a test with no value in the session is dropped by pivot_table
            out[lb] = np.sign(selr[t].to_numpy(float)) if t in selr.columns else np.full(n, np.nan)
    return out


def session_job(args):
    nwb_path, od = args
    mid = nwb_path.name[:5]
    fl, ft = od / f'{mid}_roc_decision_labels.csv', od / f'{mid}_roc_decision.csv'
    if not fl.exists():
        return None
    L = pd.read_csv(fl)
    tests = pd.read_csv(ft, usecols=['neuron_id', 'analysis_type', 'selectivity'])
    lab = L[L.testable.astype(bool) & L.bc_label.isin(D.QC_LABELS)].copy()
    lab['none'] = ~lab[[c for c in LABS if c != 'none']].any(axis=1)
    rng0 = np.random.default_rng(zlib.crc32(nwb_path.stem.encode()) + 1)
    nn = np.flatnonzero(lab.none.to_numpy())
    if len(nn) > N_NONE:
        drop = np.setdiff1d(nn, rng0.choice(nn, N_NONE, replace=False))
        lab.iloc[drop, lab.columns.get_loc('none')] = False
    lab = lab[lab[LABS].any(axis=1)]
    if not len(lab):
        return None
    S = C.load_session(nwb_path)
    T = C.select_trials(S['trials'])
    rng = np.random.default_rng(zlib.crc32(S['session_id'].encode()))
    jaw_abs = C.jaw_onsets(S['path'], T)
    st = T.start_time.to_numpy()
    aj, al = D.trial_anchors(T, jaw_abs.to_numpy(float) - st, rng)   # same draws as roc_decision.run_session
    row = {nid: i for i, nid in enumerate(S['units'].neuron_id.to_numpy())}
    spikes = [S['spikes'][row[n]] for n in lab.neuron_id]
    act, mod, lick = (T.ctx == 'active').to_numpy(), T['mod'].to_numpy(), T['lick'].to_numpy()
    dead = np.where(mod == 'W', st, np.nan)
    B = C.window_rates(spikes, st, C.WIN['base'], dead)
    cls = {'hit': act & (mod == 'W') & lick, 'miss': act & (mod == 'W') & ~lick, 'fa': act & (mod == 'N') & lick,
           'cr': act & (mod == 'N') & ~lick, 'ahit': act & (mod == 'A') & lick}
    P = {}
    for c, m in cls.items():
        k = np.flatnonzero(m & np.isfinite(aj))
        P[('stim', c)] = psth(spikes, st[k], T_STIM, dead[k], B[:, k])
        P[('jaw', c)] = psth(spikes, st[k] + aj[k], T_JAW, dead[k], B[:, k])
    sl = C.spontaneous_licks(S['licks'], S['trials'], T)
    slj = D.sl_jaw_onsets(S['path'], sl)
    slj = slj if slj is not None else np.full(len(sl), np.nan)
    k = np.isfinite(slj)
    sb = C.window_rates(spikes, sl[k], C.WIN['sl_base']) if k.any() else None
    P[('jaw', 'sl')] = psth(spikes, slj[k], T_JAW, None, sb)
    selr = tests.pivot_table(index='neuron_id', columns='analysis_type', values='selectivity').reindex(lab.neuron_id)
    sg = label_signs(selr, len(lab))
    keys = lab[[c for c in D.KEYS if c in lab]].reset_index(drop=True)
    return dict(keys=keys, labels=lab[LABS].to_numpy(bool), signs=np.stack([sg[lb] for lb in LABS], 1),
                P={f'{a}|{c}': v for (a, c), v in P.items()})


def draw(ax, X_by_cond, tt, al, first_row, last_row, ylabel, legend=False):
    for (a, b, txt, col) in SHADE[al]:
        ax.axvspan(a * 1000, b * 1000, color=col, lw=0, zorder=0)
    if al == 'stim':
        for x in (50, 100, 150):
            ax.axvline(x, color='#b9b2d6', lw=0.5, ls=':', zorder=0)
    for c in CONDS:
        if c not in X_by_cond:
            continue
        X = X_by_cond[c]
        with np.errstate(all='ignore'):
            mu, se = np.nanmean(X, 0), np.nanstd(X, 0) / np.sqrt(np.sum(np.isfinite(X), 0))
        ls = '--' if (al == 'jaw' and c in ('miss', 'cr')) else '-'
        ax.plot(tt * 1000, mu, color=COLORS[c], lw=1.1, ls=ls, label=NAMES[c] + (' (pseudo)' if ls == '--' else ''))
        ax.fill_between(tt * 1000, mu - se, mu + se, color=COLORS[c], alpha=0.2, lw=0)
    ax.axvline(0, color='k', lw=0.5)
    ax.axhline(0, color='k', lw=0.3)
    if first_row:
        ax.set_title('stimulus-aligned' if al == 'stim' else 'jaw-onset-aligned (misses / CRs: pseudo onsets)', fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7)
    if last_row:
        ax.set_xlabel('time (ms)', fontsize=8)
    if legend:
        ax.legend(fontsize=6, frameon=False, ncol=2)
    ax.tick_params(labelsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot(res, pdf_path, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    keys = pd.concat([r['keys'] for r in res], ignore_index=True)
    labels = np.concatenate([r['labels'] for r in res])
    signs = np.concatenate([r['signs'] for r in res])
    P = {k: np.concatenate([r['P'][k] for r in res]) for k in res[0]['P']}
    with np.errstate(all='ignore'):
        norm = np.nanmax(np.concatenate([np.abs(v) for v in P.values()], 1), 1) + SOFT
    v2 = pd.read_parquet(V2_TESTS, columns=['session_id', 'electrode_group', 'cluster_id', 'area', 'area_group'])
    v2 = v2.assign(electrode_group=v2.electrode_group.astype(str), cluster_id=v2.cluster_id.astype(int))
    ka = keys.assign(electrode_group=keys.electrode_group.astype(str), cluster_id=keys.cluster_id.astype(int)).merge(
        v2, on=['session_id', 'electrode_group', 'cluster_id'], how='left')
    area = ka.area.to_numpy(object)
    np.savez_compressed(str(pdf_path).replace('.pdf', '.npz'), labels=labels, label_names=np.array(LABS), signs=signs,
                        norm=norm, area=area.astype(str), t_stim=edges(T_STIM)[:-1] + BIN / 2,
                        t_jaw=edges(T_JAW)[:-1] + BIN / 2, **{k.replace('|', '__'): v for k, v in P.items()},
                        **{f'key_{c}': keys[c].astype(str).to_numpy() for c in keys})
    tt = {'stim': edges(T_STIM)[:-1] + BIN / 2, 'jaw': edges(T_JAW)[:-1] + BIN / 2}

    def X_for(m, i, al, normed):
        sg = signs[m, i][:, None]
        out = {}
        for c in CONDS:
            k = f'{al}|{c}'
            if k in P:
                out[c] = P[k][m] * sg / (norm[m][:, None] if normed else 1)
        return out

    with PdfPages(pdf_path) as pdf:
        for normed in (True, False):
            fig, axs = plt.subplots(len(LABS), 2, figsize=(11, 2.3 * len(LABS)), sharex='col', squeeze=False)
            for i, lb in enumerate(LABS):
                m = labels[:, i]
                yl = (f'{lb}\nn = {int(m.sum())}, {keys[m].session_id.nunique()} ses.\n' +
                      ('norm. Δ rate' if normed else 'Δ rate (spks/s)'))
                for j, al in enumerate(('stim', 'jaw')):
                    draw(axs[i, j], X_for(m, i, al, normed), tt[al], al, i == 0, i == len(LABS) - 1, yl if j == 0 else None,
                         legend=(i == 0 and j == 1))
            fig.suptitle(f'roc_decision labels ({tag}): sign-aligned to the label test (+ = lick / stimulus / hit side), '
                         f'baseline-subtracted{", soft-normalised" if normed else ""}; shading = test windows '
                         f'(dark = main / sensory; dotted = lab hit/miss 50 ms windows)', fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.98))
            pdf.savefig(fig)
            plt.close(fig)
        for lb in AREA_CLASSES:
            i = LABS.index(lb)
            m = labels[:, i]
            cnt = pd.DataFrame({'area': area[m], 'mouse': keys.mouse_id.to_numpy()[m]}).dropna().groupby('area').agg(
                n=('mouse', 'size'), mice=('mouse', 'nunique'))
            sel = cnt[(cnt.n >= MIN_AREA_N) & (cnt.mice >= MIN_AREA_MICE)].sort_values('n', ascending=False).head(MAX_AREAS)
            if not len(sel):
                continue
            fig, axs = plt.subplots(len(sel), 2, figsize=(11, 2.1 * len(sel)), sharex='col', squeeze=False)
            for r, (a, row) in enumerate(sel.iterrows()):
                mm = m & (area == a)
                yl = f'{a}\nn = {int(row.n)}, {int(row.mice)} mice\nnorm. Δ rate'
                for j, al in enumerate(('stim', 'jaw')):
                    draw(axs[r, j], X_for(mm, i, al, True), tt[al], al, r == 0, r == len(sel) - 1, yl if j == 0 else None,
                         legend=(r == 0 and j == 1))
            fig.suptitle(f'{lb} neurons per area (v2 area; >= {MIN_AREA_N} neurons from >= {MIN_AREA_MICE} mice, top '
                         f'{MAX_AREAS} by count); sign-aligned, soft-normalised', fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, 0.98))
            pdf.savefig(fig)
            plt.close(fig)


def main():
    import run_roc as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['learning', 'expert', 'all'], default='learning')
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--n-proc', type=int, default=10)
    a = ap.parse_args()
    paths = [R.NWB_DIR / f'{s}.nwb' for s in a.sessions] if a.sessions else \
        [pathlib.Path(p) for p in sorted(glob.glob(str(R.NWB_DIR / '[A-Z][A-Z][0-9][0-9][0-9]_[0-9]*_[0-9]*.nwb')))]
    todo = []
    for p in paths:
        beh, day = R.session_day(p)
        if beh != 'whisker' or (a.stage == 'learning' and day != 0) or (a.stage == 'expert' and day <= 0):
            continue
        todo.append((p, R.out_dir(p, day)))
    with mp.get_context('fork').Pool(a.n_proc) as pool:
        res = [r for r in pool.map(session_job, todo) if r is not None]
    od = pathlib.Path(os.environ.get('ROC_RESULTS', '/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4')) / 'roc_decision'
    od.mkdir(parents=True, exist_ok=True)
    out = od / f'roc_decision_psths_{a.stage}.pdf'
    plot(res, out, a.stage)
    print(f'[roc_decision_psth] {len(res)} sessions -> {out}', flush=True)


if __name__ == '__main__':
    main()
