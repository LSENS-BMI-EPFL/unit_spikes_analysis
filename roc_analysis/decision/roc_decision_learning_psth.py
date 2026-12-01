#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/decision/roc_decision_learning_psth.py
@time: 2026-11-30

Presentation of the learning-trial analysis (roc_decision_learning.py): (1) summary figure of the post - pre learning
trial changes; (2) PSTHs before vs after the learning trial per class x cohort x condition.
Trials: roc_core.select_trials(trim='a1'); learning trial = canonical untrimmed exact whisker curve (RL.learning_time).
Conditions: stimulus-aligned W hit, A hit, W miss, CR; jaw-aligned W hit, A hit, FA (real jaw onsets; lick trials with
0 < jaw <= first lick). Per neuron: PSTH per epoch (pre / post) and condition (10 ms bins, whisker dead zone left out),
baseline-subtracted (trial's -1 s..-15 ms) and raw; sign-aligned by the class's label test; soft-normalised by one factor
over both epochs (max |baseline-subtracted PSTH| + SOFT spks/s) so pre and post are on the same scale. Conditions with
< MIN_TR trials in an epoch are left out for that neuron. Mean +- SEM over neurons.
Pages: per class baseline-subtracted soft-normalised, raw, z-scored check ((rate - baseline mean) / (baseline SD + Z_EPS),
one mean / SD per neuron for both epochs), then per area (v2 area, >= MIN_AREA_COH class neurons in each cohort).
Output: combined_results_ks4/roc_decision/learning/{learning_summary.pdf / .png, learning_psths.pdf, learning_psths.npz}
Run (haas, after roc_decision_learning.py): same env; roc_decision_learning_psth.py --sessions <ids> --n-proc 20
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                       # decision/ + roc_analysis/ (roc_core, run_roc)
import roc_core as C                                                  # noqa: E402
import roc_decision as D                                              # noqa: E402
import roc_decision_learning as RL                                    # noqa: E402
import roc_decision_psth as RP                                        # noqa: E402

CLASSES = RL.ONLY or ['sensory', 'lick_predictive', 'gated', 'gated_auditory', 'gated_auditory_strict', 'lab_gated']
CONDS = [('stim', 'Whit'), ('stim', 'Ahit'), ('stim', 'Wmiss'), ('stim', 'CR'), ('jaw', 'Whit'), ('jaw', 'Ahit'),
         ('jaw', 'FA')]
NAMES = {'Whit': 'W hit', 'Ahit': 'A hit', 'Wmiss': 'W miss', 'CR': 'CR', 'FA': 'FA'}
CCOL = {'Whit': '#1a7f37', 'Ahit': '#2b59c3', 'Wmiss': '#7fbf8e', 'CR': '#8a8a8a', 'FA': '#222222'}
MIN_TR, SOFT = 3, 5.0
Z_EPS = 0.5                            # spks/s added to the baseline SD (z-scored check)
MIN_AREA_COH, MAX_AREAS = 10, 10
COL = RL.COL


def session_job(args):
    nwb_path, od = args
    mid = nwb_path.name[:5]
    fl, ft = od / f'{mid}_roc_decision_labels{RL.LABEL_TAG}.csv', od / f'{mid}_roc_decision{RL.LABEL_TAG}.csv'
    t_learn = RL.learning_time(mid, nwb_path.stem)
    if not fl.exists() or not np.isfinite(t_learn):
        return None
    L = pd.read_csv(fl)
    lab = L[L.testable.astype(bool) & L.bc_label.isin(D.QC_LABELS) & L[CLASSES].any(axis=1)].reset_index(drop=True)
    if not len(lab):
        return None
    tests = pd.read_csv(ft, usecols=['neuron_id', 'analysis_type', 'selectivity'])
    selr = tests.pivot_table(index='neuron_id', columns='analysis_type', values='selectivity').reindex(lab.neuron_id)
    sg = RP.label_signs(selr, len(lab))
    S = C.load_session(nwb_path)
    T = C.select_trials(S['trials'], trim='a1')
    if RL.TEST_HALF:
        T = D.keep_half(T, RL.TEST_HALF)
    jaw_abs = C.jaw_onsets(S['path'], T)
    if jaw_abs is None:
        return None
    st = T.start_time.to_numpy()
    jaw, rt = jaw_abs.to_numpy(float) - st, T.rt.to_numpy(float)
    act, mod, lick = (T.ctx == 'active').to_numpy(), T['mod'].to_numpy(), T['lick'].to_numpy()
    okj = lick & (jaw > 0) & (jaw <= rt)
    sel = {'Whit': act & (mod == 'W') & lick, 'Ahit': act & (mod == 'A') & lick, 'Wmiss': act & (mod == 'W') & ~lick,
           'CR': act & (mod == 'N') & ~lick, 'FA': act & (mod == 'N') & lick}
    row = {nid: i for i, nid in enumerate(S['units'].neuron_id.to_numpy())}
    spikes = [S['spikes'][row[n]] for n in lab.neuron_id]
    dead = np.where(mod == 'W', st, np.nan)
    B = C.window_rates(spikes, st, C.WIN['base'], dead)
    ep = {'pre': st < t_learn, 'post': st >= t_learn}
    P, n = {}, {}
    for e, em in ep.items():
        for al, c in CONDS:
            k = sel[c] & em & (okj if al == 'jaw' else True)
            k = np.flatnonzero(k)
            n[f'{e}|{al}|{c}'] = len(k)
            tr = RP.T_STIM if al == 'stim' else RP.T_JAW
            if len(k) < MIN_TR:
                nb = len(RP.edges(tr)) - 1
                P[f'sub|{e}|{al}|{c}'] = P[f'raw|{e}|{al}|{c}'] = np.full((len(spikes), nb), np.nan)
                continue
            a = st[k] + (jaw[k] if al == 'jaw' else 0.0)
            P[f'sub|{e}|{al}|{c}'] = RP.psth(spikes, a, tr, dead[k], B[:, k])
            P[f'raw|{e}|{al}|{c}'] = RP.psth(spikes, a, tr, dead[k], None)
        P[f'base|{e}'] = B[:, act & em].mean(1, keepdims=True) if (act & em).any() else np.full((len(spikes), 1), np.nan)
    P['zmean'] = B[:, act].mean(1, keepdims=True)                     # z-score: one mean / SD per neuron, both epochs
    P['zsd'] = B[:, act].std(1, keepdims=True)
    keys = lab[[c for c in D.KEYS if c in lab]].reset_index(drop=True).assign(session_id=nwb_path.stem)
    return dict(keys=keys, labels=lab[CLASSES].to_numpy(bool), signs=np.stack([sg[c] for c in CLASSES], 1), P=P,
                n=pd.DataFrame([dict(session_id=nwb_path.stem, **n)]))


# ------------------------------------------------------------------ summary figure (session medians, all areas)
def summary_figure(psm, pst, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(1)
    g0 = psm[psm.area == 'all']
    s0 = pst[pst.area == 'all']
    panels = [  # title, class, window, [(ttype, measure, label)]
        ('Gated neurons, [jaw - 50, 0] ms', 'gated', 'jaw',
         [('Whit', 'd_resp', 'W hit'), ('Ahit', 'd_resp', 'A hit'), ('Whit-Ahit', 'd_resp', 'W - A')]),
        ('Gated neurons, 50-150 ms after stimulus', 'gated', 'stim',
         [('Whit', 'd_resp', 'W hit'), ('Ahit', 'd_resp', 'A hit'), ('Whit-Ahit', 'd_resp', 'W - A'), ('Wmiss', 'd_resp', 'W miss')]),
        ('Auditory-gated neurons, [jaw - 50, 0] ms', 'gated_auditory', 'jaw',
         [('Whit', 'd_resp', 'W hit'), ('Ahit', 'd_resp', 'A hit'), ('Whit-Ahit', 'd_resp', 'W - A')]),
        ('Lab-gated neurons, 50-150 ms', 'lab_gated', 'stim',
         [('Whit', 'd_resp', 'W hit'), ('Ahit', 'd_resp', 'A hit'), ('Whit-Ahit', 'd_resp', 'W - A')]),
        ('Lick-predictive neurons, [jaw - 50, 0] ms', 'lick_predictive', 'jaw',
         [('Whit', 'd_resp', 'W hit'), ('Ahit', 'd_resp', 'A hit'), ('Whit-Ahit', 'd_resp', 'W - A')]),
        ('Sensory neurons, 5-35 ms', 'sensory', 'early', [('W', 'd_resp', 'W trials'), ('A', 'd_resp', 'A trials')]),
        ('Pre-trial baseline (all trials)', None, 'base',
         [('all', 'd_base', c) for c in ('gated', 'lick_predictive', 'sensory')]),
        ('Raw window rate, W hits (no baseline subtraction)', None, None,
         [('Whit', 'd_raw', 'gated jaw'), ('Whit', 'd_raw', 'gated stim'), ('Whit', 'd_raw', 'lick-pred. jaw')]),
    ]
    raw_map = {'gated jaw': ('gated', 'jaw'), 'gated stim': ('gated', 'stim'), 'lick-pred. jaw': ('lick_predictive', 'jaw')}
    fig, axs = plt.subplots(3, 3, figsize=(15, 12))
    axs = axs.ravel()
    for ax, (title, cl, win, items) in zip(axs, panels):
        for i, (tt, m, lbl) in enumerate(items):
            if cl is None and win == 'base':
                c_, w_ = lbl, 'base'
            elif cl is None:
                c_, w_ = raw_map[lbl]
            else:
                c_, w_ = cl, win
            g = g0[(g0.cls == c_) & (g0.window == w_) & (g0.ttype == tt)]
            s = s0[(s0.cls == c_) & (s0.window == w_) & (s0.ttype == tt) & (s0.measure == m)]
            for k, coh in enumerate(('R+', 'R-')):
                v = g[g.cohort == coh][m].dropna()
                x = i + (k - 0.5) * 0.36
                ax.scatter(x + rng.uniform(-0.07, 0.07, len(v)), v, s=9, color=COL[coh], alpha=0.55, lw=0)
                if len(v):
                    ax.plot([x - 0.14, x + 0.14], [v.median()] * 2, color='k', lw=2)
                    p0 = s[f'p0_{"rplus" if coh == "R+" else "rminus"}'].iloc[0] if len(s) else np.nan
                    if np.isfinite(p0) and p0 < 0.05:
                        ax.text(x, 1.0, '#' if p0 < 0.01 else '+', ha='center', va='bottom', fontsize=9, color=COL[coh],
                                transform=ax.get_xaxis_transform())
            if len(s) and s.p_mw.iloc[0] < 0.05 and s.p_welch.iloc[0] < 0.05:
                ax.text(i, 0.93, '*' + ('*' if max(s.p_mw.iloc[0], s.p_welch.iloc[0]) < 0.01 else ''), ha='center',
                        fontsize=12, transform=ax.get_xaxis_transform())
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xticks(range(len(items)), [it[2] for it in items], fontsize=8)
        ax.set_title(title, fontsize=9, pad=14)
        ax.set_ylabel('post - pre learning trial (spks/s)', fontsize=8)
        lo, hi = np.nanpercentile(ax.collections[0].get_offsets()[:, 1] if ax.collections else [-1, 1], [0, 100])
        ax.tick_params(labelsize=7)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    ax = axs[-1]
    ax.axis('off')
    ax.text(0, 0.95, 'How to read', fontsize=10, weight='bold', va='top')
    ax.text(0, 0.85, 'Dots: sessions (median over the class\'s neurons,\n>= 3 neurons); bar: cohort median.\n'
            'Responses are sign-aligned to the label test\n(positive = more on the preferred side) and\n'
            'baseline-subtracted unless stated.\n\n'
            'Coloured + / #: cohort median != 0\n   (Wilcoxon p < 0.05 / < 0.01)\n'
            '* / **: R+ vs R- (Mann-Whitney AND Welch\n   p < 0.05 / < 0.01); uncorrected.\n\n'
            'Learning trial: canonical exact whisker curve\n(untrimmed); neural trials A1-trimmed.\n'
            f'R+ green, R- magenta.', fontsize=8, va='top', family='sans-serif')
    fig.suptitle('Firing-rate change after vs before the learning trial (all areas pooled)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    fig.savefig(str(path).replace('.pdf', '.png'), dpi=90)
    plt.close(fig)


# ------------------------------------------------------------------ PSTH figure
def psth_figure(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference
    ref = load_mouse_reference().set_index('mouse_id')
    keys = pd.concat([r['keys'] for r in res], ignore_index=True)
    labels = np.concatenate([r['labels'] for r in res])
    signs = np.concatenate([r['signs'] for r in res])
    P = {k: np.concatenate([r['P'][k] for r in res]) for k in res[0]['P']}
    coh = keys.mouse_id.map(ref['cohort']).to_numpy()
    v2 = pd.read_parquet(RP.V2_TESTS, columns=['session_id', 'electrode_group', 'cluster_id', 'area'])
    v2 = v2.assign(electrode_group=v2.electrode_group.astype(str), cluster_id=v2.cluster_id.astype(int))
    area = keys.assign(electrode_group=keys.electrode_group.astype(str), cluster_id=keys.cluster_id.astype(int)).merge(
        v2, on=['session_id', 'electrode_group', 'cluster_id'], how='left').area.to_numpy(object)
    sub = [k for k in P if k.startswith('sub|')]
    with np.errstate(all='ignore'):
        norm = np.nanmax(np.concatenate([np.abs(P[k]) for k in sub], 1), 1) + SOFT
    np.savez_compressed(str(path).replace('.pdf', '.npz'), labels=labels, classes=np.array(CLASSES), signs=signs, norm=norm,
                        cohort=coh.astype(str), area=area.astype(str), **{k.replace('|', '__'): v for k, v in P.items()},
                        **{f'key_{c}': keys[c].astype(str).to_numpy() for c in keys})
    tt = {'stim': RP.edges(RP.T_STIM)[:-1] + RP.BIN / 2, 'jaw': RP.edges(RP.T_JAW)[:-1] + RP.BIN / 2}
    with PdfPages(path) as pdf:
        for mode in ('sub', 'raw'):
            for i, cl in enumerate(CLASSES):
                fig, axs = plt.subplots(2, len(CONDS), figsize=(2.6 * len(CONDS), 5.6), sharex='col', sharey=True,
                                        squeeze=False)
                for r, c_ in enumerate(('R+', 'R-')):
                    m = labels[:, i] & (coh == c_)
                    sg = signs[m, i][:, None]
                    nr = norm[m][:, None] if mode == 'sub' else 1.0
                    for j, (al, cond) in enumerate(CONDS):
                        ax = axs[r, j]
                        if al == 'stim':
                            ax.axvspan(50, 150, color='#f0eef7', lw=0, zorder=0)
                            ax.axvspan(5, 35, color='#e4e0f1', lw=0, zorder=0)
                        else:
                            ax.axvspan(-50, 0, color='#e4e0f1', lw=0, zorder=0)
                        for e, ls, lw in (('pre', '--', 1.0), ('post', '-', 1.5)):
                            X = P[f'{mode}|{e}|{al}|{cond}'][m] * sg / nr
                            ok = np.isfinite(X).any(1)
                            with np.errstate(all='ignore'):
                                mu = np.nanmean(X[ok], 0)
                                se = np.nanstd(X[ok], 0) / np.sqrt(max(1, ok.sum()))
                            ax.plot(tt[al] * 1000, mu, color=CCOL[cond], ls=ls, lw=lw,
                                    label=f'{e} (n = {int(ok.sum())})')
                            ax.fill_between(tt[al] * 1000, mu - se, mu + se, color=CCOL[cond], alpha=0.15, lw=0)
                        ax.axvline(0, color='k', lw=0.5)
                        ax.axhline(0, color='k', lw=0.3)
                        if r == 0:
                            ax.set_title(f'{NAMES[cond]}, {"stimulus" if al == "stim" else "jaw onset"}', fontsize=8)
                        if j == 0:
                            b = P['base|pre'][m].ravel(), P['base|post'][m].ravel()
                            ax.set_ylabel(f'{c_}  ({m.sum()} neurons, {keys[m].session_id.nunique()} ses.)\n'
                                          f'baseline {np.nanmean(b[0]):.1f} -> {np.nanmean(b[1]):.1f} spks/s\n'
                                          + ('norm. Δ rate' if mode == 'sub' else 'rate x sign (spks/s)'), fontsize=7)
                        if r == 1:
                            ax.set_xlabel('time (ms)', fontsize=7)
                        ax.legend(fontsize=5.5, frameon=False, loc='upper left')
                        ax.tick_params(labelsize=6)
                        for sp in ('top', 'right'):
                            ax.spines[sp].set_visible(False)
                fig.suptitle(f'{cl} neurons: before (dashed) vs after (solid) the learning trial; '
                             + ('baseline-subtracted, sign-aligned, soft-normalised (one factor per neuron for both epochs)'
                                if mode == 'sub' else 'raw rates (no baseline subtraction), sign-aligned') +
                             '; mean +- SEM over neurons; all areas', fontsize=9)
                fig.tight_layout(rect=(0, 0, 1, 0.95))
                pdf.savefig(fig)
                plt.close(fig)
        # z-scored check (pooled): (rate - neuron's baseline mean) / (baseline SD + Z_EPS), one mean / SD for both epochs
        zsd = P['zsd'] + Z_EPS
        for i, cl in enumerate(CLASSES):
            fig, axs = plt.subplots(2, len(CONDS), figsize=(2.6 * len(CONDS), 5.6), sharex='col', sharey=True, squeeze=False)
            for r, c_ in enumerate(('R+', 'R-')):
                m = labels[:, i] & (coh == c_)
                for j, (al, cond) in enumerate(CONDS):
                    ax = axs[r, j]
                    for e, ls, lw in (('pre', '--', 1.0), ('post', '-', 1.5)):
                        X = (P[f'raw|{e}|{al}|{cond}'][m] - P['zmean'][m]) * signs[m, i][:, None] / zsd[m]
                        draw_line(ax, tt[al], X, CCOL[cond], ls, lw, e)
                    deco(ax, al, r, j, f'{c_} ({m.sum()} neurons)' + chr(10) + 'z (baseline SD)', cond)
            fig.suptitle(f'{cl} neurons, z-scored check: (rate - baseline mean) / (baseline SD + {Z_EPS} spks/s), one mean / SD '
                         f'per neuron for both epochs; sign-aligned; before (dashed) vs after (solid) the learning trial; all areas',
                         fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)
        # per area (soft-normalised): areas with >= MIN_AREA_COH neurons of the class in each cohort
        for cl in [c for c in ['gated', 'gated_auditory', 'gated_auditory_strict', 'lick_predictive', 'lab_gated', 'sensory']
                   if c in CLASSES]:
            ci = CLASSES.index(cl)
            df = pd.DataFrame({'area': area, 'coh': coh})[labels[:, ci]].dropna()
            cnt = df.groupby(['area', 'coh']).size().unstack(fill_value=0)
            for c_ in ('R+', 'R-'):
                if c_ not in cnt:
                    cnt[c_] = 0
            ok = cnt[(cnt['R+'] >= MIN_AREA_COH) & (cnt['R-'] >= MIN_AREA_COH)]
            areas = ok.sum(1).sort_values(ascending=False).index[:MAX_AREAS].tolist()
            if not areas:
                continue
            conds = [('stim', 'Whit'), ('stim', 'Ahit'), ('jaw', 'Whit'), ('jaw', 'Ahit')]
            fig, axs = plt.subplots(len(areas), 2 * len(conds), figsize=(2.1 * 2 * len(conds), 1.75 * len(areas)),
                                    sharex='col', squeeze=False)
            for r, a in enumerate(areas):
                for k, c_ in enumerate(('R+', 'R-')):
                    m = labels[:, ci] & (coh == c_) & (area == a)
                    for j, (al, cond) in enumerate(conds):
                        ax = axs[r, k * len(conds) + j]
                        for e, ls, lw in (('pre', '--', 1.0), ('post', '-', 1.5)):
                            X = P[f'sub|{e}|{al}|{cond}'][m] * signs[m, ci][:, None] / norm[m][:, None]
                            draw_line(ax, tt[al], X, CCOL[cond], ls, lw, e, legend=False)
                        ax.axvline(0, color='k', lw=0.4)
                        ax.axhline(0, color='k', lw=0.3)
                        ax.set_ylim(-0.08, 0.32)
                        if r == 0:
                            ax.set_title(f'{c_}: {NAMES[cond]}, {"stim" if al == "stim" else "jaw"}', fontsize=7,
                                         color=COL[c_])
                        if k * len(conds) + j == 0:
                            ax.set_ylabel(f'{a}' + chr(10) + f'R+ {int(ok.loc[a, "R+"])} / R- {int(ok.loc[a, "R-"])} neurons',
                                          fontsize=7)
                        ax.tick_params(labelsize=5)
                        for sp in ('top', 'right'):
                            ax.spines[sp].set_visible(False)
            fig.suptitle(f'{cl} neurons per area (v2 area; >= {MIN_AREA_COH} neurons per cohort): before (dashed) vs after '
                         f'(solid) the learning trial; baseline-subtracted, sign-aligned, soft-normalised (same factor both '
                         f'epochs); left 4 columns R+, right 4 R-', fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            plt.close(fig)


def draw_line(ax, t, X, col, ls, lw, lab, legend=True):
    ok = np.isfinite(X).any(1)
    with np.errstate(all='ignore'):
        mu = np.nanmean(X[ok], 0)
        se = np.nanstd(X[ok], 0) / np.sqrt(max(1, ok.sum()))
    ax.plot(t * 1000, mu, color=col, ls=ls, lw=lw, label=f'{lab} (n = {int(ok.sum())})')
    ax.fill_between(t * 1000, mu - se, mu + se, color=col, alpha=0.15, lw=0)
    if legend:
        ax.legend(fontsize=5.5, frameon=False, loc='upper left')


def deco(ax, al, r, j, ylabel, cond):
    ax.axvline(0, color='k', lw=0.5)
    ax.axhline(0, color='k', lw=0.3)
    if r == 0:
        ax.set_title(f'{NAMES[cond]}, {"stimulus" if al == "stim" else "jaw onset"}', fontsize=8)
    if j == 0:
        ax.set_ylabel(ylabel, fontsize=7)
    if r == 1:
        ax.set_xlabel('time (ms)', fontsize=7)
    ax.tick_params(labelsize=6)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def main():
    import run_roc as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--n-proc', type=int, default=10)
    a = ap.parse_args()
    sessions = a.sessions or sorted(pd.read_parquet(RP.V2_TESTS, columns=['session_id']).session_id.unique())
    psm = pd.read_csv(RL.OUT / 'pre_post_session_medians.csv')
    pst = pd.read_csv(RL.OUT / 'pre_post_stats.csv')
    if not RL.ONLY:
        summary_figure(psm, pst, RL.OUT / 'learning_summary.pdf')
    todo = [(R.NWB_DIR / f'{s}.nwb', R.RES / s[:5] / 'whisker_0' / 'roc_analysis') for s in sessions]
    with mp.get_context('fork').Pool(a.n_proc) as pool:
        res = [r for r in pool.map(session_job, todo) if r is not None]
    psth_figure(res, RL.OUT / 'learning_psths.pdf')
    pd.concat([r['n'] for r in res]).to_csv(RL.OUT / 'learning_psths_trial_counts.csv', index=False)
    print(f'[roc_decision_learning_psth] {len(res)} sessions', flush=True)


if __name__ == '__main__':
    main()
