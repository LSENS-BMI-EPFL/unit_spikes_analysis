#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/decision/roc_decision_passive.py
@time: 2026-11-30

(1) Passive pre -> post responses of the roc_decision classes (no licking, no task): does the cohort-dependent change of
whisker responses seen in active trials also appear in passive trials before vs after the session's active block?
(2) Example neurons: rasters and PSTHs of whisker and auditory hits before vs after the learning trial.

Passive: roc_core.select_trials (ephys_utilities get_passive_epochs rule 'mid', passive lick trials dropped); mice with
passive pre AND post (keep_passive_data), passive-excluded probes dropped (keep_passive_units). Per neuron of a class
(full-session labels; selection uses active trials only, except gated_auditory_strict, which requires no passive-pre
auditory response, so its passive AUDITORY change is selection-biased and reported only for completeness), per modality
(whisker, auditory) and window (early 5-35 ms, late 50-150 ms): mean single-trial rate minus the trial's baseline
(-1 s..-15 ms; whisker dead zone removed) in passive pre and post; change = post - pre (spks/s, sign-aligned by the
class's label test), raw-rate and baseline changes; W - A change per neuron. Session = unit (median over >= MIN_NEURONS
neurons); per cohort Wilcoxon vs 0; R+ vs R- Mann-Whitney + Welch. PSTHs (10 ms bins) pre vs post per class x cohort.
Examples: neurons of gated_auditory_strict (selected without whisker trials) with the largest W - A change after the
learning trial (roc_decision_learning pre_post_neurons, 50-150 ms, >= MIN_EX trials per epoch), two R+ (increase) and two
R- (decrease), different areas where possible; A1-trimmed active trials, stimulus-aligned rasters in time order.
Output: combined_results_ks4/roc_decision/passive/{passive_neurons.parquet, passive_session_medians.csv, passive_stats.csv,
        roc_decision_passive.pdf, example_neurons.pdf / .png}
Run (haas, after roc_decision.py and the auditory-gated learning run): same env; roc_decision_passive.py --sessions <ids>
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind, wilcoxon

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                       # decision/ + roc_analysis/ (roc_core, run_roc)
import roc_core as C                                                  # noqa: E402
import roc_decision as D                                              # noqa: E402
import roc_decision_learning as RL                                    # noqa: E402
import roc_decision_psth as RP                                        # noqa: E402

OUT = RL.RES / 'roc_decision' / 'passive'
CLASSES = ['sensory', 'gated', 'gated_auditory', 'gated_auditory_strict', 'lick_predictive']
WINS = {'early': C.WIN['post'], 'late': (0.050, 0.150)}
MIN_NEURONS, MIN_TR, MIN_EX, SOFT = 3, 5, 10, 5.0
COL = RL.COL
EX_SRC = RL.RES / 'roc_decision' / 'learning_gated_auditory_gated_auditory_strict' / 'pre_post_neurons.parquet'


# ------------------------------------------------------------------ passive
def session_job(args):
    nwb_path, od = args
    import ephys_utilities.helpers.data_utils as DU
    mid = nwb_path.name[:5]
    fl, ft = od / f'{mid}_roc_decision_labels.csv', od / f'{mid}_roc_decision.csv'
    if not fl.exists() or not len(DU.keep_passive_data(pd.DataFrame({'mouse_id': [mid]}))):
        return None
    L = pd.read_csv(fl)
    lab = L[L.testable.astype(bool) & L.bc_label.isin(D.QC_LABELS) & L[CLASSES].any(axis=1)]
    lab = DU.keep_passive_units(lab.assign(session_id=nwb_path.stem)).reset_index(drop=True)
    if not len(lab):
        return None
    tests = pd.read_csv(ft, usecols=['neuron_id', 'analysis_type', 'selectivity'])
    selr = tests.pivot_table(index='neuron_id', columns='analysis_type', values='selectivity').reindex(lab.neuron_id)
    sg = RP.label_signs(selr, len(lab))
    S = C.load_session(nwb_path)
    T = C.select_trials(S['trials'])
    if not ((T.ctx == 'passive_pre').any() and (T.ctx == 'passive_post').any()):
        return None
    st, mod = T.start_time.to_numpy(), T['mod'].to_numpy()
    row = {nid: i for i, nid in enumerate(S['units'].neuron_id.to_numpy())}
    spikes = [S['spikes'][row[n]] for n in lab.neuron_id]
    dead = np.where(mod == 'W', st, np.nan)
    B = C.window_rates(spikes, st, C.WIN['base'], dead)
    rows, P = [], {}
    for m in ('W', 'A'):
        idx = {e: np.flatnonzero((T.ctx == f'passive_{e}').to_numpy() & (mod == m)) for e in ('pre', 'post')}
        if min(len(v) for v in idx.values()) < MIN_TR:
            continue
        for e, k in idx.items():
            P[f'{m}|{e}'] = RP.psth(spikes, st[k], RP.T_STIM, dead[k], B[:, k])
        R = {(w, e): C.window_rates(spikes, st[k], WINS[w], dead[k]) for w in WINS for e, k in idx.items()}
        Bm = {e: B[:, k].mean(1) for e, k in idx.items()}
        for cl in CLASSES:
            for u in np.flatnonzero(lab[cl].to_numpy(bool)):
                s = sg[cl][u]
                for w in WINS:
                    raw = {e: R[(w, e)][u].mean() for e in idx}
                    resp = {e: raw[e] - Bm[e][u] for e in idx}
                    rows.append(dict(neuron_id=lab.neuron_id[u], electrode_group=str(lab.electrode_group[u]),
                                     cluster_id=int(lab.cluster_id[u]), cls=cl, mod=m, window=w,
                                     n_pre=len(idx['pre']), n_post=len(idx['post']), pre=s * resp['pre'],
                                     post=s * resp['post'], d_resp=s * (resp['post'] - resp['pre']),
                                     d_raw=s * (raw['post'] - raw['pre']), d_base=s * (Bm['post'][u] - Bm['pre'][u])))
    if not rows:
        return None
    keys = lab[[c for c in D.KEYS if c in lab]].assign(session_id=nwb_path.stem).reset_index(drop=True)
    return dict(rows=pd.DataFrame(rows).assign(mouse_id=mid, session_id=nwb_path.stem), keys=keys,
                labels=lab[CLASSES].to_numpy(bool), signs=np.stack([sg[c] for c in CLASSES], 1), P=P)


def two(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return (mannwhitneyu(a, b).pvalue, ttest_ind(a, b, equal_var=False).pvalue) if min(len(a), len(b)) >= 3 else (np.nan, np.nan)


def wil(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return wilcoxon(a).pvalue if len(a) >= 5 and np.any(a != 0) else np.nan


def session_medians(d):
    out = []
    for (sid, cl, w), g in d.groupby(['session_id', 'cls', 'window']):
        for m, h in g.groupby('mod'):
            if h.neuron_id.nunique() >= MIN_NEURONS:
                out.append(dict(session_id=sid, cohort=g.cohort.iloc[0], cls=cl, window=w, mod=m,
                                **{k: h[k].median() for k in ('pre', 'post', 'd_resp', 'd_raw', 'd_base')}))
        p = g.pivot_table(index='neuron_id', columns='mod', values='d_resp')
        if {'W', 'A'} <= set(p.columns):
            dl = (p.W - p.A).dropna()
            if len(dl) >= MIN_NEURONS:
                out.append(dict(session_id=sid, cohort=g.cohort.iloc[0], cls=cl, window=w, mod='W-A', d_resp=dl.median()))
    return pd.DataFrame(out)


def stats(sm):
    rows = []
    for (cl, w, m), g in sm.groupby(['cls', 'window', 'mod']):
        for meas in ('d_resp', 'd_raw', 'd_base'):
            if meas not in g or g[meas].notna().sum() == 0:
                continue
            a, b = g[g.cohort == 'R+'][meas], g[g.cohort == 'R-'][meas]
            pm, pw = two(a, b)
            rows.append(dict(cls=cl, window=w, mod=m, measure=meas, n_rplus=int(a.notna().sum()), n_rminus=int(b.notna().sum()),
                             med_rplus=a.median(), med_rminus=b.median(), p0_rplus=wil(a), p0_rminus=wil(b), p_mw=pm,
                             p_welch=pw))
    return pd.DataFrame(rows)


def passive_figure(sm, stt, res, coh_of, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rng = np.random.default_rng(0)
    keys = pd.concat([r['keys'] for r in res], ignore_index=True)
    labels = np.concatenate([r['labels'] for r in res])
    signs = np.concatenate([r['signs'] for r in res])
    coh = keys.mouse_id.map(coh_of).to_numpy()
    Pk = sorted({k for r in res for k in r['P']})
    nb = len(RP.edges(RP.T_STIM)) - 1
    P = {k: np.concatenate([r['P'].get(k, np.full((len(r['keys']), nb), np.nan)) for r in res]) for k in Pk}
    with np.errstate(all='ignore'):
        norm = np.nanmax(np.concatenate([np.abs(v) for v in P.values()], 1), 1) + SOFT
    t = (RP.edges(RP.T_STIM)[:-1] + RP.BIN / 2) * 1000
    with PdfPages(path) as pdf:
        # summary: change per class, window
        fig, axs = plt.subplots(2, len(CLASSES), figsize=(3.3 * len(CLASSES), 7.5), squeeze=False)
        for i, w in enumerate(WINS):
            for j, cl in enumerate(CLASSES):
                ax = axs[i, j]
                for x0, m in enumerate(('W', 'A', 'W-A')):
                    g = sm[(sm.cls == cl) & (sm.window == w) & (sm['mod'] == m)]
                    s = stt[(stt.cls == cl) & (stt.window == w) & (stt['mod'] == m) & (stt.measure == 'd_resp')]
                    for k, c_ in enumerate(('R+', 'R-')):
                        v = g[g.cohort == c_].d_resp.dropna()
                        x = x0 + (k - 0.5) * 0.36
                        ax.scatter(x + rng.uniform(-0.07, 0.07, len(v)), v, s=8, color=COL[c_], alpha=0.55, lw=0)
                        if len(v):
                            ax.plot([x - 0.14, x + 0.14], [v.median()] * 2, color='k', lw=2)
                    if len(s):
                        s = s.iloc[0]
                        lab_ = ''.join(['+' if s.p0_rplus < 0.05 else '', '-' if s.p0_rminus < 0.05 else '',
                                        '*' if (s.p_mw < 0.05 and s.p_welch < 0.05) else ''])
                        ax.text(x0, 1.0, lab_, ha='center', va='bottom', fontsize=9, transform=ax.get_xaxis_transform())
                ax.axhline(0, color='k', lw=0.6)
                ax.set_xticks(range(3), ['whisker', 'auditory', 'W - A'], fontsize=7)
                ax.set_title(f'{cl}, {w} {"5-35" if w == "early" else "50-150"} ms', fontsize=8, pad=12)
                if j == 0:
                    ax.set_ylabel('passive post - pre (spks/s)', fontsize=8)
                ax.tick_params(labelsize=7)
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
        fig.suptitle('Passive responses after vs before the active session (no licking). Dots: sessions (median over neurons); '
                     '+ / - : R+ / R- != 0 (Wilcoxon p < 0.05); * R+ vs R- (MW and Welch p < 0.05). '
                     'gated_auditory_strict auditory column selection-biased (passive-pre used in its definition)', fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        pdf.savefig(fig)
        plt.close(fig)
        # PSTHs
        for i, cl in enumerate(CLASSES):
            fig, axs = plt.subplots(2, 2, figsize=(8.5, 5.5), sharex=True, sharey=True, squeeze=False)
            for r, c_ in enumerate(('R+', 'R-')):
                msk = labels[:, i] & (coh == c_)
                for j, (m, col) in enumerate((('W', '#1a7f37'), ('A', '#2b59c3'))):
                    ax = axs[r, j]
                    ax.axvspan(5, 35, color='#e4e0f1', lw=0, zorder=0)
                    ax.axvspan(50, 150, color='#f0eef7', lw=0, zorder=0)
                    for e, ls, lw in (('pre', '--', 1.0), ('post', '-', 1.5)):
                        k = f'{m}|{e}'
                        if k not in P:
                            continue
                        X = P[k][msk] * signs[msk, i][:, None] / norm[msk][:, None]
                        RPL_draw(ax, t, X, col, ls, lw, f'passive {e}')
                    ax.axvline(0, color='k', lw=0.5)
                    ax.axhline(0, color='k', lw=0.3)
                    ax.set_title(f'{c_}: {"whisker" if m == "W" else "auditory"} (passive)', fontsize=8, color=COL[c_])
                    if j == 0:
                        ax.set_ylabel(f'{int(msk.sum())} neurons\nnorm. Δ rate', fontsize=7)
                    if r == 1:
                        ax.set_xlabel('time from stimulus (ms)', fontsize=7)
                    ax.tick_params(labelsize=6)
                    for sp in ('top', 'right'):
                        ax.spines[sp].set_visible(False)
            fig.suptitle(f'{cl} neurons: passive pre (dashed) vs post (solid); baseline-subtracted, sign-aligned, '
                         f'soft-normalised (one factor per neuron); mean +- SEM', fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            pdf.savefig(fig)
            plt.close(fig)


def RPL_draw(ax, t, X, col, ls, lw, lab):
    ok = np.isfinite(X).any(1)
    with np.errstate(all='ignore'):
        mu, se = np.nanmean(X[ok], 0), np.nanstd(X[ok], 0) / np.sqrt(max(1, ok.sum()))
    ax.plot(t, mu, color=col, ls=ls, lw=lw, label=f'{lab} (n = {int(ok.sum())})')
    ax.fill_between(t, mu - se, mu + se, color=col, alpha=0.15, lw=0)
    ax.legend(fontsize=6, frameon=False, loc='upper right')


# ------------------------------------------------------------------ example neurons
def pick_examples(coh_of):
    d = pd.read_parquet(EX_SRC)
    d = d[(d.cls == 'gated_auditory_strict') & (d.window == 'stim') & d.ttype.isin(['Whit', 'Ahit'])]
    p = d.pivot_table(index=['session_id', 'neuron_id', 'electrode_group', 'cluster_id', 'area', 'cohort'], columns='ttype',
                      values=['d_resp', 'pre_resp', 'n_pre', 'n_post']).dropna()
    p.columns = [f'{a}_{b}' for a, b in p.columns]
    p = p.reset_index()
    p = p[(p.n_pre_Whit >= MIN_EX) & (p.n_post_Whit >= MIN_EX) & (p.n_pre_Ahit >= MIN_EX) & (p.n_post_Ahit >= MIN_EX)]
    p = p[(p.pre_resp_Ahit > 0)]
    p['wa'] = p.d_resp_Whit - p.d_resp_Ahit
    p['score'] = p.wa / (p.d_resp_Ahit.abs() + 1)
    picks = []
    for c_, asc in (('R+', False), ('R-', True)):
        q = p[p.cohort == c_].sort_values('score', ascending=asc)
        q = q[(q.d_resp_Whit > 0) if c_ == 'R+' else (q.d_resp_Whit < 0)]
        seen = set()
        for _, r in q.iterrows():
            if r.area in seen or r.session_id in {x.session_id for x in picks}:
                continue
            picks.append(r)
            seen.add(r.area)
            if len(seen) == 2:
                break
    return pd.DataFrame(picks)


def example_figure(ex, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2 * len(ex), figsize=(3.0 * 2 * len(ex), 6.2), gridspec_kw=dict(height_ratios=[2.2, 1]),
                            squeeze=False)
    tr = (-0.2, 0.5)
    e = RP.edges(tr)
    t = (e[:-1] + RP.BIN / 2) * 1000
    for i, (_, r) in enumerate(ex.iterrows()):
        S = C.load_session(pathlib.Path('/mnt/lsens-analysis/Axel_Bisi/NWB_ks4') / f'{r.session_id}.nwb')
        T = C.select_trials(S['trials'], trim='a1')
        t_learn = RL.learning_time(r.session_id[:5], r.session_id)
        sp = S['spikes'][int(np.flatnonzero(S['units'].neuron_id.to_numpy() == r.neuron_id)[0])]
        st, mod, lick = T.start_time.to_numpy(), T['mod'].to_numpy(), T['lick'].to_numpy()
        act = (T.ctx == 'active').to_numpy()
        for j, (m, col, nm) in enumerate((('W', '#1a7f37', 'whisker hits'), ('A', '#2b59c3', 'auditory hits'))):
            k = np.flatnonzero(act & (mod == m) & lick)
            axr, axp = axs[0, 2 * i + j], axs[1, 2 * i + j]
            n_pre = int((st[k] < t_learn).sum())
            for y, tk in enumerate(st[k]):
                x = sp[(sp >= tk + tr[0]) & (sp < tk + tr[1])] - tk
                if m == 'W':
                    x = x[(x < C.DEAD[0]) | (x > C.DEAD[1])]
                axr.vlines(x * 1000, y, y + 0.9, color=col if tk >= t_learn else '#9a9a9a', lw=0.6)
            axr.axhline(n_pre, color='k', lw=0.8, ls='--')
            axr.text(tr[1] * 1000, n_pre, ' learning\n trial', fontsize=6, va='center')
            axr.set_xlim(tr[0] * 1000, tr[1] * 1000)
            axr.set_ylim(len(k), 0)
            axr.set_title(f'{nm}' if j else f'{r.area}, {r.cohort} ({r.session_id[:5]})\n{nm}', fontsize=8)
            if j == 0:
                axr.set_ylabel('trial (time order)', fontsize=7)
            for ep, kk, ls, c2 in (('before', k[st[k] < t_learn], '--', '#9a9a9a'), ('after', k[st[k] >= t_learn], '-', col)):
                if not len(kk):
                    continue
                c = np.array([np.histogram(sp - tk, e)[0] for tk in st[kk]], float) / RP.BIN
                if m == 'W':
                    c[:, (e[:-1] < C.DEAD[1]) & (e[1:] > C.DEAD[0])] = np.nan
                mu = np.convolve(np.nan_to_num(np.nanmean(c, 0)), np.ones(3) / 3, mode='same')
                axp.plot(t, mu, color=c2, ls=ls, lw=1.3, label=f'{ep} (n = {len(kk)})')
            axp.axvspan(50, 150, color='#f0eef7', lw=0, zorder=0)
            axp.axvline(0, color='k', lw=0.5)
            axp.set_xlabel('time from stimulus (ms)', fontsize=7)
            if j == 0:
                axp.set_ylabel('rate (spks/s)', fontsize=7)
            axp.legend(fontsize=6, frameon=False)
            for ax in (axr, axp):
                ax.tick_params(labelsize=6)
                for s_ in ('top', 'right'):
                    ax.spines[s_].set_visible(False)
    fig.suptitle('Example auditory-gated neurons (selected without whisker trials): whisker and auditory hits before (grey) '
                 'vs after (colour) the learning trial; A1-trimmed active trials; shading = 50-150 ms', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    fig.savefig(str(path).replace('.pdf', '.png'), dpi=110)
    plt.close(fig)


def main():
    import run_roc as R
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--n-proc', type=int, default=10)
    a = ap.parse_args()
    sessions = a.sessions or sorted(pd.read_parquet(RP.V2_TESTS, columns=['session_id']).session_id.unique())
    coh_of = load_mouse_reference().set_index('mouse_id')['cohort']
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(R.NWB_DIR / f'{s}.nwb', R.RES / s[:5] / 'whisker_0' / 'roc_analysis') for s in sessions]
    with mp.get_context('fork').Pool(a.n_proc) as pool:
        res = [r for r in pool.map(session_job, todo) if r is not None]
    d = pd.concat([r['rows'] for r in res], ignore_index=True)
    d['cohort'] = d.mouse_id.map(coh_of)
    d.to_parquet(OUT / 'passive_neurons.parquet', index=False)
    sm = session_medians(d)
    stt = stats(sm)
    sm.to_csv(OUT / 'passive_session_medians.csv', index=False)
    stt.to_csv(OUT / 'passive_stats.csv', index=False)
    passive_figure(sm, stt, res, coh_of, OUT / 'roc_decision_passive.pdf')
    ex = pick_examples(coh_of)
    ex.to_csv(OUT / 'example_neurons.csv', index=False)
    example_figure(ex, OUT / 'example_neurons.pdf')
    pd.set_option('display.width', 250)
    print(f'{len(res)} sessions with passive pre and post; by cohort:',
          d.drop_duplicates('session_id').cohort.value_counts().to_dict())
    print(stt[stt.measure.isin(['d_resp', 'd_base'])].round(3).to_string(index=False))
    print(ex[['session_id', 'area', 'cohort', 'd_resp_Whit', 'd_resp_Ahit', 'pre_resp_Whit', 'pre_resp_Ahit']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
