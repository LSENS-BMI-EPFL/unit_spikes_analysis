#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/decision/roc_decision_learning.py
@time: 2026-11-30

Learning predictions for the roc_decision.py classes (schematic: whisker pathway gains access to the existing,
modality-general go pathway). Trial by trial, against the session's learning curve.

Trials: roc_core.select_trials(trim='a1') (keep_active_trials + rule A1 end trim: tail after the last lick dropped when it
  holds >= 5 whisker and >= 1 auditory trial). Learning curve: exact grid HMM (learning_curve_exact.fit_exact, sigma 1,
  as the canonical *_learning_curve_exact.h5) REFIT on the trimmed active trials; p_w = whisker-hit probability at each
  whisker trial, interpolated in time onto the other trials (p_fa likewise from the no-stimulus curve).
Neurons: the roc_decision labels (full-session classification, testable good + MUA), sign-aligned by the label test as in
  roc_decision_psth. Area = rastermap v2 area (v2 stable neurons; others only in 'all').
Per neuron, class window, trial type: single-trial rate minus the trial's baseline (-1 s..-15 ms);
  rho_perf = Spearman(response, p_w), rho_time = Spearman(response, trial time), and the mean response in p_w bins
  PERF_BINS (normalised by the neuron's max |bin mean| + SOFT spks/s across its trial types).
  windows   sensory: early 5-35 ms on W (hit + miss) and A trials; lick_predictive: jaw [-50, 0] on W hit / A hit;
            gated, lab_gated: jaw [-50, 0] and stim 50-150 ms on W hit / A hit (+ W miss for stim 50-150).
  delta     rho_perf(W hit) - rho_perf(A hit) per neuron (A hits = same-neuron control for time and state).
Phases: all trials; rise = trials up to the peak of the session's whisker curve (learning in R+); fall = after the
  peak (R-: learning to withhold unrewarded whisker licks; R+: late whisker-specific decline; auditory hits stay ~0.97).
Predictions
  P1  gated neurons: whisker-hit responses follow learning (rho_perf != 0), auditory-hit responses do not (delta != 0)
  P2  cohort: rho_perf(W hit) and delta > 0 in R+ (rewarded whisker licks), <= 0 in R- (unrewarded)
  P3  ends of the chain: sensory early transient and lick-predictive ramp change little (rho_perf ~ 0, delta ~ 0)
Stats: session = unit (median over its neurons, >= MIN_NEURONS); per cohort Wilcoxon signed-rank vs 0; R+ vs R-
  Mann-Whitney + Welch; uncorrected (exploratory).
Output: combined_results_ks4/roc_decision/learning/{neuron_trials.parquet, session_medians.csv, stats.csv,
        perf_bins.csv, roc_decision_learning.pdf, schematic.pdf / .png}
Run (haas, after roc_decision.py): same env; roc_decision_learning.py --sessions <ids> --n-proc 20
"""
from __future__ import annotations

import argparse
import importlib.util
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, ttest_ind, wilcoxon

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                       # decision/ + roc_analysis/ (roc_core, run_roc)
import roc_core as C                                                  # noqa: E402
import roc_decision as D                                              # noqa: E402
import roc_decision_psth as RP                                        # noqa: E402

LCE_PATH = pathlib.Path(os.environ.get('LCE_PATH', os.path.expanduser(
    '~/code/ibl-ai-agent/projects/ssl-paper-figures/learning_curve_exact.py')))
_s = importlib.util.spec_from_file_location('learning_curve_exact', LCE_PATH)
LCE = importlib.util.module_from_spec(_s)
_s.loader.exec_module(LCE)

RES = pathlib.Path(os.environ.get('ROC_RESULTS', '/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4'))
ONLY = [c for c in os.environ.get('LEARN_CLASSES', '').split(',') if c]   # restrict classes (separate output folder)
LABEL_TAG = os.environ.get('CV_LABEL_TAG', '')     # e.g. '_odd': labels from roc_decision ROC_DEC_SUBSET=odd
TEST_HALF = os.environ.get('CV_TEST_HALF', '')     # 'even' / 'odd': neural trials of that half only
OUT = RES / 'roc_decision' / ('learning' + (f'_cv_label{LABEL_TAG}_test_{TEST_HALF}' if TEST_HALF else '')
                              + (('_' + '_'.join(ONLY)) if ONLY else ''))
WIN = {'early': C.WIN['post'], 'jaw': (-0.050, 0.0), 'stim': (0.050, 0.150)}
SPEC = {  # class: [(window, anchor, trial types)]
    'sensory': [('early', 'stim', ('W', 'A'))],
    'lick_predictive': [('jaw', 'jaw', ('Whit', 'Ahit'))],
    'gated': [('jaw', 'jaw', ('Whit', 'Ahit')), ('stim', 'stim', ('Whit', 'Ahit', 'Wmiss'))],
    'lab_gated': [('jaw', 'jaw', ('Whit', 'Ahit')), ('stim', 'stim', ('Whit', 'Ahit', 'Wmiss'))],
    'gated_auditory': [('jaw', 'jaw', ('Whit', 'Ahit')), ('stim', 'stim', ('Whit', 'Ahit', 'Wmiss'))],
    'gated_auditory_strict': [('jaw', 'jaw', ('Whit', 'Ahit')), ('stim', 'stim', ('Whit', 'Ahit', 'Wmiss'))],
}
CLASSES = ONLY or list(SPEC)
AREAS = ['all', 'SSp-bfd', 'SSs', 'AUD', 'MO-wM1', 'MO-wM2', 'MO-FC', 'ORB', 'mPFC', 'DMS', 'DLS', 'MO-ALM', 'MO-tjM1']
PERF_BINS = np.array([0.0, 0.25, 0.5, 0.75, 1.0001])
MIN_TR, MIN_NEURONS, SOFT = 8, 3, 5.0
MIN_PP = 4                             # trials of the type before and after the learning trial
SIGMA = 1.0
COL = {'R+': '#00B400', 'R-': '#C800C8'}


# ------------------------------------------------------------------ learning curve
def curve_at_trials(T):
    """p_w and p_fa (exact HMM refit on the A1-trimmed active trials) at every trial of T (NaN outside active)"""
    act = (T.ctx == 'active').to_numpy()
    st = T.start_time.to_numpy(float)
    out = {}
    for tt, key in (('whisker_trial', 'p_w'), ('no_stim_trial', 'p_fa')):
        m = act & (T.trial_type == tt).to_numpy()
        p = np.full(len(T), np.nan)
        if m.sum() >= 3:
            pm = LCE.summarize(LCE.fit_exact(T.lick_flag.to_numpy()[m].astype(int), SIGMA), 80)[0]
            p[act] = np.interp(st[act], st[m], pm)
        out[key] = p
    return out


# ------------------------------------------------------------------ session
def session_job(args):
    nwb_path, od = args
    mid = nwb_path.name[:5]
    fl, ft = od / f'{mid}_roc_decision_labels{LABEL_TAG}.csv', od / f'{mid}_roc_decision{LABEL_TAG}.csv'
    if not fl.exists():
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
    jaw_abs = C.jaw_onsets(S['path'], T)
    if jaw_abs is None:
        return None
    st = T.start_time.to_numpy()
    jaw, rt = jaw_abs.to_numpy(float) - st, T.rt.to_numpy(float)
    cur = curve_at_trials(T)                                          # behaviour: all trimmed active trials
    if TEST_HALF:
        T = D.keep_half(T, TEST_HALF)                                 # neural trials: held-out half only
    act, mod, lick = (T.ctx == 'active').to_numpy(), T['mod'].to_numpy(), T['lick'].to_numpy()
    ok_jaw = lick & (jaw > 0) & (jaw <= rt)
    tsel = {'W': act & (mod == 'W'), 'A': act & (mod == 'A'), 'Whit': act & (mod == 'W') & lick,
            'Ahit': act & (mod == 'A') & lick, 'Wmiss': act & (mod == 'W') & ~lick}
    row = {nid: i for i, nid in enumerate(S['units'].neuron_id.to_numpy())}
    spikes = [S['spikes'][row[n]] for n in lab.neuron_id]
    dead = np.where(mod == 'W', st, np.nan)
    B = C.window_rates(spikes, st, C.WIN['base'], dead)
    wm = act & (mod == 'W') & np.isfinite(cur['p_w'])
    t_peak = st[wm][int(np.argmax(cur['p_w'][wm]))] if wm.any() else np.inf
    phases = {'all': np.ones(len(T), bool), 'rise': st <= t_peak, 'fall': st > t_peak}
    rows = []
    for cl in CLASSES:
        m = lab[cl].to_numpy(bool)
        if not m.any():
            continue
        ui = np.flatnonzero(m)
        sgn = sg[cl][ui]
        for (win, anc, tts), ph in ((x, ph) for x in SPEC[cl] for ph in phases):
            for tt in tts:
                k = tsel[tt] & np.isfinite(cur['p_w']) & phases[ph]
                if anc == 'jaw':
                    k &= ok_jaw
                k = np.flatnonzero(k)
                if len(k) < MIN_TR:
                    continue
                a = st[k] + (jaw[k] if anc == 'jaw' else 0.0)
                R = (C.window_rates([spikes[u] for u in ui], a, WIN[win], dead[k]) - B[np.ix_(ui, k)]) * sgn[:, None]
                pw, tm = cur['p_w'][k], st[k]
                b = np.digitize(pw, PERF_BINS) - 1
                for j, u in enumerate(ui):
                    r = R[j]
                    ok = np.ptp(r) > 0
                    rp = spearmanr(r, pw)[0] if ok and np.ptp(pw) > 0 else np.nan
                    rtm = spearmanr(r, tm)[0] if ok else np.nan
                    rd = spearmanr(r, pw - cur['p_fa'][k])[0] if ok and np.all(np.isfinite(cur['p_fa'][k])) else np.nan
                    rec = dict(neuron_id=lab.neuron_id[u], electrode_group=str(lab.electrode_group[u]),
                               cluster_id=int(lab.cluster_id[u]), cls=cl, window=win, phase=ph, ttype=tt, n=len(k),
                               rho_perf=rp, rho_time=rtm, rho_disc=rd, mean=r.mean())
                    for q in range(len(PERF_BINS) - 1):
                        sel = b == q
                        rec[f'bin{q}'] = r[sel].mean() if sel.sum() >= 3 else np.nan
                        rec[f'nbin{q}'] = int(sel.sum())
                    rows.append(rec)
    if not rows:
        return None
    d = pd.DataFrame(rows).assign(mouse_id=mid, session_id=nwb_path.stem)
    t_learn = learning_time(mid, nwb_path.stem)
    pp = pre_post(lab, sg, spikes, B, st, jaw, ok_jaw, dead, tsel, act, t_learn)
    if pp is not None:
        pp = pp.assign(mouse_id=mid, session_id=nwb_path.stem)
    beh = pd.DataFrame({'session_id': nwb_path.stem, 'p_w_start': np.nanmean(cur['p_w'][act][:10]),
                        'p_w_end': np.nanmean(cur['p_w'][act][-10:]), 'p_w_range': np.nanmax(cur['p_w']) - np.nanmin(cur['p_w']),
                        'n_active': int(act.sum()), 'n_trimmed': int((T.ctx != 'active').sum()),
                        'peak_frac': float(np.mean(st[wm] <= t_peak)) if wm.any() else np.nan,
                        'learn_frac': float(np.mean(st[act] < t_learn)) if np.isfinite(t_learn) else np.nan}, index=[0])
    return d, beh, pp


def learning_time(mid, sid):
    """start time of the learning trial of the canonical (untrimmed) exact whisker curve; NaN if none"""
    f = RES / mid / 'whisker_0' / 'learning_curve' / f'{mid}_whisker_0_whisker_trial_learning_curve_exact.h5'
    if not f.exists():
        return np.nan
    r = pd.read_hdf(f).iloc[0]
    if r.session_id != sid or not np.isfinite(r.learning_trial):
        return np.nan
    return float(np.asarray(r.start_time, float)[int(r.learning_trial)])


def pre_post(lab, sg, spikes, B, st, jaw, ok_jaw, dead, tsel, act, t_learn):
    """per neuron x class x window x trial type: mean (sign-aligned) response, raw window rate and baseline rate before vs
    after the learning trial (spks/s), and the response slope over the session (spks/s per 10 min)"""
    if not np.isfinite(t_learn):
        return None
    pre_m = st < t_learn
    out = []
    for cl in CLASSES:
        ui = np.flatnonzero(lab[cl].to_numpy(bool))
        if not len(ui):
            continue
        sgn, sp, Bu = sg[cl][ui], [spikes[u] for u in ui], B[ui]
        items = [('base', 'stim', 'all', act)] + [(w, a, tt, tsel[tt]) for w, a, tts in SPEC[cl] for tt in tts]
        for win, anc, tt, msk in items:
            k = msk & (ok_jaw if anc == 'jaw' else True)
            k = np.flatnonzero(k)
            npre = int(pre_m[k].sum())
            if npre < MIN_PP or len(k) - npre < MIN_PP:
                continue
            base = Bu[:, k]
            raw = base if win == 'base' else C.window_rates(sp, st[k] + (jaw[k] if anc == 'jaw' else 0.0), WIN[win], dead[k])
            resp = raw if win == 'base' else raw - base
            tmin = (st[k] - st[k][0]) / 600.0
            pr = pre_m[k]
            for j, u in enumerate(ui):
                s = sgn[j]
                out.append(dict(neuron_id=lab.neuron_id[u], electrode_group=str(lab.electrode_group[u]),
                                cluster_id=int(lab.cluster_id[u]), cls=cl, window=win, ttype=tt, n_pre=npre,
                                n_post=len(k) - npre, sign=s,
                                pre_resp=s * resp[j, pr].mean(), post_resp=s * resp[j, ~pr].mean(),
                                d_resp=s * (resp[j, ~pr].mean() - resp[j, pr].mean()),
                                d_raw=s * (raw[j, ~pr].mean() - raw[j, pr].mean()),
                                d_base=s * (base[j, ~pr].mean() - base[j, pr].mean()),
                                slope=s * np.polyfit(tmin, resp[j], 1)[0] if np.ptp(tmin) > 0 else np.nan))
    return pd.DataFrame(out) if out else None


# ------------------------------------------------------------------ stats
def two(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if min(len(a), len(b)) < 3:
        return np.nan, np.nan
    return mannwhitneyu(a, b).pvalue, ttest_ind(a, b, equal_var=False).pvalue


def wil(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return wilcoxon(a).pvalue if len(a) >= 5 and np.any(a != 0) else np.nan


def session_medians(d):
    """per session x area x class x window: median rho_perf per trial type and median delta (W hit - A hit)"""
    out = []
    for area in AREAS:
        x = d if area == 'all' else d[d.area == area]
        for (sid, cl, win, ph), g in x.groupby(['session_id', 'cls', 'window', 'phase']):
            r = dict(session_id=sid, cohort=g.cohort.iloc[0], area=area, cls=cl, window=win, phase=ph)
            for tt, h in g.groupby('ttype'):
                if h.neuron_id.nunique() >= MIN_NEURONS:
                    r[f'rho_{tt}'] = h.rho_perf.median()
                    r[f'rhotime_{tt}'] = h.rho_time.median()
                    r[f'rhodisc_{tt}'] = h.rho_disc.median()
            p = g.pivot_table(index='neuron_id', columns='ttype', values='rho_perf')
            if {'Whit', 'Ahit'} <= set(p.columns):
                dl = (p.Whit - p.Ahit).dropna()
                if len(dl) >= MIN_NEURONS:
                    r['delta'] = dl.median()
            out.append(r)
    return pd.DataFrame(out)


def stats(sm):
    rows = []
    meas = [c for c in sm.columns if c.startswith(('rho_', 'rhotime_', 'rhodisc_')) or c == 'delta']
    for (area, cl, win, ph), g in sm.groupby(['area', 'cls', 'window', 'phase']):
        for mcol in meas:
            a, b = g[g.cohort == 'R+'][mcol], g[g.cohort == 'R-'][mcol]
            if a.notna().sum() + b.notna().sum() == 0:
                continue
            pm, pw = two(a, b)
            rows.append(dict(area=area, cls=cl, window=win, phase=ph, measure=mcol, n_rplus=int(a.notna().sum()),
                             n_rminus=int(b.notna().sum()), med_rplus=a.median(), med_rminus=b.median(),
                             p0_rplus=wil(a), p0_rminus=wil(b), p0_all=wil(g[mcol]), p_mw=pm, p_welch=pw))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def schematic(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    C_S, C_G, C_M, C_L = '#cfe8d4', '#f6e3b4', '#d6dcf2', '#f3c6c6'

    def box(x, y, w, h, title, body, col, lw=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6,rounding_size=1.5', fc=col, ec='#333333', lw=lw))
        ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=9.5, weight='bold')
        ax.text(x + w / 2, y + h - 6.4, body, ha='center', va='top', fontsize=7.6, linespacing=1.3)

    def arrow(p, q, col='#333333', lw=1.4, ls='-', rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=12, color=col, lw=lw, ls=ls,
                                     connectionstyle=f'arc3,rad={rad}'))

    ax.text(14, 97, 'whisker stimulus', ha='center', fontsize=10, weight='bold')
    ax.text(86, 97, 'auditory stimulus', ha='center', fontsize=10, weight='bold')
    box(3, 76, 22, 15, 'wS1 / wS2', 'sensory: 5-35 ms transient\n(SSp-bfd, SSs)', C_S)
    box(75, 76, 22, 15, 'AUD', 'sensory\n(+ few whisker-hit-gated)', C_S)
    box(3, 55, 22, 15, 'wM1', 'sensory (~28 %)\nwhisker-specific GATED', C_G)
    box(3, 35, 22, 15, 'wM2', 'sensory (~18 %)\nmodality-general gated', C_G)
    box(33, 40, 34, 22, 'Convergence: stimulus -> go', 'MO-FC (anterior-medial M2), ORB,\nmPFC, DMS\n'
        'modality-general GATED neurons\n(W hit = A hit >> FA, spont. lick, miss)', C_G, lw=2.2)
    box(33, 14, 34, 17, 'Motor preparation / output', 'ALM, tjM1, SCm, MRN / RN / PAG\nLICK-PREDICTIVE: same ramp\nbefore every lick',
        C_M)
    box(33, 1, 34, 7.5, 'lick', '', '#eeeeee')
    box(75, 40, 22, 17, 'Reward / dopamine', 'outcome feedback\nto DMS / DLS, ORB, mPFC', C_L)
    arrow((14, 76), (14, 70.6))
    arrow((14, 55), (14, 50.6))
    arrow((25.6, 45), (32.4, 50), col='#b5651d', lw=2.6)
    arrow((25.6, 63), (32.4, 56), col='#b5651d', lw=2.6)
    arrow((25.6, 82), (32.6, 60), col='#b5651d', lw=2.6, rad=-0.15)
    arrow((86, 76), (67.6, 58), lw=2.0, rad=0.15)
    arrow((50, 40), (50, 31.6))
    arrow((50, 14), (50, 9.1))
    arrow((75, 48), (67.6, 48), col='#c0392b', ls='--')
    ax.text(53, 68, 'LEARNING (day 0): whisker pathway\ngains access to the go pathway', fontsize=8.2,
            color='#b5651d', weight='bold', ha='center')
    ax.text(86, 66, 'pre-trained\n(auditory -> lick)', fontsize=8, ha='center', color='#555555')
    ax.text(73, 25, 'Predictions\nP1  gated neurons: W-hit responses follow the\n      learning curve, A-hit responses do not\n'
            'P2  R+ (rewarded W licks): increase;\n      R- (unrewarded): no increase / decrease\n'
            'P3  sensory transient and lick-predictive\n      ramp: little change', fontsize=7.8, va='center', ha='left',
            family='monospace', bbox=dict(fc='white', ec='#999999'))
    fig.savefig(path)
    fig.savefig(str(path).replace('.pdf', '.png'), dpi=110)
    return fig


def figure(d, sm, stt, pb, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rng = np.random.default_rng(0)
    with PdfPages(path) as pdf:
        fig = schematic(path.parent / 'schematic.pdf')
        pdf.savefig(fig)
        plt.close(fig)
        panels = [('gated', 'stim'), ('gated', 'jaw'), ('lick_predictive', 'jaw'), ('sensory', 'early'), ('lab_gated', 'stim'),
                  ('gated_auditory', 'jaw'), ('gated_auditory', 'stim'), ('gated_auditory_strict', 'jaw'), ('gated_auditory_strict', 'stim')]
        for (cl, win), ph in ((x, ph) for ph in ('all', 'rise', 'fall') for x in panels):
            sm_ = sm[sm.phase == ph]
            st_ = stt[stt.phase == ph]
            meas = [c for c in ('rho_Whit', 'rho_Ahit', 'delta', 'rho_Wmiss', 'rho_W', 'rho_A') if c in sm_.columns and
                    sm_[(sm_.cls == cl) & (sm_.window == win)][c].notna().any()]
            if not meas:
                continue
            fig, axs = plt.subplots(len(meas), 1, figsize=(13, 2.4 * len(meas)), squeeze=False)
            for ax, mc in zip(axs[:, 0], meas):
                for i, area in enumerate(AREAS):
                    g = sm_[(sm_.cls == cl) & (sm_.window == win) & (sm_.area == area)]
                    for k, coh in enumerate(('R+', 'R-')):
                        v = g[g.cohort == coh][mc].dropna()
                        x = i + (k - 0.5) * 0.32
                        ax.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=7, color=COL[coh], alpha=0.6, lw=0)
                        if len(v):
                            ax.plot([x - 0.12, x + 0.12], [v.median()] * 2, color=COL[coh], lw=2)
                    s = st_[(st_.area == area) & (st_.cls == cl) & (st_.window == win) & (st_.measure == mc)]
                    if len(s):
                        s = s.iloc[0]
                        lab = ''.join(['+' if s.p0_rplus < 0.05 else '', '-' if s.p0_rminus < 0.05 else '',
                                       '*' if (s.p_mw < 0.05 and s.p_welch < 0.05) else ''])
                        ax.text(i, 0.62, lab, ha='center', fontsize=9)
                ax.axhline(0, color='k', lw=0.5)
                ax.set_ylim(-0.7, 0.7)
                ax.set_xticks(range(len(AREAS)), AREAS, fontsize=7)
                ax.set_ylabel({'rho_Whit': 'rho(W hit, p_w)', 'rho_Ahit': 'rho(A hit, p_w)', 'delta': 'W hit - A hit',
                               'rho_Wmiss': 'rho(W miss, p_w)', 'rho_W': 'rho(W trials, p_w)',
                               'rho_A': 'rho(A trials, p_w)'}[mc], fontsize=8)
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
            fig.suptitle(f'{cl} neurons, window {win}, phase {ph} (rise = up to the whisker-curve peak, fall = after): session median of per-neuron Spearman rho between the single-trial '
                         f'response and the learning curve p_w (A1-trimmed, refit exact HMM). Labels at top: + / - = R+ / '
                         f'R- median != 0 (Wilcoxon p < 0.05); * = R+ vs R- (MW and Welch p < 0.05)', fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            plt.close(fig)
        # response vs performance bins (normalised), all areas and key areas
        show = [('gated', 'stim', ['all', 'MO-FC', 'DMS', 'ORB', 'MO-wM1', 'MO-ALM', 'MO-tjM1']),
                ('gated', 'jaw', ['all', 'MO-FC', 'DMS', 'ORB', 'MO-wM1', 'MO-ALM', 'MO-tjM1']),
                ('lick_predictive', 'jaw', ['all', 'MO-ALM', 'MO-tjM1', 'MO-FC', 'DMS']),
                ('sensory', 'early', ['all', 'SSp-bfd', 'SSs', 'MO-wM1', 'MO-wM2'])]
        for cl, win, areas in show:
            tts = [t for t in ('Whit', 'Ahit', 'Wmiss', 'W', 'A') if len(pb[(pb.cls == cl) & (pb.window == win) & (pb.ttype == t)])]
            if not tts:
                continue
            fig, axs = plt.subplots(len(tts), len(areas), figsize=(2.3 * len(areas), 2.1 * len(tts)), squeeze=False,
                                    sharey=True)
            xc = (PERF_BINS[:-1] + np.diff(PERF_BINS) / 2)
            for i, tt in enumerate(tts):
                for j, area in enumerate(areas):
                    ax = axs[i, j]
                    g = pb[(pb.cls == cl) & (pb.window == win) & (pb.ttype == tt) & (pb.area == area)]
                    for coh in ('R+', 'R-'):
                        h = g[g.cohort == coh].sort_values('bin')
                        if len(h):
                            ax.errorbar(xc[h.bin.to_numpy(int)], h['mean'], yerr=h['sem'], color=COL[coh], marker='o', ms=3,
                                        lw=1, label=f'{coh}')
                    if i == 0:
                        ax.set_title(area, fontsize=8)
                    if j == 0:
                        ax.set_ylabel(f'{tt}\nnorm. response', fontsize=7)
                    if i == len(tts) - 1:
                        ax.set_xlabel('p_w (learning curve)', fontsize=7)
                    ax.tick_params(labelsize=6)
                    ax.axhline(0, color='k', lw=0.3)
                    for sp in ('top', 'right'):
                        ax.spines[sp].set_visible(False)
            axs[0, 0].legend(fontsize=6, frameon=False)
            fig.suptitle(f'{cl}, window {win}: normalised single-trial response vs local performance (p_w bins); mean +- '
                         f'SEM over sessions (session = mean over its neurons, bins with >= 3 trials)', fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)


def perf_bins(d):
    """session means of the normalised bin responses, then mean +- SEM over sessions per cohort"""
    bc = [f'bin{q}' for q in range(len(PERF_BINS) - 1)]
    x = d.copy()
    x['amax'] = x[bc].abs().max(axis=1)
    x['nrm'] = x.groupby(['session_id', 'neuron_id', 'cls', 'window', 'phase']).amax.transform('max') + SOFT
    out = []
    for area in AREAS:
        y = x if area == 'all' else x[x.area == area]
        for (cl, win, tt, sid), g in y[y.phase == 'all'].groupby(['cls', 'window', 'ttype', 'session_id']):
            for q, c in enumerate(bc):
                v = (g[c] / g.nrm).dropna()
                if len(v):
                    out.append(dict(area=area, cls=cl, window=win, ttype=tt, session_id=sid, cohort=g.cohort.iloc[0],
                                    bin=q, v=v.mean()))
    s = pd.DataFrame(out)
    return s.groupby(['area', 'cls', 'window', 'ttype', 'cohort', 'bin']).v.agg(['mean', 'sem', 'count']).reset_index()


PP_MEAS = ['d_resp', 'd_raw', 'd_base', 'slope']


def pp_session_medians(pp):
    """session x area x class x window x trial type medians of the pre / post changes; + W hit - A hit d_resp per neuron"""
    out = []
    for area in AREAS:
        x = pp if area == 'all' else pp[pp.area == area]
        for (sid, cl, win, tt), g in x.groupby(['session_id', 'cls', 'window', 'ttype']):
            if g.neuron_id.nunique() >= MIN_NEURONS:
                out.append(dict(session_id=sid, cohort=g.cohort.iloc[0], area=area, cls=cl, window=win, ttype=tt,
                                n_neurons=g.neuron_id.nunique(), **{m: g[m].median() for m in PP_MEAS + ['pre_resp', 'post_resp']}))
        for (sid, cl, win), g in x[x.window != 'base'].groupby(['session_id', 'cls', 'window']):
            p = g.pivot_table(index='neuron_id', columns='ttype', values='d_resp')
            if {'Whit', 'Ahit'} <= set(p.columns):
                dl = (p.Whit - p.Ahit).dropna()
                if len(dl) >= MIN_NEURONS:
                    out.append(dict(session_id=sid, cohort=g.cohort.iloc[0], area=area, cls=cl, window=win,
                                    ttype='Whit-Ahit', n_neurons=len(dl), d_resp=dl.median()))
    return pd.DataFrame(out)


def pp_stats(sm):
    rows = []
    for (area, cl, win, tt), g in sm.groupby(['area', 'cls', 'window', 'ttype']):
        for m in PP_MEAS:
            if m not in g or g[m].notna().sum() == 0:
                continue
            a, b = g[g.cohort == 'R+'][m], g[g.cohort == 'R-'][m]
            pm, pw = two(a, b)
            rows.append(dict(area=area, cls=cl, window=win, ttype=tt, measure=m, n_rplus=int(a.notna().sum()),
                             n_rminus=int(b.notna().sum()), med_rplus=a.median(), med_rminus=b.median(), p0_rplus=wil(a),
                             p0_rminus=wil(b), p_mw=pm, p_welch=pw))
    return pd.DataFrame(rows)


def pp_figure(sm, st, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rng = np.random.default_rng(0)
    rows_spec = [('Whit', 'd_resp', 'W hit: response post - pre'), ('Ahit', 'd_resp', 'A hit: response post - pre'),
                 ('Whit-Ahit', 'd_resp', 'W hit - A hit (per neuron)'), ('Wmiss', 'd_resp', 'W miss: response post - pre'),
                 ('W', 'd_resp', 'W trials: response post - pre'), ('Whit', 'd_raw', 'W hit: raw window rate post - pre'),
                 ('all', 'd_base', 'baseline (all trials) post - pre'), ('Whit', 'slope', 'W hit: slope (spks/s per 10 min)')]
    with PdfPages(path) as pdf:
        for cl, win in [('gated', 'stim'), ('gated', 'jaw'), ('lick_predictive', 'jaw'), ('sensory', 'early'),
                        ('lab_gated', 'stim'), ('gated_auditory', 'jaw'), ('gated_auditory', 'stim'), ('gated_auditory_strict', 'jaw'), ('gated_auditory_strict', 'stim')]:
            spec = [r for r in rows_spec if len(sm[(sm.cls == cl) & (sm.window == (win if r[0] != 'all' else 'base')) &
                                                    (sm.ttype == r[0])]) and r[1] in sm.columns]
            if not spec:
                continue
            fig, axs = plt.subplots(len(spec), 1, figsize=(13, 2.2 * len(spec)), squeeze=False)
            for ax, (tt, m, ttl) in zip(axs[:, 0], spec):
                w = win if tt != 'all' else 'base'
                for i, area in enumerate(AREAS):
                    g = sm[(sm.cls == cl) & (sm.window == w) & (sm.ttype == tt) & (sm.area == area)]
                    for k, coh in enumerate(('R+', 'R-')):
                        v = g[g.cohort == coh][m].dropna()
                        x = i + (k - 0.5) * 0.32
                        ax.scatter(x + rng.uniform(-0.06, 0.06, len(v)), v, s=7, color=COL[coh], alpha=0.6, lw=0)
                        if len(v):
                            ax.plot([x - 0.12, x + 0.12], [v.median()] * 2, color=COL[coh], lw=2)
                    s = st[(st.area == area) & (st.cls == cl) & (st.window == w) & (st.ttype == tt) & (st.measure == m)]
                    if len(s):
                        s = s.iloc[0]
                        ax.text(i, 1.02, ''.join(['+' if s.p0_rplus < 0.05 else '', '-' if s.p0_rminus < 0.05 else '',
                                                  '*' if (s.p_mw < 0.05 and s.p_welch < 0.05) else '']), ha='center',
                                fontsize=9, transform=ax.get_xaxis_transform())
                ax.axhline(0, color='k', lw=0.5)
                ax.set_xticks(range(len(AREAS)), AREAS, fontsize=7)
                ax.set_ylabel(ttl, fontsize=7)
                lo, hi = np.nanpercentile(sm[(sm.cls == cl)][m].dropna(), [2, 98]) if sm[(sm.cls == cl)][m].notna().any() else (-1, 1)
                ax.set_ylim(min(lo, -0.5), max(hi, 0.5))
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
            fig.suptitle(f'{cl}, window {win}: change after vs before the learning trial (canonical exact curve; A1-trimmed '
                         f'trials), spks/s, sign-aligned; session medians. Top: + / - = R+ / R- != 0 (Wilcoxon p < 0.05), '
                         f'* = R+ vs R- (MW and Welch p < 0.05)', fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(fig)
            plt.close(fig)


def main():
    import run_roc as R
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--n-proc', type=int, default=10)
    a = ap.parse_args()
    sessions = a.sessions or sorted(pd.read_parquet(RP.V2_TESTS, columns=['session_id']).session_id.unique())
    todo = [(R.NWB_DIR / f'{s}.nwb', R.RES / s[:5] / 'whisker_0' / 'roc_analysis') for s in sessions]
    with mp.get_context('fork').Pool(a.n_proc) as pool:
        res = [r for r in pool.map(session_job, todo) if r is not None]
    d = pd.concat([r[0] for r in res], ignore_index=True)
    beh = pd.concat([r[1] for r in res], ignore_index=True)
    ref = load_mouse_reference().set_index('mouse_id')
    d['cohort'] = d.mouse_id.map(ref['cohort'])
    v2 = pd.read_parquet(RP.V2_TESTS, columns=['session_id', 'electrode_group', 'cluster_id', 'area'])
    v2 = v2.assign(electrode_group=v2.electrode_group.astype(str), cluster_id=v2.cluster_id.astype(int))
    d = d.merge(v2, on=['session_id', 'electrode_group', 'cluster_id'], how='left')
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / 'neuron_trials.parquet', index=False)
    beh.assign(cohort=beh.session_id.str[:5].map(ref['cohort'])).to_csv(OUT / 'behaviour.csv', index=False)
    sm = session_medians(d)
    stt = stats(sm)
    pb = perf_bins(d)
    sm.to_csv(OUT / 'session_medians.csv', index=False)
    stt.to_csv(OUT / 'stats.csv', index=False)
    pb.to_csv(OUT / 'perf_bins.csv', index=False)
    figure(d, sm, stt, pb, OUT / 'roc_decision_learning.pdf')
    pp = pd.concat([r[2] for r in res if r[2] is not None], ignore_index=True)
    pp['cohort'] = pp.mouse_id.map(ref['cohort'])
    pp = pp.merge(v2, on=['session_id', 'electrode_group', 'cluster_id'], how='left')
    pp.to_parquet(OUT / 'pre_post_neurons.parquet', index=False)
    psm = pp_session_medians(pp)
    pst = pp_stats(psm)
    psm.to_csv(OUT / 'pre_post_session_medians.csv', index=False)
    pst.to_csv(OUT / 'pre_post_stats.csv', index=False)
    pp_figure(psm, pst, OUT / 'pre_post_learning_trial.pdf')
    pd.set_option('display.width', 250)
    print(pst[pst.area == 'all'][['cls', 'window', 'ttype', 'measure', 'n_rplus', 'n_rminus', 'med_rplus', 'med_rminus',
                                  'p0_rplus', 'p0_rminus', 'p_mw', 'p_welch']].round(3).to_string(index=False))
    key = stt[stt.measure.isin(['rho_Whit', 'rho_Ahit', 'delta', 'rho_W', 'rho_Wmiss', 'rhotime_Whit', 'rhotime_Ahit'])]
    print(key[['area', 'cls', 'window', 'phase', 'measure', 'n_rplus', 'n_rminus', 'med_rplus', 'med_rminus', 'p0_rplus',
               'p0_rminus', 'p_mw', 'p_welch']].round(3).to_string(index=False))
    print(beh.assign(cohort=beh.session_id.str[:5].map(ref['cohort'])).groupby('cohort')[
        ['p_w_start', 'p_w_end', 'p_w_range', 'n_trimmed']].median().round(3), flush=True)


if __name__ == '__main__':
    main()
