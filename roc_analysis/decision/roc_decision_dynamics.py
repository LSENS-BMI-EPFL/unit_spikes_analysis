#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/decision/roc_decision_dynamics.py
@time: 2026-11-30

Within-session dynamics of the roc_decision classes during whisker learning (stable units; trials: DYN_TRIM='sel10'
(default) = ephys_utilities select_active_trials: last 10 % of the active part cut in time, auditory block before the
first whisker trial removed, keep_active_trials; 'a1' = rule A1 end trim, warm-up kept):
complementary ways to show the change beyond 'before vs after the learning trial' and 'correlation with the curve'.

Neurons: rastermap v2 stable good + MUA units of the session (joined on electrode_group / cluster_id). Classes and windows
(single-trial rate minus the trial's -1 s..-15 ms baseline, sign-aligned by the label test, normalised per neuron by
max(|mean W-hit|, |mean A-hit| response) + SOFT spks/s):
  gated_auditory_strict  (primary: selected without whisker trials)   50-150 ms after the stimulus
  gated_cv               whisker-gated labelled on ODD trials, all analyses on EVEN trials only     50-150 ms
  lick_predictive                                                       50-150 ms
  sensory                                                               5-35 ms
Analyses (W = whisker hits, A = auditory hits = same-neuron control; W - A per neuron):
  A  early vs late: last vs first third of the session's W hits (time boundaries from the W hits), A hits in the same spans
  B  spline trajectories (natural cubic regression spline, patsy cr, df = DF) per neuron of the response on three axes:
     session time (fraction), experience (number of whisker licks so far), whisker trials relative to the learning trial
     (canonical untrimmed exact curve); session curve = median over the class's neurons; cohort mean +- SEM over sessions
  C  timing (criterion 3): C1 step = mean(W - A curve, [0, +30]) - mean([-30, -1]) whisker trials around the learning
     trial vs the same around N_PSEUDO pseudo learning trials (uniform in the 15-85 % of whisker trials); C2 cohort mean
     learning-trial-aligned curve vs the pseudo null band, divergence onset = first point from which >= 3 consecutive points
     lie outside the 95 % band; C3 per-session change point of the population W-hit (and A-hit) response (max |t| split,
     >= MIN_SIDE hits per side), lag = change point - learning trial (whisker trials)
  D  next-hit update (criterion 4.1): per neuron OLS, W-hit response ~ previous whisker trial licked (rewarded in R+,
     unrewarded in R-) + n auditory hits since the previous whisker trial (reward without whisker) + n FA since + time spline
     (df 3); control: A-hit response ~ previous whisker trial licked + time spline. beta in normalised units.
  E  value model (criterion 4.2): Q-learning on the session's whisker choices (lick / no lick; outcome 1 = rewarded lick
     in R+, 0 otherwise; update only after licks; P(lick) = sigmoid(beta_c * Q + bias); free alpha, beta_c, bias, Q0; ML,
     several starts). V_w(t) = Q before each trial (interpolated in time onto auditory trials). Per neuron: W-hit (and A-hit)
     response ~ time spline (df 3) [M0] + standardised V_w [M1]; beta_V and 5-fold cross-validated R2 gain M1 - M0.
  F  population geometry: ALL stable neurons (selection-free; secondary: gated_cv subset on even trials); sliding windows of
     WIN_W consecutive W hits (step WIN_STEP) with the A hits in the same time span (>= MIN_A); noise-corrected cross-
     validated cosine between the W-hit and A-hit response vectors (odd / even halves within the window:
     cos_cross / sqrt(cos_WW * cos_AA)); vector norms; learning-trial aligned.
Stats: session = unit (class median over >= MIN_NEURONS neurons); per cohort Wilcoxon vs 0; R+ vs R- Mann-Whitney + Welch;
exploratory, uncorrected.
Output: combined_results_ks4/roc_decision/dynamics/{session_data.pkl, results.pkl, stats.csv, roc_decision_dynamics.pdf}
Run (haas): same env as roc_decision.py; roc_decision_dynamics.py --sessions <ids> --n-proc 20
"""
from __future__ import annotations

import argparse
import os
import multiprocessing as mp
import pathlib
import pickle
import sys
import warnings
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, ttest_ind, wilcoxon

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                       # decision/ + roc_analysis/ (roc_core, run_roc)
import roc_core as C                                                  # noqa: E402
import roc_decision as D                                              # noqa: E402
import roc_decision_learning as RL                                    # noqa: E402
import roc_decision_psth as RP                                        # noqa: E402

warnings.filterwarnings('ignore')
WIN_MODE = os.environ.get('DYN_WIN', 'late')       # 'late' (50-150 ms) or 'clean' ([50 ms, jaw - 20 ms] per trial)
TRIM_MODE = os.environ.get('DYN_TRIM', 'sel10')    # 'sel10': ephys_utilities select_active_trials (last 10 % of the active
                                                  # part cut in time, from whisker onset, keep_active_trials); 'a1': rule A1
OUT = RL.RES / 'roc_decision' / (('dynamics' if WIN_MODE == 'late' else 'dynamics_clean')
                                 + ('_sel10' if TRIM_MODE == 'sel10' else ''))
CLEAN_START, CLEAN_GAP, CLEAN_MIN = 0.050, 0.020, 0.030
PS_TR = (-0.100, 0.300)                             # truncated PSTHs (clean mode): bins after jaw - CLEAN_GAP removed
CLASSES = ['gated_auditory_strict', 'gated_cv', 'lick_predictive', 'sensory']
CLS_WIN = {'gated_auditory_strict': WIN_MODE, 'gated_cv': WIN_MODE, 'lick_predictive': WIN_MODE, 'sensory': 'early'}
WINS = {'late': (0.050, 0.150), 'early': C.WIN['post']}
SOFT, MIN_NEURONS, MIN_TR, DF = 5.0, 3, 12, 4
GRIDS = {'time': np.linspace(0, 1, 21), 'exp': np.arange(0, 61, 3), 'lt': np.arange(-30, 61, 3)}
N_PSEUDO, MIN_SIDE = 200, 4
WIN_W, WIN_STEP, MIN_A = 20, 5, 6
COL = RL.COL


# ------------------------------------------------------------------ session data
def session_job(args):
    nwb_path, od, v2keys = args
    mid, sid = nwb_path.name[:5], nwb_path.stem
    fl, fo = od / f'{mid}_roc_decision_labels.csv', od / f'{mid}_roc_decision_labels_odd.csv'
    t_learn = RL.learning_time(mid, sid)
    if not fl.exists() or not fo.exists():
        return None
    L = pd.read_csv(fl)
    Lo = pd.read_csv(fo)
    L['stable'] = [(str(e), int(c)) in v2keys for e, c in zip(L.electrode_group, L.cluster_id)]
    L = L[L.stable & L.bc_label.isin(D.QC_LABELS)].reset_index(drop=True)
    if len(L) < 10:
        return None
    Lo = Lo.set_index('neuron_id').reindex(L.neuron_id)
    tf = pd.read_csv(od / f'{mid}_roc_decision.csv', usecols=['neuron_id', 'analysis_type', 'selectivity'])
    to = pd.read_csv(od / f'{mid}_roc_decision_odd.csv', usecols=['neuron_id', 'analysis_type', 'selectivity'])
    sf = RP.label_signs(tf.pivot_table(index='neuron_id', columns='analysis_type', values='selectivity').reindex(L.neuron_id),
                        len(L))
    so = RP.label_signs(to.pivot_table(index='neuron_id', columns='analysis_type', values='selectivity').reindex(L.neuron_id),
                        len(L))
    member = {'gated_auditory_strict': L.testable.astype(bool) & L.gated_auditory_strict.astype(bool),
              'gated_cv': Lo.testable.fillna(False).astype(bool).to_numpy() & Lo.gated.fillna(False).astype(bool).to_numpy(),
              'lick_predictive': L.testable.astype(bool) & L.lick_predictive.astype(bool),
              'sensory': L.testable.astype(bool) & L.sensory.astype(bool)}
    sign = {'gated_auditory_strict': sf['gated_auditory_strict'], 'gated_cv': so['gated'],
            'lick_predictive': sf['lick_predictive'], 'sensory': sf['sensory']}
    S = C.load_session(nwb_path)
    if TRIM_MODE == 'sel10':
        T = C.select_trials(S['trials'], trim='none')
        keep = C.DU.select_active_trials(S['trials'].assign(mouse_id=mid, session_id=sid))
        kept = np.round(keep.start_time.to_numpy(float), 4)
        act = (T.ctx == 'active').to_numpy() & np.isin(np.round(T.start_time.to_numpy(float), 4), kept)
    else:
        T = C.select_trials(S['trials'], trim='a1')
        act = (T.ctx == 'active').to_numpy()
    T = T[act].reset_index(drop=True)
    st, mod, lick = T.start_time.to_numpy(), T['mod'].to_numpy(), T['lick'].to_numpy().astype(bool)
    row = {nid: i for i, nid in enumerate(S['units'].neuron_id.to_numpy())}
    spikes = [S['spikes'][row[n]] for n in L.neuron_id]
    dead = np.where(mod == 'W', st, np.nan)
    B = C.window_rates(spikes, st, C.WIN['base'], dead)
    R = {w: (C.window_rates(spikes, st, WINS[w], dead) - B).astype(np.float32) for w in WINS}
    jaw = np.full(len(st), np.nan)
    PS = {}
    if WIN_MODE == 'clean':
        ja = C.jaw_onsets(S['path'], T)
        if ja is None:
            return None
        jaw = ja.to_numpy(float) - st
        rt = T.rt.to_numpy(float)
        okj = lick & (jaw > 0) & (jaw <= rt)
        jaw = np.where(okj, jaw, np.nan)
        lo, hi = st + CLEAN_START, st + jaw - CLEAN_GAP
        val = okj & (hi - lo >= CLEAN_MIN)
        Rc = np.full((len(spikes), len(st)), np.nan, np.float32)
        if val.any():
            for u, sp in enumerate(spikes):
                Rc[u, val] = (np.searchsorted(sp, hi[val]) - np.searchsorted(sp, lo[val])) / (hi[val] - lo[val]) - B[u, val]
        R['clean'] = Rc
        # truncated PSTHs (bins ending after jaw - CLEAN_GAP left out per trial), W / A hits, epochs
        e = RP.edges(PS_TR)
        wh = (mod == 'W') & okj
        t1, t2 = (np.quantile(st[wh], [1 / 3, 2 / 3]) if wh.sum() >= 6 else (np.nan, np.nan))
        ep = {'pre': st < t_learn, 'post': st >= t_learn, 'early': st < t1, 'late': st >= t2}
        for m_ in ('W', 'A'):
            for en, em in ep.items():
                k = np.flatnonzero((mod == m_) & okj & em)
                if len(k) < 3:
                    PS[f'{m_}|{en}'] = np.full((len(spikes), len(e) - 1), np.nan, np.float32)
                    continue
                E = st[k][:, None] + e[None, :]
                mask = (e[None, 1:] <= (jaw[k] - CLEAN_GAP)[:, None])
                if m_ == 'W':
                    mask &= ~((e[None, :-1] < C.DEAD[1]) & (e[None, 1:] > C.DEAD[0]))
                out_ = np.empty((len(spikes), len(e) - 1), np.float32)
                for u, sp in enumerate(spikes):
                    c = np.diff(np.searchsorted(sp, E), axis=1) / RP.BIN - B[u, k][:, None]
                    out_[u] = np.nanmean(np.where(mask, c, np.nan), 0)
                PS[f'{m_}|{en}'] = out_
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference  # noqa: F401  (cohort added in main)
    return dict(session_id=sid, mouse_id=mid, t_learn=t_learn, st=st, mod=mod, lick=lick, jaw=jaw, PS=PS,
                half_even=np.arange(len(T)) % 2 == 1, keys=L[['neuron_id', 'electrode_group', 'cluster_id']],
                member={k: np.asarray(v, bool) for k, v in member.items()},
                sign={k: np.nan_to_num(np.asarray(v, float), nan=1.0) for k, v in sign.items()}, R=R)


# ------------------------------------------------------------------ helpers
def trial_axes(s):
    """per active trial: session-time fraction, whisker licks so far, whisker-trial index relative to the learning trial"""
    st, mod, lick = s['st'], s['mod'], s['lick']
    tfrac = (st - st.min()) / max(1e-9, np.ptp(st))
    wl = (mod == 'W') & lick
    exp = np.concatenate([[0], np.cumsum(wl)[:-1]])
    w = np.flatnonzero(mod == 'W')
    widx = np.interp(st, st[w], np.arange(len(w))) if len(w) > 1 else np.full(len(st), np.nan)
    lt = np.interp(s['t_learn'], st[w], np.arange(len(w))) if np.isfinite(s['t_learn']) and len(w) > 1 else np.nan
    return dict(time=tfrac, exp=exp.astype(float), widx=widx, lt_idx=lt, n_w=len(w))


def class_matrix(s, cl):
    """(U_class, n_trials) normalised sign-aligned responses; trial mask (even half only for gated_cv)"""
    m = s['member'][cl]
    if m.sum() < MIN_NEURONS:
        return None, None
    X = s['R'][CLS_WIN[cl]][m].astype(float) * s['sign'][cl][m][:, None]
    tmask = s['half_even'] if cl == 'gated_cv' else np.ones(X.shape[1], bool)
    tmask = tmask & np.isfinite(X).all(0)                              # clean window: trials with a valid window
    W = (s['mod'] == 'W') & s['lick'] & tmask
    A = (s['mod'] == 'A') & s['lick'] & tmask
    scale = np.maximum(np.abs(np.nanmean(X[:, W], 1)) if W.any() else 0, np.abs(np.nanmean(X[:, A], 1)) if A.any() else 0)
    return X / (scale + SOFT)[:, None], tmask


def spline_fit(x, y, grid, df=DF):
    """natural cubic regression spline fit, predicted on the grid inside the observed x range (NaN outside)"""
    import patsy
    ok = np.isfinite(x) & np.isfinite(y)
    out = np.full(len(grid), np.nan)
    if ok.sum() < MIN_TR or np.ptp(x[ok]) <= 0 or len(np.unique(x[ok])) < df + 2:
        return out
    try:
        Xd = patsy.dmatrix(f'cr(x, df={df})', {'x': x[ok]}, return_type='dataframe')
        beta = np.linalg.lstsq(Xd.to_numpy(), y[ok], rcond=None)[0]
        g = (grid >= x[ok].min()) & (grid <= x[ok].max())
        if g.any():
            Xg = patsy.build_design_matrices([Xd.design_info], {'x': grid[g]})[0]
            out[g] = np.asarray(Xg) @ beta
    except Exception:
        pass
    return out


def time_basis(t, df=3):
    import patsy
    return np.asarray(patsy.dmatrix(f'cr(t, df={df})', {'t': t}))


# ------------------------------------------------------------------ analyses per session
def analyse_session(s):
    ax = trial_axes(s)
    out = {'session_id': s['session_id'], 'mouse_id': s['mouse_id'], 'cohort': s['cohort'], 'lt_idx': ax['lt_idx'],
           'n_w': ax['n_w']}
    st, mod, lick = s['st'], s['mod'], s['lick']
    for cl in CLASSES:
        X, tmask = class_matrix(s, cl)
        if X is None:
            continue
        W = np.flatnonzero((mod == 'W') & lick & tmask)
        A = np.flatnonzero((mod == 'A') & lick & tmask)
        if len(W) < MIN_TR or len(A) < 6:
            continue
        res = {'n_neurons': X.shape[0]}
        # P before vs after the learning trial (canonical exact curve)
        if np.isfinite(s['t_learn']):
            def epoch(k, pre):
                kk = k[(st[k] < s['t_learn']) if pre else (st[k] >= s['t_learn'])]
                return X[:, kk].mean(1) if len(kk) >= 3 else np.full(X.shape[0], np.nan)
            pW = epoch(W, False) - epoch(W, True)
            pA = epoch(A, False) - epoch(A, True)
            res['P'] = dict(dW=np.nanmedian(pW), dA=np.nanmedian(pA), dWA=np.nanmedian(pW - pA))
        # A early vs late thirds
        t1, t2 = np.quantile(st[W], [1 / 3, 2 / 3])
        def third(k, lo, hi):
            kk = k[(st[k] >= lo) & (st[k] < hi)]
            return X[:, kk].mean(1) if len(kk) >= 3 else np.full(X.shape[0], np.nan)
        dW = third(W, t2, np.inf) - third(W, -np.inf, t1)
        dA = third(A, t2, np.inf) - third(A, -np.inf, t1)
        res['A'] = dict(dW=np.nanmedian(dW), dA=np.nanmedian(dA), dWA=np.nanmedian(dW - dA))
        # B splines on three axes
        xs = {'time': ax['time'], 'exp': ax['exp'], 'lt': ax['widx'] - ax['lt_idx']}
        res['B'] = {}
        for a, x in xs.items():
            if not np.isfinite(x).any():
                continue
            cw = np.array([spline_fit(x[W], X[u, W], GRIDS[a]) for u in range(X.shape[0])])
            ca = np.array([spline_fit(x[A], X[u, A], GRIDS[a]) for u in range(X.shape[0])])
            res['B'][a] = dict(W=np.nanmedian(cw, 0), A=np.nanmedian(ca, 0), WA=np.nanmedian(cw - ca, 0))
        # C timing: absolute whisker-index spline of W - A, step at true vs pseudo learning trials
        if np.isfinite(ax['lt_idx']) and ax['n_w'] >= 30:
            gi = np.arange(0, ax['n_w'])
            cw = np.array([spline_fit(ax['widx'][W], X[u, W], gi) for u in range(X.shape[0])])
            ca = np.array([spline_fit(ax['widx'][A], X[u, A], gi) for u in range(X.shape[0])])
            curve = np.nanmedian(cw - ca, 0)
            def step(lt):
                pre = curve[(gi >= lt - 30) & (gi < lt)]
                post = curve[(gi >= lt) & (gi <= lt + 30)]
                return np.nanmean(post) - np.nanmean(pre) if np.isfinite(pre).sum() >= 5 and np.isfinite(post).sum() >= 5 else np.nan
            rng = np.random.default_rng(zlib.crc32(s['session_id'].encode()))
            pseudo = rng.uniform(0.15 * ax['n_w'], 0.85 * ax['n_w'], N_PSEUDO)
            res['C'] = dict(step=step(ax['lt_idx']), pseudo=np.array([step(p) for p in pseudo]), curve=curve,
                            lt=ax['lt_idx'], pseudo_lt=pseudo)
            # C3 change point of the population W-hit and A-hit responses (whisker-index units)
            cps = {}
            for nm, k in (('W', W), ('A', A)):
                y = np.nanmedian(X[:, k], 0)
                xi = ax['widx'][k]
                best, cp = 0, np.nan
                for j in range(MIN_SIDE, len(y) - MIN_SIDE + 1):
                    a_, b_ = y[:j], y[j:]
                    tval = (b_.mean() - a_.mean()) / np.sqrt(a_.var(ddof=1) / len(a_) + b_.var(ddof=1) / len(b_) + 1e-12)
                    if abs(tval) > abs(best):
                        best, cp = tval, xi[j]
                cps[nm] = dict(cp=cp, t=best)
            res['C']['cp'] = cps
        # D next-hit update
        wtr = np.flatnonzero(mod == 'W')
        prev_w = {}
        for i, k in enumerate(wtr[1:], 1):
            prev_w[k] = wtr[i - 1]
        Xd, yW = [], []
        tb = time_basis(ax['time'])
        def design_W(k):
            p = prev_w.get(k)
            if p is None:
                return None
            between = slice(p + 1, k)
            nA = int(((mod[between] == 'A') & lick[between]).sum())
            nF = int(((mod[between] == 'N') & lick[between]).sum())
            return np.r_[float(lick[p]), nA, nF, tb[k]]
        rowsW = [(k, design_W(k)) for k in W]
        rowsW = [(k, d) for k, d in rowsW if d is not None]
        last_w_before = lambda k: wtr[wtr < k][-1] if (wtr < k).any() else None
        rowsA = [(k, np.r_[float(lick[last_w_before(k)]), tb[k]]) for k in A if last_w_before(k) is not None]
        def ols(rows, col):
            if len(rows) < MIN_TR:
                return np.full(X.shape[0], np.nan)
            ks = np.array([k for k, _ in rows])
            M = np.array([d for _, d in rows])
            if np.ptp(M[:, 0]) == 0:
                return np.full(X.shape[0], np.nan)
            b = np.linalg.lstsq(M, X[:, ks].T, rcond=None)[0]
            return b[col]
        bW, bWA_, bWF = (ols(rowsW, c) for c in (0, 1, 2))
        bA = ols(rowsA, 0)
        res['D'] = dict(b_prevW_onW=np.nanmedian(bW), b_Ahits_onW=np.nanmedian(bWA_), b_FA_onW=np.nanmedian(bWF),
                        b_prevW_onA=np.nanmedian(bA), b_spec=np.nanmedian(bW - bA))
        # E value model
        V = s.get('V')
        if V is not None:
            Vz = (V - np.nanmean(V)) / (np.nanstd(V) + 1e-9)
            def cv_gain(k):
                if len(k) < MIN_TR:
                    return np.full(X.shape[0], np.nan), np.full(X.shape[0], np.nan)
                M0 = tb[k]
                M1 = np.c_[M0, Vz[k]]
                beta = np.linalg.lstsq(M1, X[:, k].T, rcond=None)[0][-1]
                folds = np.arange(len(k)) % 5
                sse0 = sse1 = 0.0
                for f in range(5):
                    tr, te = folds != f, folds == f
                    for M, acc in ((M0, 0), (M1, 1)):
                        bb = np.linalg.lstsq(M[tr], X[:, k[tr]].T, rcond=None)[0]
                        e = ((X[:, k[te]].T - M[te] @ bb) ** 2).sum(0)
                        if acc == 0:
                            sse0 = sse0 + e
                        else:
                            sse1 = sse1 + e
                tot = ((X[:, k] - X[:, k].mean(1, keepdims=True)) ** 2).sum(1)
                return beta, (sse0 - sse1) / (tot + 1e-12)
            bVW, gW = cv_gain(W)
            bVA, gA = cv_gain(A)
            res['E'] = dict(bV_W=np.nanmedian(bVW), bV_A=np.nanmedian(bVA), bV_spec=np.nanmedian(bVW - bVA),
                            gain_W=np.nanmedian(gW), gain_A=np.nanmedian(gA))
        out[cl] = res
    if WIN_MODE == 'clean':
        jw = s['jaw']
        wh = np.flatnonzero((mod == 'W') & np.isfinite(jw))
        rtd = {}
        for m_ in ('W', 'A'):
            k = np.flatnonzero((mod == m_) & np.isfinite(jw))
            if len(k) >= 6 and np.isfinite(s['t_learn']):
                pre, post = k[st[k] < s['t_learn']], k[st[k] >= s['t_learn']]
                rtd[f'{m_}_pre'] = np.median(jw[pre]) if len(pre) >= 3 else np.nan
                rtd[f'{m_}_post'] = np.median(jw[post]) if len(post) >= 3 else np.nan
                rtd[f'{m_}_d'] = rtd[f'{m_}_post'] - rtd[f'{m_}_pre']
                t1, t2 = np.quantile(st[wh], [1 / 3, 2 / 3]) if len(wh) >= 6 else (np.nan, np.nan)
                e_, l_ = k[st[k] < t1], k[st[k] >= t2]
                rtd[f'{m_}_d_thirds'] = (np.median(jw[l_]) - np.median(jw[e_])) if len(e_) >= 3 and len(l_) >= 3 else np.nan
                rtd[f'{m_}_valid_frac'] = float(np.mean(jw[k] - CLEAN_GAP - CLEAN_START >= CLEAN_MIN))
        out['rt'] = rtd
    # F geometry: all stable neurons, and the gated_cv subset (even trials)
    out['F'] = {}
    for nm in ('all', 'gated_cv'):
        if nm == 'all':
            Xa = s['R'][WIN_MODE].astype(float)
            tm = np.ones(Xa.shape[1], bool)
        else:
            m = s['member']['gated_cv']
            if m.sum() < 10:
                continue
            Xa = s['R'][WIN_MODE][m].astype(float) * s['sign']['gated_cv'][m][:, None]
            tm = s['half_even']
        tm = tm & np.isfinite(Xa).all(0)
        W = np.flatnonzero((mod == 'W') & lick & tm)
        A = np.flatnonzero((mod == 'A') & lick & tm)
        sc = np.maximum(np.abs(Xa[:, W].mean(1)), np.abs(Xa[:, A].mean(1))) + SOFT
        Xa = Xa / sc[:, None]
        ww = WIN_W if nm == 'all' else WIN_W // 2
        pts = []
        for j in range(0, len(W) - ww + 1, WIN_STEP):
            kw = W[j:j + ww]
            ka = A[(st[A] >= st[kw[0]]) & (st[A] <= st[kw[-1]])]
            if len(ka) < MIN_A:
                continue
            w1, w2 = Xa[:, kw[0::2]].mean(1), Xa[:, kw[1::2]].mean(1)
            a1, a2 = Xa[:, ka[0::2]].mean(1), Xa[:, ka[1::2]].mean(1)
            cs = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
            rw, ra = cs(w1, w2), cs(a1, a2)
            cross = 0.5 * (cs(w1, a2) + cs(w2, a1))
            corr = cross / np.sqrt(rw * ra) if rw > 0.05 and ra > 0.05 else np.nan
            pts.append(dict(widx=float(np.mean(ax['widx'][kw])), cos=cross, cos_corr=corr, rel_w=rw, rel_a=ra,
                            norm_w=float(np.linalg.norm(Xa[:, kw].mean(1)) / np.sqrt(Xa.shape[0])),
                            norm_a=float(np.linalg.norm(Xa[:, ka].mean(1)) / np.sqrt(Xa.shape[0]))))
        out['F'][nm] = pd.DataFrame(pts)
    return out


# ------------------------------------------------------------------ value model
def fit_q(choice, cohort):
    """Q-learning on whisker choices; returns Q before each whisker trial"""
    rew = 1.0 if cohort == 'R+' else 0.0

    def run(p):
        a, b, c, q0 = 1 / (1 + np.exp(-p[0])), np.exp(p[1]), p[2], 1 / (1 + np.exp(-p[3]))
        q, Q, nll = q0, np.empty(len(choice)), 0.0
        for i, ch in enumerate(choice):
            Q[i] = q
            pl = 1 / (1 + np.exp(-(b * q + c)))
            pl = min(max(pl, 1e-6), 1 - 1e-6)
            nll -= np.log(pl if ch else 1 - pl)
            if ch:
                q += a * (rew - q)
        return nll, Q
    best = None
    for p0 in ([-1, 1, -1, 0], [0, 2, -2, 1], [-2, 0.5, 0, -1], [1, 1.5, -1, 0.5]):
        r = minimize(lambda p: run(p)[0], p0, method='Nelder-Mead', options=dict(maxiter=3000, xatol=1e-4, fatol=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    return run(best.x)[1], best.x


# ------------------------------------------------------------------ stats and figure
def two(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return (mannwhitneyu(a, b).pvalue, ttest_ind(a, b, equal_var=False).pvalue) if min(len(a), len(b)) >= 3 else (np.nan, np.nan)


def wil(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return wilcoxon(a).pvalue if len(a) >= 5 and np.any(a != 0) else np.nan


def tabulate(res):
    rows = []
    for r in res:
        for cl in CLASSES:
            if cl not in r:
                continue
            base = dict(session_id=r['session_id'], cohort=r['cohort'], cls=cl, n_neurons=r[cl]['n_neurons'])
            for blk in ('A', 'P', 'D', 'E'):
                for k, v in r[cl].get(blk, {}).items():
                    rows.append(dict(base, measure=f'{blk}_{k}', value=v))
            if 'C' in r[cl]:
                c = r[cl]['C']
                pct = np.mean(c['pseudo'][np.isfinite(c['pseudo'])] < c['step']) if np.isfinite(c['step']) else np.nan
                rows += [dict(base, measure='C_step', value=c['step']),
                         dict(base, measure='C_step_minus_pseudo', value=c['step'] - np.nanmean(c['pseudo'])),
                         dict(base, measure='C_step_percentile', value=pct),
                         dict(base, measure='C_cpW_lag', value=c['cp']['W']['cp'] - c['lt']),
                         dict(base, measure='C_cpA_lag', value=c['cp']['A']['cp'] - c['lt'])]
    for r in res:
        for k, v in r.get('rt', {}).items():
            rows.append(dict(session_id=r['session_id'], cohort=r['cohort'], cls='behaviour', n_neurons=np.nan,
                             measure=f'RT_{k}', value=v * 1000 if not k.endswith('frac') else v))
    d = pd.DataFrame(rows)
    st = []
    for (cl, m), g in d.groupby(['cls', 'measure']):
        a, b = g[g.cohort == 'R+'].value, g[g.cohort == 'R-'].value
        pm, pw = two(a, b)
        st.append(dict(cls=cl, measure=m, n_rplus=int(a.notna().sum()), n_rminus=int(b.notna().sum()), med_rplus=a.median(),
                       med_rminus=b.median(), p0_rplus=wil(a), p0_rminus=wil(b), p0_all=wil(g.value), p_mw=pm, p_welch=pw))
    return d, pd.DataFrame(st)


def figure(res, d, st, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rng = np.random.default_rng(0)

    def dots(ax, cl, meas, labels, title):
        for i, m in enumerate(meas):
            g = d[(d.cls == cl) & (d.measure == m)]
            s = st[(st.cls == cl) & (st.measure == m)]
            for k, c_ in enumerate(('R+', 'R-')):
                v = g[g.cohort == c_].value.dropna()
                x = i + (k - 0.5) * 0.36
                ax.scatter(x + rng.uniform(-0.07, 0.07, len(v)), v, s=8, color=COL[c_], alpha=0.55, lw=0)
                if len(v):
                    ax.plot([x - 0.14, x + 0.14], [v.median()] * 2, color='k', lw=2)
            if len(s):
                s = s.iloc[0]
                ax.text(i, 1.0, ''.join(['+' if s.p0_rplus < 0.05 else '', '-' if s.p0_rminus < 0.05 else '',
                                         '*' if (s.p_mw < 0.05 and s.p_welch < 0.05) else '']), ha='center', va='bottom',
                        fontsize=9, transform=ax.get_xaxis_transform())
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xticks(range(len(meas)), labels, fontsize=7)
        ax.set_title(title, fontsize=8, pad=12)
        ax.tick_params(labelsize=7)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)

    note = '+ / - : R+ / R- median != 0 (Wilcoxon p < 0.05); * R+ vs R- (MW and Welch p < 0.05); sessions = dots'
    with PdfPages(path) as pdf:
        # A, D, E summary
        fig, axs = plt.subplots(len(CLASSES), 3, figsize=(13, 3.0 * len(CLASSES)), squeeze=False)
        for i, cl in enumerate(CLASSES):
            dots(axs[i, 0], cl, ['A_dW', 'A_dA', 'A_dWA'], ['W hit', 'A hit', 'W - A'], f'{cl}: late - early third (norm.)')
            dots(axs[i, 1], cl, ['D_b_prevW_onW', 'D_b_Ahits_onW', 'D_b_FA_onW', 'D_b_prevW_onA', 'D_b_spec'],
                 ['prev W lick\n-> W hit', 'A hits\n-> W hit', 'FA\n-> W hit', 'prev W lick\n-> A hit', 'W - A'],
                 f'{cl}: next-hit update (beta, norm.)')
            dots(axs[i, 2], cl, ['E_bV_W', 'E_bV_A', 'E_bV_spec', 'E_gain_W', 'E_gain_A'],
                 ['beta V\nW hit', 'beta V\nA hit', 'W - A', 'CV R2 gain\nW hit', 'CV R2 gain\nA hit'],
                 f'{cl}: whisker value model')
        fig.suptitle('Early vs late thirds (A), next-hit updates (D, criterion 4.1), value model (E, criterion 4.2); ' + note,
                     fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        pdf.savefig(fig)
        plt.close(fig)
        # P before / after the learning trial and reaction times
        fig, axs = plt.subplots(1, len(CLASSES) + 1, figsize=(3.4 * (len(CLASSES) + 1), 3.6), squeeze=False)
        for i, cl in enumerate(CLASSES):
            dots(axs[0, i], cl, ['P_dW', 'P_dA', 'P_dWA'], ['W hit', 'A hit', 'W - A'],
                 f'{cl}\n{CLS_WIN[cl]} window: post - pre learning trial')
        if (d.cls == 'behaviour').any():
            dots(axs[0, -1], 'behaviour', ['RT_W_d', 'RT_A_d', 'RT_W_d_thirds', 'RT_A_d_thirds'],
                 ['W pre->post', 'A pre->post', 'W early->late', 'A early->late'], 'jaw-onset latency change (ms)')
        fig.suptitle('Before vs after the learning trial (normalised responses) and reaction-time changes; ' + note, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        pdf.savefig(fig)
        plt.close(fig)
        if WIN_MODE == 'clean' and 'PS' in res[0]['_s']:
            psth_pages(res, pdf, plt)
        # B spline trajectories
        fig, axs = plt.subplots(len(CLASSES), 3, figsize=(13, 2.8 * len(CLASSES)), squeeze=False)
        for i, cl in enumerate(CLASSES):
            for j, (a, xl) in enumerate((('time', 'session time (fraction)'), ('exp', 'whisker licks so far'),
                                         ('lt', 'whisker trials from learning trial'))):
                ax = axs[i, j]
                for c_ in ('R+', 'R-'):
                    for tt, ls in (('W', '-'), ('A', '--')):
                        Y = np.array([r[cl]['B'][a][tt] for r in res if r['cohort'] == c_ and cl in r and a in r[cl].get('B', {})])
                        if not len(Y):
                            continue
                        with np.errstate(all='ignore'):
                            mu, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(np.sum(np.isfinite(Y), 0))
                        ok = np.sum(np.isfinite(Y), 0) >= 5
                        ax.plot(GRIDS[a][ok], mu[ok], color=COL[c_], ls=ls, lw=1.4,
                                label=f'{c_} {"W hit" if tt == "W" else "A hit"}')
                        ax.fill_between(GRIDS[a][ok], (mu - se)[ok], (mu + se)[ok], color=COL[c_], alpha=0.12, lw=0)
                if a == 'lt':
                    ax.axvline(0, color='k', lw=0.6)
                ax.set_xlabel(xl, fontsize=7)
                if j == 0:
                    ax.set_ylabel(f'{cl}\nnorm. response', fontsize=7)
                ax.tick_params(labelsize=6)
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
        axs[0, 0].legend(fontsize=6, frameon=False)
        fig.suptitle(f'Spline trajectories (natural cubic, df {DF}) of the normalised W-hit (solid) and A-hit (dashed) '
                     'responses; session median over neurons, mean +- SEM over sessions (>= 5 sessions per point)', fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        pdf.savefig(fig)
        plt.close(fig)
        # C timing
        fig, axs = plt.subplots(len(CLASSES), 3, figsize=(13, 2.9 * len(CLASSES)), squeeze=False)
        rel = np.arange(-30, 61)
        for i, cl in enumerate(CLASSES):
            ax = axs[i, 0]
            for c_ in ('R+', 'R-'):
                rs = [r[cl]['C'] for r in res if r['cohort'] == c_ and cl in r and 'C' in r[cl]]
                if not rs:
                    continue
                def aligned(c, lt):
                    gi = np.arange(len(c['curve']))
                    return np.interp(rel, gi - lt, c['curve'], left=np.nan, right=np.nan)
                Y = np.array([aligned(c, c['lt']) for c in rs])
                base = np.nanmean(Y[:, rel < 0], 1, keepdims=True)
                Y = Y - base
                with np.errstate(all='ignore'):
                    mu = np.nanmean(Y, 0)
                nulls = []
                prng = np.random.default_rng(1)
                for _ in range(200):
                    Z = []
                    for c in rs:
                        z = aligned(c, prng.choice(c['pseudo_lt']))
                        Z.append(z - np.nanmean(z[rel < 0]))
                    with np.errstate(all='ignore'):
                        nulls.append(np.nanmean(Z, 0))
                lo, hi = np.nanpercentile(nulls, [2.5, 97.5], axis=0)
                ax.fill_between(rel, lo, hi, color=COL[c_], alpha=0.12, lw=0)
                ax.plot(rel, mu, color=COL[c_], lw=1.5, label=f'{c_} (n = {len(rs)})')
                out_ = (mu < lo) | (mu > hi)
                on = next((x for j_, x in enumerate(rel) if x >= -30 and out_[j_:j_ + 3].all() and j_ + 3 <= len(rel)), None)
                if on is not None:
                    ax.axvline(on, color=COL[c_], ls=':', lw=1)
            ax.axvline(0, color='k', lw=0.6)
            ax.axhline(0, color='k', lw=0.4)
            ax.set_xlabel('whisker trials from learning trial', fontsize=7)
            ax.set_ylabel(f'{cl}\nW - A (norm.), pre-LT = 0', fontsize=7)
            ax.legend(fontsize=6, frameon=False)
            dots(axs[i, 1], cl, ['C_step_minus_pseudo', 'C_step_percentile'], ['step - pseudo', 'percentile\nvs pseudo'],
                 f'{cl}: step at the learning trial')
            dots(axs[i, 2], cl, ['C_cpW_lag', 'C_cpA_lag'], ['W-hit change point', 'A-hit change point'],
                 f'{cl}: change point - learning trial (whisker trials)')
            for ax in axs[i, :1]:
                ax.tick_params(labelsize=6)
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
        fig.suptitle('Timing (criterion 3): learning-trial-aligned W - A curve (shading = 95 % pseudo-learning-trial band, '
                     'dotted = divergence onset), step vs pseudo, change-point lags; ' + note, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        pdf.savefig(fig)
        plt.close(fig)
        # F geometry
        fig, axs = plt.subplots(2, 3, figsize=(13, 7), squeeze=False)
        for i, nm in enumerate(('all', 'gated_cv')):
            for j, (col, yl) in enumerate((('cos_corr', 'noise-corrected cos(W hit, A hit)'), ('norm_w', 'W-hit vector norm'),
                                           ('norm_a', 'A-hit vector norm'))):
                ax = axs[i, j]
                for c_ in ('R+', 'R-'):
                    Ys, Fs = [], []
                    for r in res:
                        if r['cohort'] != c_ or nm not in r['F'] or not len(r['F'][nm]) or not np.isfinite(r['lt_idx']):
                            continue
                        f = r['F'][nm]
                        x = f.widx.to_numpy() - r['lt_idx']
                        Ys.append(np.interp(np.arange(-30, 61, 5), x, f[col].to_numpy(), left=np.nan, right=np.nan))
                    if not Ys:
                        continue
                    Y = np.array(Ys)
                    with np.errstate(all='ignore'):
                        mu, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(np.sum(np.isfinite(Y), 0))
                    xg = np.arange(-30, 61, 5)
                    ok = np.sum(np.isfinite(Y), 0) >= 5
                    ax.plot(xg[ok], mu[ok], color=COL[c_], lw=1.5, label=f'{c_} (n = {len(Ys)})')
                    ax.fill_between(xg[ok], (mu - se)[ok], (mu + se)[ok], color=COL[c_], alpha=0.15, lw=0)
                ax.axvline(0, color='k', lw=0.6)
                ax.set_title(f'{"all stable neurons" if nm == "all" else "whisker-gated (odd labels, even trials)"}: {yl}',
                             fontsize=8)
                ax.set_xlabel('whisker trials from learning trial', fontsize=7)
                ax.legend(fontsize=6, frameon=False)
                ax.tick_params(labelsize=6)
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
        fig.suptitle(f'Population geometry: sliding windows of {WIN_W} W hits (step {WIN_STEP}) with the A hits in the same span '
                     f'(>= {MIN_A}); cross-validated cosine corrected for split-half reliability', fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        pdf.savefig(fig)
        plt.close(fig)


def psth_pages(res, pdf, plt):
    """truncated PSTHs (no movement: bins after jaw - CLEAN_GAP removed per trial), class neurons, sign-aligned,
    soft-normalised by one factor per neuron over all conditions"""
    t = (RP.edges(PS_TR)[:-1] + RP.BIN / 2) * 1000
    for split, (e1, e2) in (('learning trial', ('pre', 'post')), ('session thirds', ('early', 'late'))):
        fig, axs = plt.subplots(len(CLASSES) - 1, 4, figsize=(13, 2.6 * (len(CLASSES) - 1)), sharex=True, squeeze=False)
        for i, cl in enumerate([c for c in CLASSES if c != 'sensory']):
            for j, (c_, m_) in enumerate((('R+', 'W'), ('R+', 'A'), ('R-', 'W'), ('R-', 'A'))):
                ax = axs[i, j]
                ys = {e1: [], e2: []}
                for r in res:
                    s_ = r['_s']
                    if r['cohort'] != c_ or not s_['PS']:
                        continue
                    msk = s_['member'][cl]
                    if msk.sum() < MIN_NEURONS:
                        continue
                    sg = s_['sign'][cl][msk][:, None]
                    allp = np.concatenate([np.abs(v[msk]) for v in s_['PS'].values()], 1)
                    with np.errstate(all='ignore'):
                        nrm = np.nanmax(allp, 1)[:, None] + SOFT
                    for en in (e1, e2):
                        ys[en].append(s_['PS'][f'{m_}|{en}'][msk] * sg / nrm)
                for en, ls in ((e1, '--'), (e2, '-')):
                    if not ys[en]:
                        continue
                    Y = np.concatenate(ys[en])
                    ok = np.isfinite(Y).any(1)
                    with np.errstate(all='ignore'):
                        mu = np.nanmean(Y[ok], 0)
                        se = np.nanstd(Y[ok], 0) / np.sqrt(np.maximum(1, np.sum(np.isfinite(Y[ok]), 0)))
                        n_b = np.sum(np.isfinite(Y[ok]), 0)
                    keep = n_b >= max(10, 0.3 * ok.sum())
                    col = '#1a7f37' if m_ == 'W' else '#2b59c3'
                    ax.plot(t[keep], mu[keep], color=col, ls=ls, lw=1.3, label=f'{en} (n = {int(ok.sum())})')
                    ax.fill_between(t[keep], (mu - se)[keep], (mu + se)[keep], color=col, alpha=0.15, lw=0)
                ax.axvline(0, color='k', lw=0.5)
                ax.axhline(0, color='k', lw=0.3)
                ax.axvspan(CLEAN_START * 1000, PS_TR[1] * 1000, color='#f0eef7', lw=0, zorder=0)
                if i == 0:
                    ax.set_title(f'{c_}: {"whisker" if m_ == "W" else "auditory"} hits', fontsize=8, color=COL[c_])
                if j == 0:
                    ax.set_ylabel(f'{cl}\nnorm. response', fontsize=7)
                if i == len(CLASSES) - 2:
                    ax.set_xlabel('time from stimulus (ms)', fontsize=7)
                ax.legend(fontsize=6, frameon=False)
                ax.tick_params(labelsize=6)
                for sp_ in ('top', 'right'):
                    ax.spines[sp_].set_visible(False)
        fig.suptitle(f'Movement-free PSTHs ({split}: dashed {e1}, solid {e2}): each trial truncated at jaw onset - '
                     f'{int(CLEAN_GAP * 1000)} ms; bins shown where >= 30 % of the neurons have data; shading = clean window '
                     f'(from {int(CLEAN_START * 1000)} ms); stable units', fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        pdf.savefig(fig)
        plt.close(fig)


def geometry_stats(res):
    rows = []
    for r in res:
        for nm, f in r['F'].items():
            if not len(f) or len(f) < 2:
                continue
            rows.append(dict(session_id=r['session_id'], cohort=r['cohort'], set=nm,
                             cos_first=f.cos_corr.iloc[0], cos_last=f.cos_corr.iloc[-1],
                             d_cos=f.cos_corr.iloc[-1] - f.cos_corr.iloc[0],
                             d_norm_w=f.norm_w.iloc[-1] - f.norm_w.iloc[0], d_norm_a=f.norm_a.iloc[-1] - f.norm_a.iloc[0]))
    g = pd.DataFrame(rows)
    st = []
    for (nm, m), x in g.melt(id_vars=['session_id', 'cohort', 'set'], value_vars=['d_cos', 'd_norm_w', 'd_norm_a', 'cos_first']).groupby(['set', 'variable']):
        a, b = x[x.cohort == 'R+'].value, x[x.cohort == 'R-'].value
        pm, pw = two(a, b)
        st.append(dict(set=nm, measure=m, med_rplus=a.median(), med_rminus=b.median(), p0_rplus=wil(a), p0_rminus=wil(b),
                       p_mw=pm, p_welch=pw, n_rplus=int(a.notna().sum()), n_rminus=int(b.notna().sum())))
    return g, pd.DataFrame(st)


def main():
    import run_roc as R
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--n-proc', type=int, default=10)
    ap.add_argument('--reuse', action='store_true', help='reuse session_data.pkl')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    v2 = pd.read_parquet(RP.V2_TESTS, columns=['session_id', 'electrode_group', 'cluster_id'])
    sessions = a.sessions or sorted(v2.session_id.unique())
    coh = load_mouse_reference().set_index('mouse_id')['cohort']
    if a.reuse and (OUT / 'session_data.pkl').exists():
        data = pickle.load(open(OUT / 'session_data.pkl', 'rb'))
    else:
        keys = {s: set(zip(g.electrode_group.astype(str), g.cluster_id.astype(int))) for s, g in v2.groupby('session_id')}
        todo = [(R.NWB_DIR / f'{s}.nwb', R.RES / s[:5] / 'whisker_0' / 'roc_analysis', keys.get(s, set())) for s in sessions]
        with mp.get_context('fork').Pool(a.n_proc) as pool:
            data = [r for r in pool.map(session_job, todo) if r is not None]
        for s in data:
            s['cohort'] = coh.get(s['mouse_id'])
            w = s['mod'] == 'W'
            if w.sum() >= 10:
                Q, p = fit_q(s['lick'][w], s['cohort'])
                s['V'] = np.interp(s['st'], s['st'][w], Q)
                s['q_params'] = p
        with open(OUT / 'session_data.pkl', 'wb') as fh:
            pickle.dump(data, fh)
    with mp.get_context('fork').Pool(a.n_proc) as pool:
        res = pool.map(analyse_session, data)
    for r, s_ in zip(res, data):
        r['_s'] = {k: s_[k] for k in ('PS', 'member', 'sign')}
    with open(OUT / 'results.pkl', 'wb') as fh:
        pickle.dump([{k: v for k, v in r.items() if k != '_s'} for r in res], fh)
    d, st = tabulate(res)
    g, gst = geometry_stats(res)
    d.to_csv(OUT / 'session_measures.csv', index=False)
    st.to_csv(OUT / 'stats.csv', index=False)
    g.to_csv(OUT / 'geometry_sessions.csv', index=False)
    gst.to_csv(OUT / 'geometry_stats.csv', index=False)
    figure(res, d, st, OUT / 'roc_decision_dynamics.pdf')
    pd.set_option('display.width', 250)
    print(f'{len(res)} sessions;', pd.Series([r["cohort"] for r in res]).value_counts().to_dict())
    print(st.round(3).to_string(index=False))
    print(gst.round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
