"""
Pilot: within-session rastermap across WHISKER trials (population activity), stable good+MUA units.

Per session (trials = ephys_utilities select_active_trials, whisker trials only):
  response  = rate in the post-sensory pre-movement window minus the trial's baseline rate (-1 s .. -15 ms)
              hits: [50 ms, min(150 ms, jaw - 20 ms)] (>= 30 ms, else dropped); misses: [50, 150] ms
  baseline  = baseline rate of the same trials (control: drift / arousal)
  z-scored per neuron WITHIN trial type (hits, misses separately), lightly smoothed across trials (Gaussian sd 2 trials)
Two matrices per window: 'hits' (whisker hits only) and 'all' (hits + misses, in trial order).
Readouts
  1. neurons sorted by rastermap (features = trials) -> 6 contiguous groups; group trajectories; trial-index slope
     cross-validated: groups from odd trials, trajectories / slopes on even trials (Spearman of group slopes odd vs even)
  2. trials sorted by rastermap (features = neurons) -> Spearman(trial position, trial index) and pre/post learning AUC
  same for the baseline window (control) and 'resid' = response with each neuron's own baseline trajectory
  regressed out (drift control). Sign of trial-sort correlations / AUC is arbitrary -> absolute values.
  ROC classes (sensory, gated_auditory_strict, lick_predictive) shown as bars.
Output: combined_results_ks4/roc_decision/rastermap_trials_pilot/{rastermap_trials_pilot.pdf, summary.csv}
"""
import os
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, mannwhitneyu

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'decision')]          # legacy/ + decision/
import roc_core as C                                                  # noqa: E402
import roc_decision as D                                              # noqa: E402
import roc_decision_learning as RL                                    # noqa: E402
import roc_decision_psth as RP                                        # noqa: E402
import run_roc as RR                                                  # noqa: E402

warnings.filterwarnings('ignore')
OUT = RL.RES / 'roc_decision' / 'rastermap_trials_pilot'
SESSIONS = os.environ.get('RM_SESSIONS', 'AB150_20241219_144646 MH070_20260121_140848 MH069_20260122_111455 '
                          'MH022_20250309_161625 AB129_20240828_112850 AB158_20250413_145012').split()
CLEAN_START, CLEAN_GAP, CLEAN_MIN, LATE_END = 0.050, 0.020, 0.030, 0.150
SMOOTH, N_GROUPS = 2.0, 6
CLASSES = ['sensory', 'gated_auditory_strict', 'lick_predictive']
CCOL = {'sensory': '#1f77b4', 'gated_auditory_strict': '#d62728', 'lick_predictive': '#ff7f0e'}


def load(sid, v2):
    mid = sid[:5]
    od = RR.RES / mid / 'whisker_0' / 'roc_analysis'
    L = pd.read_csv(od / f'{mid}_roc_decision_labels.csv')
    L = L[[(str(e), int(c)) in v2 for e, c in zip(L.electrode_group, L.cluster_id)]]
    L = L[L.bc_label.isin(D.QC_LABELS)].reset_index(drop=True)
    S = C.load_session(RR.NWB_DIR / f'{sid}.nwb')
    T = C.select_trials(S['trials'], trim='none')
    keep = C.DU.select_active_trials(S['trials'].assign(mouse_id=mid, session_id=sid))
    kept = np.round(keep.start_time.to_numpy(float), 4)
    act = (T.ctx == 'active').to_numpy() & np.isin(np.round(T.start_time.to_numpy(float), 4), kept)
    T = T[act & (T['mod'] == 'W').to_numpy()].reset_index(drop=True)
    st, lick = T.start_time.to_numpy(), T['lick'].to_numpy().astype(bool)
    row = {n: i for i, n in enumerate(S['units'].neuron_id.to_numpy())}
    spikes = [S['spikes'][row[n]] for n in L.neuron_id]
    B = C.window_rates(spikes, st, C.WIN['base'], st)
    jaw = C.jaw_onsets(S['path'], T).to_numpy(float) - st
    rt = T.rt.to_numpy(float)
    hi = np.where(lick, np.minimum(LATE_END, jaw - CLEAN_GAP), LATE_END)
    ok = np.where(lick, (jaw > 0) & (jaw <= rt) & (hi - CLEAN_START >= CLEAN_MIN), True)
    st, lick, hi, B = st[ok], lick[ok], hi[ok], B[:, ok]
    lo_t, hi_t = st + CLEAN_START, st + hi
    R = np.empty((len(spikes), len(st)))
    for u, sp in enumerate(spikes):
        R[u] = (np.searchsorted(sp, hi_t) - np.searchsorted(sp, lo_t)) / (hi_t - lo_t)
    return dict(sid=sid, mid=mid, cohort=None, st=st, lick=lick,
                resp=R - B, base=B, t_learn=RL.learning_time(mid, sid),
                cls={c: (L.testable.astype(bool) & L[c].astype(bool)).to_numpy() for c in CLASSES})


def prep(X, types, idx):
    """columns idx; z-score per neuron within trial type; smooth across trials; drop flat neurons"""
    X = X[:, idx].astype(float)
    Z = np.zeros_like(X)
    for t in np.unique(types[idx]):
        m = types[idx] == t
        mu, sd = X[:, m].mean(1, keepdims=True), X[:, m].std(1, keepdims=True)
        Z[:, m] = (X[:, m] - mu) / np.where(sd > 0, sd, 1)
    return gaussian_filter1d(Z, SMOOTH, axis=1, mode='nearest')


def rmap(X):
    from rastermap import Rastermap
    n, f = X.shape
    m = Rastermap(n_clusters=int(min(40, max(5, n // 8))), n_PCs=int(min(64, f - 1)), locality=0.0,
                  time_lag_window=0, verbose=False).fit(X)
    return m.isort, m.embedding.ravel()


def resid(Z, Zb):
    """per neuron: regress out the neuron's own baseline trajectory (OLS with intercept)"""
    out = np.empty_like(Z)
    for u in range(len(Z)):
        A = np.column_stack([np.ones(Z.shape[1]), Zb[u]])
        out[u] = Z[u] - A @ np.linalg.lstsq(A, Z[u], rcond=None)[0]
    sd = out.std(1, keepdims=True)
    return out / np.where(sd > 0, sd, 1)


def groups(isort, n):
    g = np.empty(n, int)
    g[isort] = np.arange(n) * N_GROUPS // n
    return g


def analyse(s, key, which):
    types = s['lick'].astype(int)
    idx = np.flatnonzero(s['lick']) if key == 'hits' else np.arange(len(s['st']))
    if len(idx) < 30:
        return None
    X = s['resp'] if which == 'resid' else s[which]
    keepu = (X[:, idx].std(1) > 0) & (s['base'][:, idx].std(1) > 0)
    Z = prep(X[keepu], types, idx)
    if which == 'resid':
        Z = resid(Z, prep(s['base'][keepu], types, idx))
    isort, _ = rmap(Z)
    if len(idx) >= 40:
        tsort, _ = rmap(Z.T.copy())
        pos = np.empty(len(idx), int)
        pos[tsort] = np.arange(len(idx))
        r_t = abs(spearmanr(pos, np.arange(len(idx)))[0])
    else:
        tsort, pos, r_t = np.arange(len(idx)), np.full(len(idx), np.nan), np.nan
    pre = s['st'][idx] < s['t_learn']
    auc = (mannwhitneyu(pos[pre], pos[~pre]).statistic / (pre.sum() * (~pre).sum())
           if 3 <= pre.sum() <= len(idx) - 3 and np.isfinite(pos).all() else np.nan)
    auc = max(auc, 1 - auc) if np.isfinite(auc) else auc
    lin = np.array([abs(spearmanr(np.arange(len(idx)), z)[0]) for z in Z])
    # CV: groups from odd trials, slopes on even trials
    odd, even = np.arange(len(idx)) % 2 == 0, np.arange(len(idx)) % 2 == 1
    Zo = prep(X[keepu], types, idx[odd])
    Ze = prep(X[keepu], types, idx[even])
    if which == 'resid':
        Zo = resid(Zo, prep(s['base'][keepu], types, idx[odd]))
        Ze = resid(Ze, prep(s['base'][keepu], types, idx[even]))
    go = groups(rmap(Zo)[0], Zo.shape[0])
    so = np.array([spearmanr(np.arange(odd.sum()), Zo[go == k].mean(0))[0] for k in range(N_GROUPS)])
    se = np.array([spearmanr(np.arange(even.sum()), Ze[go == k].mean(0))[0] for k in range(N_GROUPS)])
    return dict(Z=Z, isort=isort, tsort=tsort, idx=idx, keepu=keepu, r_t=r_t, auc=auc, so=so, se=se, lin=np.median(lin),
                cv_r=spearmanr(so, se)[0], g=groups(isort, Z.shape[0]))


def page(pdf, s, res, plt, top='resp', tag='resp'):
    fig, axs = plt.subplots(2, 4, figsize=(20, 10), gridspec_kw=dict(width_ratios=[4, 1, 4, 2]))
    for r, key in enumerate(['hits', 'all']):
        a = res.get((key, top))
        b = res.get((key, 'base'))
        if a is None:
            for ax in axs[r]:
                ax.axis('off')
            continue
        idx, lt = a['idx'], np.searchsorted(s['st'][a['idx']], s['t_learn'])
        ax = axs[r, 0]
        ax.imshow(a['Z'][a['isort']], aspect='auto', cmap='RdBu_r', vmin=-1.5, vmax=1.5, interpolation='none')
        ax.axvline(lt - 0.5, color='k', lw=1.5)
        if key == 'all':
            for j in np.flatnonzero(s['lick'][idx]):
                ax.plot([j, j], [-12, -2], color='g', lw=0.6, clip_on=False)
        ax.set_title(f"{key}: {top}, neurons sorted (n={a['Z'].shape[0]}, trials={len(idx)}); black = learning trial")
        ax.set_xlabel('whisker trial (session order)')
        ax = axs[r, 1]
        cl = np.column_stack([s['cls'][c][a['keepu']][a['isort']] for c in CLASSES]).astype(float)
        ax.imshow(np.where(cl > 0, np.arange(1, 4)[None, :], np.nan), aspect='auto', cmap='tab10', vmin=0, vmax=9,
                  interpolation='none')
        ax.set_xticks(range(3), ['sens', 'gatedA', 'lick'], rotation=45)
        ax.set_yticks([])
        ax = axs[r, 2]
        if b is not None:
            Zb = b['Z'][:, :][a['isort']] if b['Z'].shape[0] == a['Z'].shape[0] else b['Z'][b['isort']]
            ax.imshow(Zb, aspect='auto', cmap='RdBu_r', vmin=-1.5, vmax=1.5, interpolation='none')
            ax.axvline(lt - 0.5, color='k', lw=1.5)
            ax.set_title('baseline window, same neuron order')
        ax = axs[r, 3]
        x = np.arange(len(idx))
        for k in range(N_GROUPS):
            ax.plot(x, a['Z'][a['g'] == k].mean(0) + 1.2 * k, color=plt.cm.viridis(k / N_GROUPS), lw=1.5)
            if b is not None and b['Z'].shape[0] == a['Z'].shape[0]:
                ax.plot(x, b['Z'][a['g'] == k].mean(0) + 1.2 * k, color='0.6', lw=0.8)
        ax.axvline(lt, color='k', lw=1)
        ax.set_title(f"groups (top=first): resp (colour) vs baseline (grey)\n"
                     f"CV slope r={a['cv_r']:.2f}; trial-sort r_t={a['r_t']:.2f} (base {b['r_t'] if b else np.nan:.2f})")
        ax.set_yticks([])
    fig.suptitle(f"{s['sid']} ({s['cohort']})", fontsize=14)
    fig.tight_layout()
    pdf.savefig(fig)
    fig.savefig(OUT / f"{s['sid']}_{tag}.png", dpi=60)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference
    coh = load_mouse_reference().set_index('mouse_id')['cohort']
    v2 = pd.read_parquet(RP.V2_TESTS, columns=['session_id', 'electrode_group', 'cluster_id'])
    keys = {s_: set(zip(g.electrode_group.astype(str), g.cluster_id.astype(int))) for s_, g in v2.groupby('session_id')}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with PdfPages(OUT / 'rastermap_trials_pilot.pdf') as pdf:
        for sid in SESSIONS:
            s = load(sid, keys[sid])
            s['cohort'] = coh.get(s['mid'])
            res = {}
            for key in ('hits', 'all'):
                for which in ('resp', 'base', 'resid'):
                    res[(key, which)] = r = analyse(s, key, which)
                    if r is not None:
                        rows.append(dict(session_id=sid, mouse_id=s['mid'], cohort=s['cohort'], trials=key, window=which,
                                         n_units=r['Z'].shape[0], n_trials=len(r['idx']), trial_sort_r=r['r_t'],
                                         trial_sort_auc_prepost=r['auc'], cv_group_slope_r=r['cv_r'], median_abs_rho_time=r['lin'],
                                         slopes_odd=np.round(r['so'], 2).tolist(), slopes_even=np.round(r['se'], 2).tolist()))
            page(pdf, s, res, plt)
            page(pdf, s, res, plt, top='resid', tag='resid')
            print(sid, 'ok', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'summary.csv', index=False)
    print(df.drop(columns=['slopes_odd', 'slopes_even']).to_string())


if __name__ == '__main__':
    main()
