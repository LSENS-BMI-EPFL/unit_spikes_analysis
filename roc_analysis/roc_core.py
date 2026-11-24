#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/roc_core.py
@time: 2026-11-24

Single ROC module (cleanup of roc_utils.py / roc_utils_new.py / ibl-ai-agent ssl-prelick-convergence 051 + 118; plan reviewed
with Axel Bisi 2026-11-24). One trial selection, one event table per session, one registry of ROC types (roc_types.py),
one statistic. Run with run_roc.py.

Trial selection (ephys_utilities only; never re-implemented here):
  active trials   data_utils.keep_active_trials  (not passive; perf != 6 = excluded / particle off; early_lick == 0); nothing
                  else removed by default (no warm-up cut); optional end trim TRIM = 'none' | 'a1' | 'end10'
  passive trials  data_utils.get_passive_epochs(rule=PASSIVE_RULE, drop_licks=True) -> passive_pre / passive_post
  passive mice    data_utils.keep_passive_data (passive types only for those mice)
  jaw onsets      dlc_helpers.jaw_onset_times (agreed jaw rule JAW_ONSET_PARAMS, side camera from the NWB)
Events: every analysed trial (stimulus onset = start_time; first lick = start_time + lick_time - response_window_start_time,
  i.e. offset-corrected; jaw onset = start_time + jaw_dlc_onset) and spontaneous licks (piezo bout onsets, >= SL_GAP after the
  previous lick, outside every trial window [start - 0.2 s, response window stop + 0.5 s], within the active epoch).
Rates (spikes/s) per unit and event in a window relative to the event, minus the event's own baseline rate (stimulus-anchored
  BASE window for trial events; SL_BASE before the lick for spontaneous licks). Whisker-artefact dead zone (DEAD around each
  whisker onset): its spikes are not counted and its overlap is removed from the window duration (spikes are corrected only for
  display, user 2026-11-24). Only lick / jaw windows of fast whisker hits can overlap it.
Statistic (as roc_utils_new.process_unit): AUC = Mann-Whitney U / (n1 n2) (= sklearn roc_auc_score), selectivity = 2 AUC - 1
  (positive = class 2 higher); N_PERM label permutations; one-tailed p on the side of the observed selectivity; significant if
  p < ALPHA. Output columns keep the roc_results_new names (analysis_type, auc, selectivity, significant, direction, p_value,
  p_value_to_show) plus family, variant, n_1, n_2.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

for _p in ('/mnt/lsens-analysis/Axel_Bisi/Github/ephys_utilities', 'M:/analysis/Axel_Bisi/Github/ephys_utilities'):
    if os.path.exists(_p) and _p not in sys.path:                  # NAS checkout of ephys_utilities (canonical)
        sys.path.insert(0, _p)
import ephys_utilities.helpers.data_utils as DU                    # noqa: E402

N_PERM = 1000
ALPHA = 0.05
N_MIN_LICK = 3                     # min events per class, lick / jaw families (051)
N_MIN_STIM = 1                     # stimulus / state / spont families (as roc_utils_new)
MIN_FR_LICK = 0.1                  # Hz, mean raw rate in the lick / jaw window over the analysed events (051)
RT_SPLIT, RT_BIN = 0.250, 0.050    # lick-family RT variants (051)
SL_GAP = 1.0
TRIM = os.environ.get('ROC_TRIM', 'none')
PASSIVE_RULE = os.environ.get('ROC_PASSIVE_RULE', 'mid')
DEAD = (-0.010, 0.005)
WIN = {'pre': (-0.050, -0.015), 'post': (0.005, 0.035), 'base': (-1.0, -0.015), 'prelick': (-0.100, 0.0),
       'jaw_pre': (-0.100, 0.0), 'jaw_centered': (-0.050, 0.050), 'spont_pre': (-0.400, -0.200), 'spont_post': (0.0, 0.200),
       'sl_base': (-1.0, -0.5)}
TT = {'whisker_trial': 'W', 'auditory_trial': 'A', 'no_stim_trial': 'N'}


# ------------------------------------------------------------------ session data
def load_session(nwb_path):
    """units (all, spike times as sorted arrays), trials (time-sorted), piezo licks; mouse_id / session_id from the file name"""
    from pynwb import NWBHDF5IO
    nwb_path = pathlib.Path(nwb_path)
    with NWBHDF5IO(str(nwb_path), 'r', load_namespaces=True) as io:
        nwb = io.read()
        units = nwb.units.to_dataframe()
        units['neuron_id'] = units.index
        units = DU.convert_electrode_group_object_to_columns(units)
        cols = [c for c in ['electrode_group', 'cluster_id', 'neuron_id', 'firing_rate', 'target_region', 'bc_label']
                if c in units] + [c for c in units.columns if 'ccf' in c]
        spikes = [np.sort(np.asarray(s, float)) for s in units['spike_times']]
        units = units[cols].reset_index(drop=True)
        trials = nwb.trials.to_dataframe().sort_values('start_time').reset_index(drop=True)
        try:
            licks = np.sort(np.asarray(nwb.processing['behavior'].data_interfaces['BehavioralEvents']
                                       .time_series['piezo_lick_times'].data[:], float))
        except KeyError:
            licks = np.array([])
    units['mouse_id'], units['session_id'] = nwb_path.name[:5], nwb_path.stem
    return dict(units=units, spikes=spikes, trials=trials, licks=licks, path=nwb_path,
                mouse_id=nwb_path.name[:5], session_id=nwb_path.stem)


def select_trials(trials, trim=TRIM, passive_rule=PASSIVE_RULE):
    """trial table with ctx in {active, passive_pre, passive_post, excluded}, modality W / A / N, lick, rt, first_lick_time"""
    t = trials.copy()
    t['context'] = t['context'].astype(str)
    ctx = pd.Series('excluded', index=t.index)
    act = DU.keep_active_trials(t)
    if trim == 'a1' and len(act):                                  # terminal disengagement, rule A1 (skill ssl-trial-exclusion)
        lk = np.where(act['lick_flag'].to_numpy() == 1)[0]
        if len(lk):
            tail = act.iloc[lk[-1] + 1:]
            if (tail.trial_type == 'whisker_trial').sum() >= 5 and (tail.trial_type == 'auditory_trial').sum() >= 1:
                act = act.iloc[:lk[-1] + 1]
    elif trim == 'end10' and len(act):                             # last 10 % of the active epoch duration
        t0, t1 = act.start_time.min(), act.start_time.max()
        act = act[act.start_time < t1 - 0.10 * (t1 - t0)]
    elif trim != 'none':
        raise ValueError(trim)
    ctx[act.index] = 'active'
    pre, post = DU.get_passive_epochs(t, rule=passive_rule, drop_licks=True)
    ctx[t.start_time.isin(pre.start_time)] = 'passive_pre'
    ctx[t.start_time.isin(post.start_time)] = 'passive_post'
    t['ctx'] = ctx.values
    t['mod'] = t['trial_type'].map(TT).fillna('')
    t['lick'] = t['lick_flag'] == 1
    t['rt'] = t['lick_time'] - t['response_window_start_time']
    t['first_lick_time'] = t['start_time'] + t['rt']
    return t


def spontaneous_licks(licks, trials, ctx_trials):
    """bout-onset piezo licks outside every trial window, within the active epoch (051 definition)"""
    if not len(licks):
        return licks
    onset = licks[np.r_[True, np.diff(licks) >= SL_GAP]]
    inside = np.zeros(len(onset), bool)
    for a, b in zip(trials.start_time.to_numpy() - 0.2, trials.response_window_stop_time.to_numpy() + 0.5):
        inside |= (onset >= a) & (onset <= b)
    act = ctx_trials[ctx_trials.ctx == 'active']
    if not len(act):
        return onset[:0]
    return onset[~inside & (onset >= act.start_time.min()) & (onset <= act.stop_time.max())]


def jaw_onsets(nwb_path, trials):
    """absolute jaw onset per trial (NaN where none), dlc_helpers.jaw_onset_times; None if no usable side video"""
    import ephys_utilities.helpers.dlc_helpers as DH
    j = DH.jaw_onset_times(str(nwb_path), trials[['start_time', 'response_window_start_time', 'lick_time']].copy())
    if j is None:
        return None
    return (trials['start_time'] + j['jaw_dlc_onset'].to_numpy()).where(np.isfinite(j['jaw_dlc_onset'].to_numpy()))


# ------------------------------------------------------------------ rates
def window_rates(spikes, anchor, win, dead_onset=None):
    """(U, n) rates in [anchor + win[0], anchor + win[1]); spikes inside the whisker dead zone of dead_onset (absolute,
    NaN = none) are not counted and the overlap is removed from the duration"""
    lo, hi = anchor + win[0], anchor + win[1]
    dur = np.full(len(anchor), win[1] - win[0], float)
    if dead_onset is not None:
        dlo, dhi = dead_onset + DEAD[0], dead_onset + DEAD[1]
        olo, ohi = np.maximum(lo, dlo), np.minimum(hi, dhi)
        ov = np.where(np.isfinite(dead_onset), np.clip(ohi - olo, 0, None), 0.0)
        dur = dur - ov
    R = np.empty((len(spikes), len(anchor)))
    for u, s in enumerate(spikes):
        c = np.searchsorted(s, hi) - np.searchsorted(s, lo)
        if dead_onset is not None:
            m = ov > 0
            if m.any():
                c[m] -= np.searchsorted(s, ohi[m]) - np.searchsorted(s, olo[m])
        R[u] = c / dur
    return R


# ------------------------------------------------------------------ statistic
def roc_test(X1, X2, rng, n_perm=N_PERM):
    """X1 (U, n1), X2 (U, n2) -> auc, p_pos, p_neg (U,); label permutations shared across units"""
    n1, n2 = X1.shape[1], X2.shape[1]
    X = np.concatenate([X1, X2], 1)
    Rk = rankdata(X, axis=1)
    c = n2 * (n2 + 1) / 2
    auc = (Rk[:, n1:].sum(1) - c) / (n1 * n2)
    y = np.r_[np.zeros(n1), np.ones(n2)]
    Pm = np.stack([rng.permutation(y) for _ in range(n_perm)])
    null = (Rk @ Pm.T - c) / (n1 * n2)
    return auc, (null >= auc[:, None] - 1e-12).mean(1), (null <= auc[:, None] + 1e-12).mean(1)


def result_rows(units, name, family, variant, auc, p_pos, p_neg, n1, n2, valid=None):
    """rows in the roc_results_new convention (p_value = shown p if significant, else the positive-side p)"""
    sel = 2 * auc - 1
    p_show = np.where(sel >= 0, p_pos, p_neg)
    sig = p_show < ALPHA
    if valid is not None:
        auc, sel, p_show, sig = (np.where(valid, v, np.nan) for v in (auc, sel, p_show, sig.astype(float)))
        sig = sig == 1
    pos, neg = (('auditory', 'whisker') if 'wh_vs_aud' in name else ('positive', 'negative'))
    direction = np.where(sig, np.where(sel > 0, pos, neg), None)
    out = units.copy()
    out['area'] = out.get('ccf_atlas_parent_acronym')
    out = out.assign(analysis_type=name, family=family, variant=variant, auc=auc, selectivity=sel, significant=sig,
                     direction=direction, p_value=np.where(sig, p_show, p_pos), p_value_to_show=np.where(sig, p_show, p_pos),
                     n_1=n1, n_2=n2)
    return out


# ------------------------------------------------------------------ session
def run_session(nwb_path, families, out_dir, seed=0, save_trials=True, n_perm=N_PERM):
    import roc_types as RT                                            # registry (same folder)
    t0 = time.time()
    S = load_session(nwb_path)
    T = select_trials(S['trials'])
    has_passive = len(DU.keep_passive_data(pd.DataFrame({'mouse_id': [S['mouse_id']]}))) > 0 and \
        (T.ctx == 'passive_pre').any() and (T.ctx == 'passive_post').any()
    sl = spontaneous_licks(S['licks'], S['trials'], T)
    jaw = jaw_onsets(S['path'], T) if 'jaw' in families else None
    ctxt = dict(units=S['units'], spikes=S['spikes'], T=T, sl=sl, jaw=jaw, has_passive=has_passive,
                rng=np.random.default_rng(seed), n_perm=n_perm, cache={})
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for fam in families:
        rows = RT.run_family(fam, ctxt)
        if rows is None or not len(rows):
            continue
        if fam == 'stimulus':
            try:
                sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
                import roc_utils_new as RU
                rows = rows.merge(RU.compute_neuron_labels(rows[rows.variant == 'all']), on='neuron_id', how='left')
            except Exception as e:                                    # labels are optional
                print('[roc_core] neuron labels skipped:', repr(e)[:200])
        f = out_dir / f"{S['mouse_id']}_roc_{fam}.csv"
        rows.to_csv(str(f) + '.partial', index=False)
        os.replace(str(f) + '.partial', f)
        counts[fam] = int(len(rows))
    if save_trials:
        np.savez_compressed(out_dir / f"{S['mouse_id']}_roc_trials.npz",
                            **{k: np.asarray(v, np.float32) for k, v in ctxt['cache'].items()},
                            neuron_id=S['units'].neuron_id.to_numpy(), cluster_id=S['units'].cluster_id.to_numpy(),
                            electrode_group=S['units'].electrode_group.astype(str).to_numpy())
    cfg = dict(session_id=S['session_id'], nwb=str(S['path']), created=time.strftime('%Y-%m-%d %H:%M'), code='roc_core.py',
               trim=TRIM, passive_rule=PASSIVE_RULE, has_passive=bool(has_passive), windows=WIN, dead_zone=DEAD,
               n_perm=n_perm, alpha=ALPHA, n_min_lick=N_MIN_LICK, min_fr_lick=MIN_FR_LICK, rows=counts,
               n_trials=T.groupby(['ctx', 'mod', 'lick']).size().rename('n').reset_index().astype(str).to_dict('records'),
               n_spontaneous_licks=int(len(sl)), jaw_onsets=None if jaw is None else int(np.isfinite(jaw).sum()),
               seconds=round(time.time() - t0, 1))
    with open(out_dir / f"{S['mouse_id']}_roc_run.json", 'w') as fh:
        json.dump(cfg, fh, indent=1, default=str)
    return cfg
