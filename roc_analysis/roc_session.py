#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/roc_session.py
@time: 2026-12-01

Single-neuron ROC: one trial selection, one measure, one statistic, one registry, one labels table (scheme agreed
with Axel Bisi 2026-12-01; replaces legacy/roc_utils_new, legacy/roc_core + roc_types and decision/roc_decision as pipelines; self-contained).

Trials (ephys_utilities only)
  active   data_utils.keep_active_trials (not passive, perf != 6, early_lick == 0); ALL active trials (no end cut, no warm-up cut)
  passive  data_utils.get_passive_epochs(rule='mid', drop_licks=True) -> passive_pre / passive_post; passive comparisons only
           for units kept by data_utils.keep_passive_data (mouse list + PASSIVE_EXCLUDED_PROBES, e.g. AB155 imec4)
  anchors  stimulus = start_time; lick = start_time + lick_time - response_window_start_time (offset-corrected first lick);
           jaw = dlc_helpers.jaw_onset_times (valid if 0 < jaw <= lick). No-lick trials get pseudo anchors (jaw and lick
           offsets of one randomly drawn lick trial of the source class, paired); spontaneous licks (SL) = onsets of the
           behaviour_analysis spontaneous-lick pipeline (single / short cluster / bout; >= 2.5 s lick-free before; outside
           [start - 1 s, response window stop + 1 s] of every trial), within the active epoch, loaded with ephys_utilities
           load_helpers.load_spontaneous_reward_lick_times; SL jaw onsets from the same files (dlc_helpers.jaw_onset_before:
           onset of the opening continuous with the lick, search [lick - 1.0 s, lick], baseline -2.0 .. -1.0 s).
Measure   rates (spikes/s). Every window outside the baseline minus the trial's baseline rate (-1 s .. -15 ms before the
          stimulus); SL windows minus the SL's own baseline (-1 .. -0.5 s before the lick: SLs have no stimulus). Baseline
          ('state') comparisons use raw baseline rates. Whisker-artefact dead zone (-10..+5 ms around whisker onsets):
          spikes not counted and the overlap removed from the window duration (window_rates).
          Responsiveness (whisker / auditory active, passive pre, passive post): pre (-50..-15 ms) vs post (5..35 ms),
          both minus the trial baseline (user 2026-12-02: the long baseline is compared only with baseline, i.e. the
          'state' family; a 985 ms baseline vs a 30 ms window is biased under AUROC, 72-84 % 'significant' without any
          stimulus). SL responsiveness: [-600, -500] vs [-50, +50] ms around the SL lick; [-400, -300] vs [-50, +50] ms around the SL jaw onset, raw rates (no SL baseline).
          Windows of different length are compared as is (user 2026-12-01: no equal-length windows).
Statistic AUC = Mann-Whitney U / (n1 n2), selectivity = 2 AUC - 1 (positive = class 2 higher); 1000 label permutations
          (shared across units); p_two = min(1, 2 min(p_pos, p_neg)); significant if p_two < 0.05; >= 3 trials per class
          (else NaN); a unit is tested only if its mean raw rate over the analysed events of both classes is >= 0.5 Hz
          (else NaN, 'tested' False): an untested unit is never reported as not significant (labels requiring 'n.s.'
          need tested and not significant). Labels for both movement anchors (suffix _jaw / _lick), no main anchor.
Output    combined_results_ks4/<mouse>/whisker_<day>/roc_analysis/<mouse>_roc.csv: one file, neuron by neuron
          (unit keys + anatomy + labels, one row per test), and <mouse>_roc.json.
Stages    prep (haas: NWB, DLC, trial selection -> combined_results_ks4/roc/prep/<session>.pkl)
          compute (any machine, numpy / scipy / pandas only: prep file -> outputs). Driver: roc_run.py.
"""
from __future__ import annotations

import json
import pathlib
import pickle
import time
import zlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_PERM, ALPHA, N_MIN = 1000, 0.05, 3
MIN_FR = 0.5        # Hz: a unit is tested only if its mean raw rate over the analysed events (both classes) >= MIN_FR
WIN = {'pre': (-0.050, -0.015), 'post': (0.005, 0.035), 'base': (-1.0, -0.015), 'jaw': (-0.050, 0.0), 'lick': (-0.100, 0.0),
       'sl_base': (-1.0, -0.5),
       'sl_lick_pre': (-0.600, -0.500), 'sl_lick_post': (-0.050, 0.050),   # SL responsiveness, around the SL lick
       'sl_jaw_pre': (-0.400, -0.300), 'sl_jaw_post': (-0.050, 0.050)}     # SL responsiveness, around the SL jaw onset
DEAD = (-0.010, 0.005)
SL_PRE = 0.400
RT_SPLIT, RT_BIN = 0.250, 0.050
MODS = {'W': 'whisker', 'A': 'auditory', 'N': 'nostim'}
KEYS = ['mouse_id', 'session_id', 'electrode_group', 'cluster_id', 'neuron_id']
VERSION = 'roc 2026-12-02'


# ================================================================== session loading + trial selection
# (from roc_core.py, now in legacy/, 2026-12-02; trials: ALL active trials, no end cut)
import os                                                               # noqa: E402
import sys                                                              # noqa: E402

for _p in ('/mnt/lsens-analysis/Axel_Bisi/Github/ephys_utilities', 'M:/analysis/Axel_Bisi/Github/ephys_utilities'):
    if os.path.exists(_p) and _p not in sys.path:                      # NAS checkout of ephys_utilities (canonical)
        sys.path.insert(0, _p)
import ephys_utilities.helpers.data_utils as DU                        # noqa: E402

TT = {'whisker_trial': 'W', 'auditory_trial': 'A', 'no_stim_trial': 'N'}
PASSIVE_RULE = 'mid'


def load_session(nwb_path):
    """units (all, spike times as sorted arrays), trials (time-sorted), piezo licks; mouse_id / session_id from the
    file name"""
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


def select_trials(trials, passive_rule=PASSIVE_RULE):
    """trial table with ctx in {active, passive_pre, passive_post, excluded}, modality W / A / N, lick, rt
    (offset-corrected first lick from the stimulus): active = data_utils.keep_active_trials (all of them),
    passive = data_utils.get_passive_epochs(rule, drop_licks=True)"""
    t = trials.copy()
    t['context'] = t['context'].astype(str)
    ctx = pd.Series('excluded', index=t.index)
    act = DU.keep_active_trials(t)
    ctx[act.index] = 'active'
    pre, post = DU.get_passive_epochs(t, rule=passive_rule, drop_licks=True)
    ctx[t.start_time.isin(pre.start_time)] = 'passive_pre'
    ctx[t.start_time.isin(post.start_time)] = 'passive_post'
    t['ctx'] = ctx.values
    t['mod'] = t['trial_type'].map(TT).fillna('')
    t['lick'] = t['lick_flag'] == 1
    t['rt'] = t['lick_time'] - t['response_window_start_time']
    return t


def jaw_onsets(nwb_path, trials):
    """absolute jaw onset per trial (NaN where none), dlc_helpers.jaw_onset_times (trial rule); None if no side
    video"""
    import ephys_utilities.helpers.dlc_helpers as DH
    j = DH.jaw_onset_times(str(nwb_path), trials[['start_time', 'response_window_start_time', 'lick_time']].copy())
    if j is None:
        return None
    return (trials['start_time'] + j['jaw_dlc_onset'].to_numpy()).where(np.isfinite(j['jaw_dlc_onset'].to_numpy()))


# ================================================================== prep (NWB side; ephys_utilities)
def spontaneous_licks(nwb_path, trials):
    """spontaneous-lick onsets and their jaw onsets from the behaviour_analysis spontaneous-lick pipeline
    (<mouse>/whisker_<day>/spontaneous_licks/<session>_spontaneous_licks.csv: single / short_cluster / bout onsets,
    >= 2.5 s lick-free before, outside [start - 1 s, response window stop + 1 s] of every trial; jaw_onset_time from
    dlc_helpers.jaw_onset_before), loaded with ephys_utilities load_helpers.load_spontaneous_reward_lick_times;
    kept within the active epoch (first to last active trial)"""
    import ephys_utilities.helpers.load_helpers as LH
    import ephys_utilities.helpers.data_utils as DU
    rec = LH.load_spontaneous_reward_lick_times([str(nwb_path)], day_to_analyze='all', max_workers=1)
    if rec is None or not len(rec):
        raise FileNotFoundError(f'no spontaneous-lick file for {pathlib.Path(nwb_path).stem}')
    sl = np.asarray(rec.iloc[0]['spontaneous_licks'], float)
    slj = np.asarray(rec.iloc[0]['spontaneous_jaw_onsets'], float)
    act = DU.keep_active_trials(trials)
    keep = (sl >= act.start_time.min()) & (sl <= act.stop_time.max())
    return sl[keep], slj[keep]


def prep_session(nwb_path, day):
    S = load_session(nwb_path)
    T = select_trials(S['trials'])
    T = T[T.ctx != 'excluded'].reset_index(drop=True)
    st = T.start_time.to_numpy(float)
    jaw_abs = jaw_onsets(S['path'], T)
    jaw = np.full(len(T), np.nan) if jaw_abs is None else jaw_abs.to_numpy(float) - st
    rt = T.rt.to_numpy(float)
    lick = T['lick'].to_numpy(bool)
    jaw = np.where(lick & (jaw > 0) & (jaw <= rt), jaw, np.nan)
    rt = np.where(lick & (rt > 0), rt, np.nan)
    sl, slj = spontaneous_licks(S['path'], S['trials'])
    slj = slj if jaw_abs is not None else None
    units = S['units']
    pk = DU.keep_passive_data(units.assign(mouse_id=S['mouse_id'], session_id=S['session_id']))
    has_passive = bool(len(pk)) and (T.ctx == 'passive_pre').any() and (T.ctx == 'passive_post').any()
    lens = np.array([len(s) for s in S['spikes']])
    return dict(mouse_id=S['mouse_id'], session_id=S['session_id'], day=int(day), nwb=str(nwb_path), units=units,
                spike_concat=np.concatenate(S['spikes']) if len(lens) else np.array([]), spike_len=lens,
                trials=pd.DataFrame({'start_time': st, 'ctx': T.ctx.to_numpy(), 'mod': T['mod'].to_numpy(), 'lick': lick,
                                     'rt': rt, 'jaw': jaw}),
                sl=np.asarray(sl, float), sl_jaw=None if slj is None else np.asarray(slj, float),
                has_jaw=jaw_abs is not None, has_passive=has_passive,
                passive_units=units.neuron_id.isin(pk.neuron_id).to_numpy() if has_passive else np.zeros(len(units), bool))


# ================================================================== compute (numpy only)
def window_rates(spikes, anchor, win, dead_onset=None):
    """(U, n) rates in [anchor + win[0], anchor + win[1]); whisker dead zone removed"""
    lo, hi = anchor + win[0], anchor + win[1]
    dur = np.full(len(anchor), win[1] - win[0], float)
    ov = np.zeros(len(anchor))
    if dead_onset is not None:
        olo, ohi = np.maximum(lo, dead_onset + DEAD[0]), np.minimum(hi, dead_onset + DEAD[1])
        ov = np.where(np.isfinite(dead_onset), np.clip(ohi - olo, 0, None), 0.0)
        dur = dur - ov
    R = np.empty((len(spikes), len(anchor)))
    m = ov > 0
    for u, s in enumerate(spikes):
        c = (np.searchsorted(s, hi) - np.searchsorted(s, lo)).astype(float)
        if m.any():
            c[m] -= np.searchsorted(s, ohi[m]) - np.searchsorted(s, olo[m])
        R[u] = c / dur
    return R


def roc_test(X1, X2, rng, n_perm=N_PERM):
    n1, n2 = X1.shape[1], X2.shape[1]
    Rk = rankdata(np.concatenate([X1, X2], 1), axis=1)
    c = n2 * (n2 + 1) / 2
    auc = (Rk[:, n1:].sum(1) - c) / (n1 * n2)
    y = np.r_[np.zeros(n1), np.ones(n2)]
    Pm = np.stack([rng.permutation(y) for _ in range(n_perm)])
    null = (Rk @ Pm.T - c) / (n1 * n2)
    return auc, (null >= auc[:, None] - 1e-12).mean(1), (null <= auc[:, None] + 1e-12).mean(1)


class Session:
    def __init__(self, P, n_perm=N_PERM):
        self.P, self.n_perm = P, n_perm
        self.units = P['units']
        self.spikes = np.split(P['spike_concat'], np.cumsum(P['spike_len'])[:-1]) if len(P['spike_len']) else []
        T = P['trials']
        self.st, self.ctx, self.mod = T.start_time.to_numpy(), T.ctx.to_numpy(), T['mod'].to_numpy()
        self.lick, self.rt, self.jaw = T.lick.to_numpy(bool), T.rt.to_numpy(float), T.jaw.to_numpy(float)
        self.dead = np.where(self.mod == 'W', self.st, np.nan)
        self.U = len(self.units)
        self.seed = zlib.crc32(P['session_id'].encode())
        self.B = window_rates(self.spikes, self.st, WIN['base'], self.dead)          # raw baseline (U, n_trials)
        self.rows, self.sig = [], {}
        self.pseudo = {}

    # ---- trial classes
    def cls(self, mod, ctx='active', lick=None):
        m = (self.ctx == ctx) & (self.mod == mod)
        return m & (self.lick == lick) if lick is not None else m

    def offsets(self, target, source, kind):
        """anchor offsets (s from stimulus) of the `target` trials: own jaw / lick for lick trials, pseudo (paired draw from
        the source lick trials with a valid jaw and lick) for no-lick trials; NaN where none"""
        key = (target, source)
        if key not in self.pseudo:
            tm = self.cls(*target)
            off = {'jaw': self.jaw.copy(), 'lick': self.rt.copy()}
            nl = np.flatnonzero(tm & ~self.lick)
            src = np.flatnonzero(self.cls(*source) & np.isfinite(self.jaw) & np.isfinite(self.rt))
            if len(nl):
                if len(src):
                    rng = np.random.default_rng(self.seed + zlib.crc32(repr(key).encode()))
                    k = rng.choice(src, len(nl))
                    off['jaw'][nl], off['lick'][nl] = self.jaw[k], self.rt[k]
                else:
                    off['jaw'][nl] = off['lick'][nl] = np.nan
            self.pseudo[key] = off
        return self.pseudo[key][kind]

    def rates(self, idx, anchor_off, win, subtract=True):
        """(raw, analysed) rates of trials idx in window `win` around stimulus + anchor_off"""
        raw = window_rates(self.spikes, self.st[idx] + anchor_off, WIN[win], self.dead[idx])
        return raw, (raw - self.B[:, idx] if subtract else raw)

    # ---- test + rows
    def test(self, name, family, anchor, variant, X1, X2, R1=None, R2=None, units_ok=None):
        R1 = X1 if R1 is None else R1
        R2 = X2 if R2 is None else R2
        n1, n2 = X1.shape[1], X2.shape[1]
        out = {'analysis_type': name, 'family': family, 'anchor': anchor, 'variant': variant, 'n_1': n1, 'n_2': n2}
        nan = np.full(self.U, np.nan)
        if min(n1, n2) < N_MIN:
            auc = pp = pn = nan
        else:
            rng = np.random.default_rng(self.seed + zlib.crc32(f'{name}|{variant}'.encode()))
            auc, pp, pn = roc_test(X1, X2, rng, self.n_perm)
        raw_all = np.concatenate([R1, R2], 1)
        mraw = raw_all.mean(1) if raw_all.shape[1] else nan
        ok = np.isfinite(mraw) & (mraw >= MIN_FR)
        if units_ok is not None:
            ok = ok & units_ok
        auc, pp, pn = (np.where(ok, v, np.nan) for v in (auc, pp, pn))
        p2 = np.minimum(1.0, 2 * np.minimum(pp, pn))
        sel = 2 * auc - 1
        sig = np.isfinite(p2) & (p2 < ALPHA)
        mean = lambda X: X.mean(1) if X.shape[1] else nan
        df = pd.DataFrame({'neuron_id': self.units.neuron_id.to_numpy(), 'auc': auc, 'selectivity': sel, 'p_two': p2,
                           'p_pos': pp, 'p_neg': pn, 'significant': sig, 'mean_1': mean(X1), 'mean_2': mean(X2),
                           'raw_rate_1': mean(R1), 'raw_rate_2': mean(R2), 'raw_rate': mraw,
                           'tested': np.isfinite(p2)})
        for k, v in out.items():
            df[k] = v
        self.rows.append(df)
        if variant == 'all':
            self.sig[name] = (sig, np.sign(sel), np.isfinite(p2))

    # ---- families
    def family_stimulus(self):
        P = {}
        for w in ('pre', 'post'):
            raw = window_rates(self.spikes, self.st, WIN[w], self.dead)
            P[w] = (raw, raw - self.B)
        pu = self.P['passive_units']
        for mod in ('W', 'A'):
            for ctx, tag in (('active', 'active'), ('passive_pre', 'passive_pre'), ('passive_post', 'passive_post')):
                m = self.cls(mod, ctx)
                ok = None if ctx == 'active' else pu
                if ctx != 'active' and not self.P['has_passive']:
                    continue
                # responsiveness: pre (-50..-15 ms) vs post (5..35 ms), both minus the trial baseline
                self.test(f'{MODS[mod]}_{tag}', 'stimulus', 'stimulus', 'all', P['pre'][1][:, m], P['post'][1][:, m],
                          P['pre'][0][:, m], P['post'][0][:, m], ok)
        for ctx in ('active', 'passive_pre', 'passive_post'):
            if ctx != 'active' and not self.P['has_passive']:
                continue
            w, a = self.cls('W', ctx), self.cls('A', ctx)
            self.test(f'wh_vs_aud_{ctx}', 'stimulus', 'stimulus', 'all', P['post'][1][:, w], P['post'][1][:, a],
                      P['post'][0][:, w], P['post'][0][:, a], None if ctx == 'active' else pu)
        if self.P['has_passive']:
            for mod in ('W', 'A'):
                a, b = self.cls(mod, 'passive_pre'), self.cls(mod, 'passive_post')
                self.test(f'{MODS[mod]}_pre_vs_post_learning', 'stimulus', 'stimulus', 'all', P['post'][1][:, a],
                          P['post'][1][:, b], P['post'][0][:, a], P['post'][0][:, b], pu)
            X = P['post'][1]
            ap, aq = self.cls('A', 'passive_pre'), self.cls('A', 'passive_post')
            X1 = X[:, self.cls('W', 'passive_pre')] - (X[:, ap].mean(1, keepdims=True) if ap.any() else np.nan)
            X2 = X[:, self.cls('W', 'passive_post')] - (X[:, aq].mean(1, keepdims=True) if aq.any() else np.nan)
            R = P['post'][0]
            self.test('wh_vs_aud_pre_vs_post_learning', 'stimulus', 'stimulus', 'all', X1, X2,
                      R[:, self.cls('W', 'passive_pre')], R[:, self.cls('W', 'passive_post')], pu)
        Xp, Rp = P['post'][1], P['post'][0]
        cr = self.cls('N', lick=False)
        for mod in ('W', 'A'):
            hit, miss = self.cls(mod, lick=True), self.cls(mod, lick=False)
            n = MODS[mod]
            self.test(f'{n}_sensory', 'stimulus', 'stimulus', 'all', Xp[:, cr], Xp[:, miss], Rp[:, cr], Rp[:, miss])
            self.test(f'{n}_choice_early', 'stimulus', 'stimulus', 'all', Xp[:, miss], Xp[:, hit], Rp[:, miss], Rp[:, hit])
            self.test(f'{n}_hit_vs_cr', 'stimulus', 'stimulus', 'all', Xp[:, cr], Xp[:, hit], Rp[:, cr], Rp[:, hit])

    def family_state(self):
        B = self.B
        for mod in ('W', 'A', 'N'):
            a, b = self.cls(mod, lick=False), self.cls(mod, lick=True)
            self.test(f'baseline_{MODS[mod]}_choice', 'state', 'stimulus', 'all', B[:, a], B[:, b])
        if self.P['has_passive']:
            a = ((self.ctx == 'passive_pre') & np.isin(self.mod, ['W', 'A']))
            b = ((self.ctx == 'passive_post') & np.isin(self.mod, ['W', 'A']))
            self.test('baseline_pre_vs_post_learning', 'state', 'stimulus', 'all', B[:, a], B[:, b],
                      units_ok=self.P['passive_units'])

    def _cls_rates(self, target, source, kind, require_lick=None):
        """rates of the active trials of class `target` (mod, ctx, lick) at anchor `kind`; pseudo anchors from `source`"""
        off = self.offsets(target, source, kind)
        idx = np.flatnonzero(self.cls(*target) & np.isfinite(off))
        raw, X = self.rates(idx, off[idx], kind)
        return idx, raw, X

    def family_movement(self, kind):
        """kind = 'jaw' ([jaw - 50, jaw]) or 'lick' ([lick - 100, lick])"""
        if kind == 'jaw' and not self.P['has_jaw']:
            return
        fam = kind
        H = {m: self._cls_rates((m, 'active', True), (m, 'active', True), kind) for m in ('W', 'A', 'N')}   # W/A hits, FA
        # choice: no-lick (pseudo from the same modality's lick trials) vs lick
        for m in ('W', 'A', 'N'):
            _, rn, xn = self._cls_rates((m, 'active', False), (m, 'active', True), kind)
            self.test(f'{MODS[m]}_choice_{kind}', fam, kind, 'all', xn, H[m][2], rn, H[m][1])
        for m in ('W', 'A'):
            n = MODS[m]
            self.test(f'{n}_hit_vs_fa_{kind}', fam, kind, 'all', H['N'][2], H[m][2], H['N'][1], H[m][1])
            _, rc, xc = self._cls_rates(('N', 'active', False), (m, 'active', True), kind)   # CR, pseudo from m hits
            self.test(f'{n}_hit_vs_cr_{kind}', fam, kind, 'all', xc, H[m][2], rc, H[m][1])
        self.test(f'wh_vs_aud_hit_{kind}', fam, kind, 'all', H['W'][2], H['A'][2], H['W'][1], H['A'][1])
        # spontaneous licks: own baseline (-1 .. -0.5 s before the lick)
        sl = self.P['sl']
        sla = sl if kind == 'lick' else (self.P['sl_jaw'] if self.P['sl_jaw'] is not None else np.full(len(sl), np.nan))
        ok = np.isfinite(sla)
        if ok.any():
            sb = window_rates(self.spikes, sl[ok], WIN['sl_base'])
            sraw = window_rates(self.spikes, sla[ok], WIN[kind])
            sx = sraw - sb
        else:
            sb = sraw = sx = np.zeros((self.U, 0))
        for m in ('W', 'A'):
            self.test(f'{MODS[m]}_hit_vs_sl_{kind}', fam, kind, 'all', sx, H[m][2], sraw, H[m][1])
        # SL responsiveness (user 2026-12-02): lick anchor [-600, -500] vs [-50, +50] ms around the SL lick; jaw anchor
        # [-400, -300] vs [-50, +50] ms around the SL jaw onset; raw rates (the pre window is the baseline; no SL
        # baseline subtraction: it overlapped the pre window and only coupled the two sides)
        if ok.any():
            a_pre = window_rates(self.spikes, sla[ok], WIN[f'sl_{kind}_pre'])
            a_post = window_rates(self.spikes, sla[ok], WIN[f'sl_{kind}_post'])
            self.test(f'sl_{kind}', fam, kind, 'all', a_pre, a_post)
        else:
            e = np.zeros((self.U, 0))
            self.test(f'sl_{kind}', fam, kind, 'all', e, e)
        # reaction-time variants (lick anchor, lick-trial comparisons)
        if kind == 'lick':
            for name, a, b in (('whisker_hit_vs_fa_lick', 'N', 'W'), ('auditory_hit_vs_fa_lick', 'N', 'A'),
                               ('wh_vs_aud_hit_lick', 'W', 'A')):
                ia, ib = H[a][0], H[b][0]
                for v in ('short_rt', 'long_rt', 'rt_matched'):
                    sa, sb_ = self._rt_subset(ia, ib, v, name)
                    ka, kb = np.isin(ia, sa), np.isin(ib, sb_)
                    self.test(name, fam, kind, v, H[a][2][:, ka], H[b][2][:, kb], H[a][1][:, ka], H[b][1][:, kb])

    def _rt_subset(self, ia, ib, variant, name):
        rt = self.rt
        if variant == 'short_rt':
            return ia[rt[ia] < RT_SPLIT], ib[rt[ib] < RT_SPLIT]
        if variant == 'long_rt':
            return ia[rt[ia] >= RT_SPLIT], ib[rt[ib] >= RT_SPLIT]
        rng = np.random.default_rng(self.seed + zlib.crc32(f'{name}|rt_matched'.encode()))
        ba, bb = np.floor(rt[ia] / RT_BIN).astype(int), np.floor(rt[ib] / RT_BIN).astype(int)
        ka, kb = [], []
        for b in np.intersect1d(ba, bb):
            ca, cb = ia[ba == b], ib[bb == b]
            n = min(len(ca), len(cb))
            ka.append(rng.choice(ca, n, replace=False))
            kb.append(rng.choice(cb, n, replace=False))
        return (np.concatenate(ka) if ka else ia[:0]), (np.concatenate(kb) if kb else ib[:0])

    # ---- labels
    def labels(self):
        S = self.sig
        U = self.U
        z = np.zeros(U, bool)
        sig = lambda k: S[k][0] if k in S else z
        sgn = lambda k: S[k][1] if k in S else np.full(U, np.nan)
        ns = lambda k: (S[k][2] & ~S[k][0]) if k in S else z                    # tested (>= MIN_FR) and not significant
        L = pd.DataFrame({'neuron_id': self.units.neuron_id.to_numpy()})
        for m in ('whisker', 'auditory'):
            L[f'responsive_{m}'] = sig(f'{m}_active') | sig(f'{m}_passive_pre') | sig(f'{m}_passive_post')
            L[f'sensory_{m}'] = sig(f'{m}_sensory')
            L[f'early_choice_{m}'] = sig(f'{m}_choice_early')
        wa, aa, wva = sig('whisker_active'), sig('auditory_active'), sig('wh_vs_aud_active')
        d = np.where(sgn('wh_vs_aud_active') > 0, 'auditory', 'whisker')
        L['modality_preference'] = np.select([wa & aa, wva, wa, aa], ['bimodal', d, 'whisker', 'auditory'], 'non_responsive')
        for k in ('jaw', 'lick'):
            sfx = f'_{k}'
            for m in ('whisker', 'auditory', 'nostim'):
                L[f'choice_{m}{sfx}'] = sig(f'{m}_choice_{k}')
            L[f'lick_predictive{sfx}'] = sig(f'whisker_choice_{k}') & sig(f'nostim_choice_{k}') & \
                (sgn(f'whisker_choice_{k}') == sgn(f'nostim_choice_{k}'))
            g = sig(f'whisker_choice_{k}') & sig(f'whisker_hit_vs_fa_{k}') & ns('whisker_sensory') & ns(f'nostim_choice_{k}')
            L[f'gated_whisker{sfx}'] = g
            L[f'gated_whisker_same_sign{sfx}'] = g & (sgn(f'whisker_choice_{k}') == sgn(f'whisker_hit_vs_fa_{k}'))
            ga = sig(f'auditory_hit_vs_fa_{k}') & sig(f'auditory_hit_vs_cr_{k}') & ns(f'nostim_choice_{k}')
            L[f'gated_auditory{sfx}'] = ga
            L[f'gated_auditory_strict{sfx}'] = ga & ns('auditory_passive_pre')
            L[f'motor_sl{sfx}'] = sig(f'sl_{k}')
        return L

    def run(self):
        self.family_stimulus()
        self.family_state()
        self.family_movement('jaw')
        self.family_movement('lick')
        R = pd.concat(self.rows, ignore_index=True)
        keys = self.units[['electrode_group', 'cluster_id', 'neuron_id']].assign(
            mouse_id=self.P['mouse_id'], session_id=self.P['session_id'])
        R = keys.merge(R, on='neuron_id', how='right')
        R['electrode_group'] = R['electrode_group'].astype(str)
        L = self.units.assign(mouse_id=self.P['mouse_id'], session_id=self.P['session_id'],
                              passive_unit=self.P['passive_units']).merge(self.labels(), on='neuron_id')
        L['electrode_group'] = L['electrode_group'].astype(str)
        return R, L


def compute_session(prep_file, out_dir, n_perm=N_PERM):
    t0 = time.time()
    P = prep_file if isinstance(prep_file, dict) else pickle.load(open(prep_file, 'rb'))
    S = Session(P, n_perm)
    R, L = S.run()
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = P['mouse_id']
    # one csv, neuron by neuron: unit metadata + one row per test + the unit's labels (repeated on its rows)
    A = L.merge(R.drop(columns=['mouse_id', 'session_id', 'electrode_group', 'cluster_id']), on='neuron_id', how='left')
    A = A[KEYS + [c for c in A.columns if c not in KEYS]].sort_values(['neuron_id', 'family', 'analysis_type', 'variant'])
    f = out_dir / f'{m}_roc.csv'
    tmp = pathlib.Path(str(f) + '.partial')
    A.to_csv(tmp, index=False)
    tmp.replace(f)
    T = P['trials']
    cfg = dict(version=VERSION, session_id=P['session_id'], mouse_id=m, day=P['day'], nwb=P['nwb'],
               created=time.strftime('%Y-%m-%d %H:%M'), windows=WIN, dead_zone=DEAD, n_perm=n_perm, alpha=ALPHA, n_min=N_MIN,
               min_fr=MIN_FR,
               trials='keep_active_trials, all active trials (no end cut); passive get_passive_epochs(mid, drop_licks)',
               has_jaw=bool(P['has_jaw']), has_passive=bool(P['has_passive']), n_passive_units=int(P['passive_units'].sum()),
               n_units=int(S.U), n_tests=int(R.groupby(['analysis_type', 'variant']).ngroups),
               n_trials=T.groupby(['ctx', 'mod', 'lick']).size().rename('n').reset_index().astype(str).to_dict('records'),
               n_jaw=int(np.isfinite(T.jaw).sum()), n_sl=int(len(P['sl'])),
               n_sl_jaw=None if P['sl_jaw'] is None else int(np.isfinite(P['sl_jaw']).sum()),
               seconds=round(time.time() - t0, 1))
    with open(out_dir / f'{m}_roc.json', 'w') as fh:
        json.dump(cfg, fh, indent=1, default=str)
    return cfg
