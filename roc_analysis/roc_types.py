#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/roc_types.py
@time: 2026-11-24

Registry of ROC types, one family per alignment (roc_core.py does selection, rates and the statistic). Class order follows
roc_utils_new / 051 so selectivity signs are unchanged: (class 1, class 2), positive selectivity = class 2 higher.
Class = (modality, context, lick): modality W / A / N (no stimulus) / WA (whisker or auditory) / * (any); context active /
passive_pre / passive_post; lick True / False / None (any). 'SL' = spontaneous licks.

stimulus  aligned at stimulus (trial) onset; windows pre (-50..-15 ms) and post (5..35 ms); per-trial baseline
state     pre-stimulus window -1 s..-15 ms, raw rates (no baseline correction)
spont     spontaneous-lick responses and comparisons (SL windows -400..-200 / 0..200 ms around the lick; SL baseline -1..-0.5 s)
lick      first-lick aligned, -100..0 ms (051 pre-lick ROC); variants all / short_rt / long_rt / rt_matched; FA and SL references
jaw       jaw-onset aligned (dlc_helpers), variants jaw_pre (-100..0 ms) and jaw_centered (-50..50 ms); FA reference
Changes vs roc_utils_new: wh_vs_aud_pre_vs_post_learning (was whisker PRE vs auditory POST) = whisker minus the epoch's mean
auditory response, pre vs post; new whisker_hit_vs_fa / auditory_hit_vs_fa (stimulus-aligned); spontaneous licks = 051
bout-onset definition with the SL baseline (was 1-s-filtered piezo licks with a -1..-0.015 s baseline around the lick).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import roc_core as C

ACT, PRE, POST = 'active', 'passive_pre', 'passive_post'
STIMULUS = [   # name, (class 1, window 1), (class 2, window 2), needs passive
    ('whisker_passive_pre', (('W', PRE, None), 'pre'), (('W', PRE, None), 'post'), True),
    ('whisker_passive_post', (('W', POST, None), 'pre'), (('W', POST, None), 'post'), True),
    ('whisker_active', (('W', ACT, None), 'pre'), (('W', ACT, None), 'post'), False),
    ('whisker_pre_vs_post_learning', (('W', PRE, None), 'post'), (('W', POST, None), 'post'), True),
    ('auditory_passive_pre', (('A', PRE, None), 'pre'), (('A', PRE, None), 'post'), True),
    ('auditory_passive_post', (('A', POST, None), 'pre'), (('A', POST, None), 'post'), True),
    ('auditory_active', (('A', ACT, None), 'pre'), (('A', ACT, None), 'post'), False),
    ('auditory_pre_vs_post_learning', (('A', PRE, None), 'post'), (('A', POST, None), 'post'), True),
    ('wh_vs_aud_passive_pre', (('W', PRE, None), 'post'), (('A', PRE, None), 'post'), True),
    ('wh_vs_aud_passive_post', (('W', POST, None), 'post'), (('A', POST, None), 'post'), True),
    ('wh_vs_aud_active', (('W', ACT, None), 'post'), (('A', ACT, None), 'post'), False),
    ('choice', (('*', ACT, True), 'post'), (('*', ACT, False), 'post'), False),
    ('whisker_choice', (('W', ACT, True), 'post'), (('W', ACT, False), 'post'), False),
    ('auditory_choice', (('A', ACT, True), 'post'), (('A', ACT, False), 'post'), False),
    ('whisker_sensory', (('N', ACT, False), 'post'), (('W', ACT, False), 'post'), False),
    ('auditory_sensory', (('N', ACT, False), 'post'), (('A', ACT, False), 'post'), False),
    ('whisker_hit_vs_cr', (('N', ACT, False), 'post'), (('W', ACT, True), 'post'), False),
    ('auditory_hit_vs_cr', (('N', ACT, False), 'post'), (('A', ACT, True), 'post'), False),
    ('whisker_hit_vs_fa', (('N', ACT, True), 'post'), (('W', ACT, True), 'post'), False),
    ('auditory_hit_vs_fa', (('N', ACT, True), 'post'), (('A', ACT, True), 'post'), False),
]
STATE = [
    ('baseline_choice', ('*', ACT, True), ('*', ACT, False), False),
    ('baseline_whisker_choice', ('W', ACT, True), ('W', ACT, False), False),
    ('baseline_auditory_choice', ('A', ACT, True), ('A', ACT, False), False),
    ('baseline_pre_vs_post_learning', ('WA', PRE, None), ('WA', POST, None), True),
]
LICK = [('wh_vs_aud_hit_prelick', 'WH', 'AH'), ('whisker_hit_vs_fa_prelick', 'FA', 'WH'), ('auditory_hit_vs_fa_prelick', 'FA', 'AH'),
        ('whisker_hit_vs_sl_prelick', 'SL', 'WH'), ('auditory_hit_vs_sl_prelick', 'SL', 'AH')]
JAW = [('wh_vs_aud_hit_jaw', 'WH', 'AH'), ('whisker_hit_vs_fa_jaw', 'FA', 'WH'), ('auditory_hit_vs_fa_jaw', 'FA', 'AH')]
LICK_CLASS = {'WH': ('W', ACT, True), 'AH': ('A', ACT, True), 'FA': ('N', ACT, True)}


def mask(T, cls):
    mod, ctx, lick = cls
    m = (T.ctx == ctx).to_numpy().copy()
    if mod == 'WA':
        m = m & T['mod'].isin(['W', 'A']).to_numpy()
    elif mod != '*':
        m = m & (T['mod'] == mod).to_numpy()
    if lick is not None:
        m = m & (T['lick'] == lick).to_numpy()
    return m


def trial_rates(c, align, win, corrected=True):
    """(U, n_trials) rates of every trial in window `win` around `align` (stim / lick / jaw), cached"""
    key = f'{align}_{win}' + ('' if corrected else '_raw')
    if key in c['cache']:
        return c['cache'][key]
    T = c['T']
    st = T.start_time.to_numpy()
    anchor = {'stim': st, 'lick': T.first_lick_time.to_numpy(),
              'jaw': (c['jaw'].to_numpy() if c['jaw'] is not None else np.full(len(T), np.nan))}[align]
    dead = np.where(T['mod'].to_numpy() == 'W', st, np.nan)
    ok = np.isfinite(anchor)
    R = np.full((len(c['spikes']), len(T)), np.nan)
    if ok.any():
        raw = C.window_rates(c['spikes'], anchor[ok], C.WIN[win], dead[ok])
        if corrected:
            if 'base_raw' not in c['cache']:
                c['cache']['base_raw'] = C.window_rates(c['spikes'], st, C.WIN['base'], dead)
            raw = raw - c['cache']['base_raw'][:, ok]
        R[:, ok] = raw
    c['cache'][key] = R
    return R


def sl_rates(c, win, corrected=True):
    key = f'sl_{win}' + ('' if corrected else '_raw')
    if key not in c['cache']:
        sl = c['sl']
        R = C.window_rates(c['spikes'], sl, C.WIN[win]) if len(sl) else np.zeros((len(c['spikes']), 0))
        if corrected and len(sl):
            R = R - C.window_rates(c['spikes'], sl, C.WIN['sl_base'])
        c['cache'][key] = R
    return c['cache'][key]


def _test(c, name, family, variant, X1, X2, n_min, valid=None):
    n1, n2 = X1.shape[1], X2.shape[1]
    U = len(c['units'])
    if min(n1, n2) < n_min:
        nan = np.full(U, np.nan)
        return C.result_rows(c['units'], name, family, variant, nan, nan, nan, n1, n2)
    auc, pp, pn = C.roc_test(X1, X2, c['rng'], c['n_perm'])
    return C.result_rows(c['units'], name, family, variant, auc, pp, pn, n1, n2, valid)


def family_stimulus(c):
    T, out = c['T'], []
    for name, (c1, w1), (c2, w2), passive in STIMULUS:
        if passive and not c['has_passive']:
            continue
        X1 = trial_rates(c, 'stim', w1)[:, mask(T, c1)]
        X2 = trial_rates(c, 'stim', w2)[:, mask(T, c2)]
        out.append(_test(c, name, 'stimulus', 'all', X1, X2, C.N_MIN_STIM))
    if c['has_passive']:                                              # change of the whisker - auditory difference
        P = trial_rates(c, 'stim', 'post')
        a_pre, a_post = P[:, mask(T, ('A', PRE, None))], P[:, mask(T, ('A', POST, None))]
        X1 = P[:, mask(T, ('W', PRE, None))] - (a_pre.mean(1, keepdims=True) if a_pre.shape[1] else np.nan)
        X2 = P[:, mask(T, ('W', POST, None))] - (a_post.mean(1, keepdims=True) if a_post.shape[1] else np.nan)
        out.append(_test(c, 'wh_vs_aud_pre_vs_post_learning', 'stimulus', 'all', X1, X2, C.N_MIN_STIM))
    return pd.concat(out, ignore_index=True)


def family_state(c):
    T, out = c['T'], []
    B = trial_rates(c, 'stim', 'base', corrected=False)
    for name, c1, c2, passive in STATE:
        if passive and not c['has_passive']:
            continue
        out.append(_test(c, name, 'state', 'all', B[:, mask(T, c1)], B[:, mask(T, c2)], C.N_MIN_STIM))
    return pd.concat(out, ignore_index=True)


def family_spont(c):
    T, out = c['T'], []
    post = trial_rates(c, 'stim', 'post')
    s_pre, s_post = sl_rates(c, 'spont_pre'), sl_rates(c, 'spont_post')
    out.append(_test(c, 'spontaneous_licks', 'spont', 'all', s_pre, s_post, C.N_MIN_STIM))
    out.append(_test(c, 'spontaneous_licks_vs_cr', 'spont', 'all', post[:, mask(T, ('N', ACT, False))], s_post, C.N_MIN_STIM))
    out.append(_test(c, 'whisker_hit_vs_spontaneous', 'spont', 'all', s_post, post[:, mask(T, ('W', ACT, True))], C.N_MIN_STIM))
    out.append(_test(c, 'auditory_hit_vs_spontaneous', 'spont', 'all', s_post, post[:, mask(T, ('A', ACT, True))], C.N_MIN_STIM))
    return pd.concat(out, ignore_index=True)


def _rt_subset(idx, lab, rt, variant, rng):
    if variant == 'short_rt':
        return idx[rt[idx] < C.RT_SPLIT]
    if variant == 'long_rt':
        return idx[rt[idx] >= C.RT_SPLIT]
    if variant == 'rt_matched':
        bins = np.floor(rt[idx] / C.RT_BIN).astype(int)
        keep = []
        for b in np.unique(bins):
            mem = [idx[(bins == b) & (lab[idx] == k)] for k in np.unique(lab[idx])]
            n = min(len(m) for m in mem) if len(mem) == 2 else 0
            if n:
                keep += [rng.choice(m, n, replace=False) for m in mem]
        return np.sort(np.concatenate(keep)) if keep else np.array([], int)
    return idx


def _paired_family(c, family, specs, align, windows, variants):
    """lick / jaw families: classes WH / AH / FA (+ SL for lick); min-FR on raw rates over the analysed events"""
    T, out = c['T'], []
    lab = np.full(len(T), '', object)
    for k, cls in LICK_CLASS.items():
        lab[mask(T, cls)] = k
    rt = T.rt.to_numpy()
    for win in windows:
        X, Xraw = trial_rates(c, align, win), trial_rates(c, align, win, corrected=False)
        has = np.isfinite(X[0]) if X.shape[0] else np.zeros(len(T), bool)
        for name, k1, k2 in specs:
            for variant in (['all'] if 'SL' in (k1, k2) else variants):
                vname = variant if len(windows) == 1 else f'{win}' + ('' if variant == 'all' else f'_{variant}')
                if 'SL' in (k1, k2):
                    other = k2 if k1 == 'SL' else k1
                    i2 = np.where((lab == other) & has)[0]
                    S, Sraw = sl_rates(c, win), sl_rates(c, win, corrected=False)
                    X1, X2 = S, X[:, i2]
                    raw = np.concatenate([Sraw, Xraw[:, i2]], 1)
                else:
                    idx = np.where(np.isin(lab, [k1, k2]) & has)[0]
                    idx = _rt_subset(idx, lab, rt, variant, c['rng'])
                    X1, X2 = X[:, idx[lab[idx] == k1]], X[:, idx[lab[idx] == k2]]
                    raw = Xraw[:, idx]
                valid = np.nanmean(raw, 1) >= C.MIN_FR_LICK if raw.shape[1] else np.zeros(len(c['units']), bool)
                out.append(_test(c, name, family, vname, X1, X2, C.N_MIN_LICK, valid))
    return pd.concat(out, ignore_index=True)


def family_lick(c):
    return _paired_family(c, 'lick', LICK, 'lick', ['prelick'], ['all', 'short_rt', 'long_rt', 'rt_matched'])


def family_jaw(c):
    if c['jaw'] is None:
        print('[roc_types] jaw family skipped: no usable side-camera DLC')
        return None
    return _paired_family(c, 'jaw', JAW, 'jaw', ['jaw_pre', 'jaw_centered'], ['all'])


FAMILIES = {'stimulus': family_stimulus, 'state': family_state, 'spont': family_spont, 'lick': family_lick, 'jaw': family_jaw}


def run_family(name, c):
    return FAMILIES[name](c)
