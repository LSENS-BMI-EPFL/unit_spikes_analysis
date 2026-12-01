#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/decision/roc_decision.py
@time: 2026-11-30

Sensory, lick-predictive and gated neurons with the ROC of roc_core.py (same trial selection, jaw onsets, spontaneous
licks, rates, per-trial baseline, AUROC + label permutations). Windows and definitions reviewed with Axel Bisi 2026-11-30.
Replaces the decision / gated labels of roc_utils_new.compute_neuron_labels (choice 5-35 ms after the stimulus;
hit_vs_spontaneous compared 5-35 ms after the stimulus with 0-200 ms after a lick; no sign check).

Scheme: the four active trial types are stimulus (yes / no) x lick (yes / no): W hit, W miss, FA, CR.
  sensory           stimulus effect without a lick: W miss vs CR significant (5-35 ms after the stimulus)
  lick_predictive   lick predicted whatever the stimulus: W hit vs W miss AND FA vs CR, both in [jaw - 50, jaw], same
                    sign. Before the movement this cannot be told apart from motor preparation (it is the lab paper's
                    'motor' signal), hence not called 'decision'.
  gated             responds only when stimulus and lick occur together (lab definition): W hit vs W miss AND W hit vs FA
                    significant, W miss vs CR (5-35 ms) and FA vs CR ([jaw - 50, jaw]) not significant.
                    gated_same_sign: hit differs from miss and from FA in the same direction.
  lab replication   (lab paper; 'spontaneous lick trials' = no-stimulus lick trials = FA, as in our pre-lick analyses)
                    lab_decision = W hit vs W miss significant in any of four 50 ms windows 0-200 ms after the
                    stimulus (lab_hit_vs_miss_000 .. _150; uncorrected, user 2026-11-30) AND W hit vs FA in
                    [jaw - 200, jaw];
                    lab_gated = lab_decision AND NOT W miss vs CR 0-200 ms AND NOT FA vs CR in [jaw - 200, jaw] or
                    [jaw, jaw + 200] (one window each, no time bins).
  also reported     choice_{whisker, auditory, nostim} (jaw windows), lick_predictive_lick ([lick - 100, lick]: mostly
                    after the jaw onset, a movement-period reference), early_choice (W hit vs miss 5-35 ms),
                    baseline_* (pre-trial state, raw), spontaneous-lick tests (bout onsets outside trials, jaw-aligned).

Anchors (s from the trial start)
  lick trials       W hit / A hit / FA with 0 < jaw onset <= first lick (offset-corrected); all such trials, no cap
  no-lick trials    W miss / A miss / CR get a pseudo (jaw, lick) pair drawn from the same session's lick trials of the
                    same stimulus (seeded by session); jaw twitches on no-lick trials are ignored
  spontaneous licks roc_core bout onsets; jaw onset = dlc_helpers.jaw_onset_times on pseudo-trials starting SL_PRE before
                    the lick (onset kept if within [lick - SL_PRE, lick])
Rates minus the trial's own baseline rate (roc_core WIN['base'], -1 s..-15 ms before the trial start; spontaneous licks:
  roc_core WIN['sl_base'], -1..-0.5 s before the lick). Whisker dead zone (-10..+5 ms around W onsets) removed as in
  roc_core.window_rates.
Tests (class 1, class 2): positive selectivity = class 2 higher (lick / stimulus / hit side)
Statistic: roc_core.roc_test (AUC, N_PERM label permutations); two-sided p = 2 min(p_pos, p_neg) < ALPHA. >= N_MIN trials
  per class; mean raw rate over the analysed trials >= roc_core.MIN_FR_LICK, else NaN.
Null (chance label fractions): per session, non-wrapping linear shifts of the class labels of every trial test against
  the time-ordered rates (lags 10-50 % of the test's trials, rates[:-k] vs labels[k:]); labels recomputed per shift; good +
  MUA units (bc_label) only.
Output per session (run_roc location): combined_results_ks4/<mouse>/whisker_<day>/roc_analysis/
  <mouse>_roc_decision.csv (one row per unit and test, roc_core columns), <mouse>_roc_decision_labels.csv (one row per
  unit), <mouse>_roc_decision_null.csv (shift, label, n_testable, n_label), <mouse>_roc_decision_run.json
Summary (--summary): pooled and per-session label fractions vs the shift null, good + MUA units ->
  combined_results_ks4/roc_decision/roc_decision_summary_<stage>.csv
Run (haas): cd ~/code/unit_spikes_analysis; PYTHONPATH=/mnt/lsens-analysis/Axel_Bisi/Github/ephys_utilities:$HOME/code/NWB_reader \
  .venv/bin/python /mnt/lsens-analysis/Axel_Bisi/unit_spikes_analysis/roc_analysis/decision/roc_decision.py --stage learning --n-proc 20
  then the same with --summary.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time
import traceback
import zlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                       # decision/ + roc_analysis/ (roc_core, run_roc)
import roc_core as C                                                  # noqa: E402

WIN = {'jaw': (-0.050, 0.0), 'lick': (-0.100, 0.0), 'early': C.WIN['post'],
       **{f'lab_hm{k:03d}': (k / 1000, k / 1000 + 0.050) for k in (0, 50, 100, 150)}, 'lab_stim': (0.0, 0.200), 'lab_pre': (-0.200, 0.0), 'lab_post': (0.0, 0.200)}
LAB_HM = (0, 50, 100, 150)              # lab hit vs miss: four 50 ms windows 0-200 ms after the stimulus
SL_PRE = 0.400                         # SL jaw onset searched in [lick - SL_PRE, lick]
N_MIN = 5                              # trials per class
ALPHA = C.ALPHA
N_SHIFTS, SHIFT_FRAC, N_PERM_NULL = 20, (0.10, 0.50), 200
QC_LABELS = ('good', 'mua')
SUBSET = os.environ.get('ROC_DEC_SUBSET', '')   # 'odd' / 'even': only that half of the active trials (cross-validation)
TAG = f'_{SUBSET}' if SUBSET else ''
KEYS = ['mouse_id', 'session_id', 'electrode_group', 'cluster_id', 'neuron_id']
MODS = {'W': 'whisker', 'A': 'auditory', 'N': 'nostim'}
AUD_TESTS = ('auditory_hit_vs_fa_jaw', 'auditory_hit_vs_cr_jaw')    # use their own generator (see run_session)
LABELS = ['gated_whisker', 'gated_auditory', 'gated_auditory_strict', 'sensory', 'choice_whisker', 'choice_auditory', 'choice_nostim', 'early_choice', 'lick_predictive',
          'lick_predictive_lick', 'gated', 'gated_same_sign', 'lab_decision', 'lab_gated']


# ------------------------------------------------------------------ cross-validation halves
def keep_half(T, half):
    """active trials alternately assigned (1st, 3rd, ... = 'odd'; 2nd, 4th, ... = 'even', in time order); the other half
    becomes 'excluded'. The A1 trim only removes the tail, so the parity of the remaining trials is unchanged."""
    T = T.copy()
    a = np.flatnonzero((T.ctx == 'active').to_numpy())
    drop = a[1::2] if half == 'odd' else a[0::2]
    T.iloc[drop, T.columns.get_loc('ctx')] = 'excluded'
    return T


# ------------------------------------------------------------------ anchors
def trial_anchors(T, jaw, rng):
    """(jaw, lick) anchors in s from the trial start per active trial; NaN = not analysed"""
    act = (T.ctx == 'active').to_numpy()
    mod, lick, rt = T['mod'].to_numpy(), T['lick'].to_numpy(), T['rt'].to_numpy(float)
    aj, al = np.full(len(T), np.nan), np.full(len(T), np.nan)
    for m in MODS:
        ok = act & (mod == m) & lick & (jaw > 0) & (jaw <= rt)
        aj[ok], al[ok] = jaw[ok], rt[ok]
        src = np.flatnonzero(ok)
        nl = np.flatnonzero(act & (mod == m) & ~lick)
        if len(src) and len(nl):
            k = rng.choice(src, len(nl))
            aj[nl], al[nl] = jaw[k], rt[k]
    return aj, al


def sl_jaw_onsets(nwb_path, sl):
    """jaw onset (absolute) per spontaneous lick, NaN if none in [lick - SL_PRE, lick]; None if no side DLC"""
    if not len(sl):
        return np.array([])
    import ephys_utilities.helpers.dlc_helpers as DH
    pseudo = pd.DataFrame({'start_time': sl - SL_PRE, 'response_window_start_time': sl - SL_PRE, 'lick_time': sl})
    j = DH.jaw_onset_times(str(nwb_path), pseudo)
    if j is None:
        return None
    on = sl - SL_PRE + j['jaw_dlc_onset'].to_numpy(float)
    return np.where(np.isfinite(on) & (on >= sl - SL_PRE) & (on <= sl), on, np.nan)


# ------------------------------------------------------------------ statistic
def two_sided(X1, X2, rng, n_perm):
    auc, pp, pn = C.roc_test(X1, X2, rng, n_perm)
    return auc, np.minimum(1.0, 2 * np.minimum(pp, pn))


def run_test(units, name, X1, X2, raw, rng, n_perm):
    """roc_core result rows (two-sided p) + (sig, sign) for the labels"""
    n1, n2 = X1.shape[1], X2.shape[1]
    nan = np.full(len(units), np.nan)
    if min(n1, n2) < N_MIN:
        return C.result_rows(units, name, 'decision', 'all', nan, nan, nan, n1, n2), (np.zeros(len(units), bool), nan)
    valid = np.nanmean(raw, 1) >= C.MIN_FR_LICK
    auc, p2 = two_sided(X1, X2, rng, n_perm)
    rows = C.result_rows(units, name, 'decision', 'all', auc, p2, p2, n1, n2, valid)
    return rows, (rows.significant.to_numpy(bool), np.sign(np.where(valid, 2 * auc - 1, np.nan)))


def make_labels(S):
    """S[test] = (sig, sign) -> dict of bool arrays"""
    sig = {k: v[0] for k, v in S.items()}
    sgn = {k: v[1] for k, v in S.items()}
    tested = {k: np.isfinite(v[1]) for k, v in S.items()}
    ns = lambda k: tested[k] & ~sig[k]                                 # tested and not significant
    L = {'sensory': sig['whisker_sensory']}
    L.update({f'choice_{MODS[m]}': sig[f'{MODS[m]}_choice_jaw'] for m in MODS})
    L['early_choice'] = sig['whisker_choice_early']
    L['lick_predictive'] = L['choice_whisker'] & L['choice_nostim'] & \
        (sgn['whisker_choice_jaw'] == sgn['nostim_choice_jaw'])
    L['lick_predictive_lick'] = sig['whisker_choice_lick'] & sig['nostim_choice_lick'] & \
        (sgn['whisker_choice_lick'] == sgn['nostim_choice_lick'])
    L['gated'] = sig['whisker_choice_jaw'] & sig['whisker_hit_vs_fa_jaw'] & ns('whisker_sensory') & \
        ns('nostim_choice_jaw')
    L['gated_same_sign'] = L['gated'] & (sgn['whisker_choice_jaw'] == sgn['whisker_hit_vs_fa_jaw'])
    L['gated_whisker'] = L['gated']
    # auditory gated (selected without whisker trials): A hit vs FA and A hit vs CR (CR at pseudo onsets drawn from A
    # hits) significant, FA vs CR n.s.; strict: no auditory response in the passive pre-learning trials either
    L['gated_auditory'] = sig['auditory_hit_vs_fa_jaw'] & sig['auditory_hit_vs_cr_jaw'] & ns('nostim_choice_jaw')
    L['gated_auditory_strict'] = L['gated_auditory'] & ns('auditory_sensory_passive')
    L['lab_decision'] = np.any([sig[f'lab_hit_vs_miss_{k:03d}'] for k in LAB_HM], 0) & sig['lab_hit_vs_fa']
    L['lab_gated'] = L['lab_decision'] & ns('lab_sensory') & ns('lab_motor_pre') & ns('lab_motor_post')
    return L


# ------------------------------------------------------------------ session
def run_session(nwb_path, out_dir, n_perm=C.N_PERM, null=True):
    t_start = time.time()
    S = C.load_session(nwb_path)
    T = C.select_trials(S['trials'])
    if SUBSET:
        T = keep_half(T, SUBSET)
    units, spikes = S['units'], S['spikes']
    rng = np.random.default_rng(zlib.crc32(S['session_id'].encode()))
    jaw_abs = C.jaw_onsets(S['path'], T)
    if jaw_abs is None:
        raise RuntimeError('no usable side-camera DLC: decision tests need jaw onsets')
    st = T.start_time.to_numpy()
    aj, al = trial_anchors(T, jaw_abs.to_numpy(float) - st, rng)
    act, mod, lick = (T.ctx == 'active').to_numpy(), T['mod'].to_numpy(), T['lick'].to_numpy()
    dead = np.where(mod == 'W', st, np.nan)
    B = C.window_rates(spikes, st, C.WIN['base'], dead)                # raw pre-trial baseline (U, n_trials)
    anchor = {'stim': st, 'jaw': st + aj, 'lick': st + al}
    # CR pseudo onsets drawn from the session's A hits (separate generator: the other draws are unchanged)
    rng_a = np.random.default_rng(zlib.crc32(S['session_id'].encode()) + 2)
    ajA = aj.copy()
    src = np.flatnonzero(act & (mod == 'A') & lick & np.isfinite(aj))
    crs = np.flatnonzero(act & (mod == 'N') & ~lick)
    ajA[crs] = aj[rng_a.choice(src, len(crs))] if len(src) and len(crs) else np.nan
    anchor['jawA'] = st + ajA
    cls = {'hit': act & (mod == 'W') & lick, 'miss': act & (mod == 'W') & ~lick,
           'fa': act & (mod == 'N') & lick, 'cr': act & (mod == 'N') & ~lick,
           'ahit': act & (mod == 'A') & lick, 'amiss': act & (mod == 'A') & ~lick}
    rows, SG, shiftable = [], {}, {}

    def add(name, X1, X2, raw, shift=None, gen=None):
        r, sg = run_test(units, name, X1, X2, raw, rng if gen is None else gen, n_perm)
        rows.append(r)
        SG[name] = sg
        if shift is not None:
            shiftable[name] = shift

    def trial_test(name, c1, c2, align, win, baseline=True, gen=None):
        """class c1 vs c2 trials (time-ordered), window win around anchor[align]; labels shiftable"""
        a = anchor[align]
        m1, m2 = cls[c1] & np.isfinite(a), cls[c2] & np.isfinite(a)
        idx = np.flatnonzero(m1 | m2)
        if win == 'base':
            raw = B[:, idx]
            X = raw
        else:
            raw = C.window_rates(spikes, a[idx], WIN[win], dead[idx])
            X = raw - B[:, idx] if baseline else raw
        lab = m2[idx]
        add(name, X[:, ~lab], X[:, lab], raw, (X, lab), gen=gen)

    # main scheme ([jaw - 50, jaw]; lick variant [lick - 100, lick])
    for kind in ('jaw', 'lick'):
        trial_test(f'whisker_choice_{kind}', 'miss', 'hit', kind, kind)
        trial_test(f'auditory_choice_{kind}', 'amiss', 'ahit', kind, kind)
        trial_test(f'nostim_choice_{kind}', 'cr', 'fa', kind, kind)
    trial_test('whisker_hit_vs_fa_jaw', 'fa', 'hit', 'jaw', 'jaw')
    trial_test('whisker_sensory', 'cr', 'miss', 'stim', 'early')
    trial_test('whisker_choice_early', 'miss', 'hit', 'stim', 'early')
    for c1, c2, mn in (('miss', 'hit', 'whisker'), ('amiss', 'ahit', 'auditory'), ('cr', 'fa', 'nostim')):
        trial_test(f'baseline_{mn}_choice', c1, c2, 'stim', 'base')
    # lab replication (single 200 ms windows)
    for k in LAB_HM:
        trial_test(f'lab_hit_vs_miss_{k:03d}', 'miss', 'hit', 'stim', f'lab_hm{k:03d}')
    trial_test('lab_hit_vs_fa', 'fa', 'hit', 'jaw', 'lab_pre')
    trial_test('lab_sensory', 'cr', 'miss', 'stim', 'lab_stim')
    trial_test('lab_motor_pre', 'cr', 'fa', 'jaw', 'lab_pre')
    trial_test('lab_motor_post', 'cr', 'fa', 'jaw', 'lab_post')

    # spontaneous licks (bout onsets outside trials; reported, not in the labels)
    sl = C.spontaneous_licks(S['licks'], S['trials'], T)
    slj = sl_jaw_onsets(S['path'], sl)
    slj = slj if slj is not None else np.full(len(sl), np.nan)
    ok = np.isfinite(slj)
    empty = np.zeros((len(spikes), 0))
    sb = C.window_rates(spikes, sl[ok], C.WIN['sl_base']) if ok.any() else empty
    sw = C.window_rates(spikes, slj[ok], WIN['jaw']) if ok.any() else empty
    h = np.flatnonzero(cls['hit'] & np.isfinite(anchor['jaw']))
    hr = C.window_rates(spikes, anchor['jaw'][h], WIN['jaw'], dead[h])
    add('whisker_hit_vs_sl_jaw', sw - sb, hr - B[:, h], np.concatenate([sw, hr], 1))
    add('spontaneous_lick_jaw', sb, sw, np.concatenate([sb, sw], 1))
    # auditory-gated tests (added 2026-11-30): last, with their own generator rng_a, so every earlier test keeps its
    # permutation draws (labels of the earlier tests reproduce the pre-auditory version exactly)
    trial_test('auditory_hit_vs_fa_jaw', 'fa', 'ahit', 'jaw', 'jaw', gen=rng_a)
    trial_test('auditory_hit_vs_cr_jaw', 'cr', 'ahit', 'jawA', 'jaw', gen=rng_a)
    pa = np.flatnonzero((T.ctx == 'passive_pre').to_numpy() & (mod == 'A'))     # auditory without licking
    rpre = C.window_rates(spikes, st[pa], C.WIN['pre']) if len(pa) else np.zeros((len(spikes), 0))
    rpost = C.window_rates(spikes, st[pa], WIN['early']) if len(pa) else np.zeros((len(spikes), 0))
    add('auditory_sensory_passive', rpre, rpost, np.concatenate([rpre, rpost], 1), gen=rng_a)

    res = pd.concat(rows, ignore_index=True)
    L = make_labels(SG)
    testable = np.isfinite(SG['whisker_choice_jaw'][1]) & np.isfinite(SG['nostim_choice_jaw'][1]) & \
        np.isfinite(SG['whisker_hit_vs_fa_jaw'][1])
    lab_df = units[[k for k in KEYS if k in units] + [c for c in ('bc_label', 'ccf_atlas_parent_acronym') if c in units]]
    lab_df = lab_df.assign(**L, lick_predictive_sign=np.where(L['lick_predictive'], SG['whisker_choice_jaw'][1], 0),
                           gated_sign=np.where(L['gated'], SG['whisker_choice_jaw'][1], 0),
                           gated_auditory_sign=np.where(L['gated_auditory'], SG['auditory_hit_vs_fa_jaw'][1], 0),
                           testable=testable)

    # linear-shift null of the class labels (every trial test)
    qc = units['bc_label'].isin(QC_LABELS).to_numpy() if 'bc_label' in units else np.ones(len(units), bool)
    nrows = []
    if null:
        miss = (np.zeros(len(units), bool), np.full(len(units), np.nan))
        for j, f in enumerate(np.linspace(*SHIFT_FRAC, N_SHIFTS)):
            SN = dict(SG)
            for name, (X, lab) in shiftable.items():
                n = len(lab)
                k = max(1, int(round(f * n)))
                Xs, ls = X[:, :n - k], lab[k:]
                if n - k < 2 * N_MIN or min(ls.sum(), (~ls).sum()) < N_MIN:
                    SN[name] = miss
                    continue
                auc, p2 = two_sided(Xs[:, ~ls], Xs[:, ls], rng_a if name in AUD_TESTS else rng, N_PERM_NULL)
                valid = np.isfinite(SG[name][1])
                SN[name] = ((p2 < ALPHA) & valid, np.sign(np.where(valid, 2 * auc - 1, np.nan)))
            LN = make_labels(SN)
            tn = testable & qc
            for lb in LABELS:
                nrows.append(dict(session_id=S['session_id'], shift=j, lag_fraction=round(f, 3), label=lb,
                                  n_testable=int(tn.sum()), n_label=int((LN[lb] & tn).sum())))

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mid = S['mouse_id']
    for df, suf in ((res, 'decision'), (lab_df, 'decision_labels'), (pd.DataFrame(nrows), 'decision_null')):
        f = out_dir / f'{mid}_roc_{suf}{TAG}.csv'
        df.to_csv(str(f) + '.partial', index=False)
        os.replace(str(f) + '.partial', f)
    n_tr = {k: int((v & np.isfinite(aj)).sum()) for k, v in cls.items()}
    cfg = dict(session_id=S['session_id'], nwb=str(S['path']), created=time.strftime('%Y-%m-%d %H:%M'),
               code='roc_decision.py', trim=C.TRIM, windows=WIN, base_window=C.WIN['base'], sl_base=C.WIN['sl_base'],
               sl_pre=SL_PRE, n_min=N_MIN, alpha_two_sided=ALPHA, n_perm=n_perm, null=null, n_shifts=N_SHIFTS,
               shift_frac=SHIFT_FRAC, n_perm_null=N_PERM_NULL, n_trials_anchored=n_tr,
               n_spontaneous_licks=int(len(sl)), n_sl_jaw=int(ok.sum()), n_units=int(len(units)),
               n_testable=int(testable.sum()),
               fractions_testable_goodmua={lb: round(float(L[lb][testable & qc].mean()), 4) if (testable & qc).any()
                                           else None for lb in LABELS},
               seconds=round(time.time() - t_start, 1))
    cfg['subset'] = SUBSET or 'all'
    with open(out_dir / f'{mid}_roc_decision_run{TAG}.json', 'w') as fh:
        json.dump(cfg, fh, indent=1, default=str)
    return cfg


# ------------------------------------------------------------------ driver (as run_roc.py)
def job(args):
    nwb_path, day, force, null = args
    import run_roc as R
    od = R.out_dir(nwb_path, day)
    if not force and (od / f'{nwb_path.name[:5]}_roc_decision_run{TAG}.json').exists():
        return nwb_path.stem, 'exists'
    try:
        cfg = run_session(nwb_path, od, null=null)
        fr = cfg['fractions_testable_goodmua']
        return nwb_path.stem, f"ok {cfg['seconds']} s, lick_predictive {fr.get('lick_predictive')}, gated {fr.get('gated')}"
    except Exception:
        return nwb_path.stem, 'FAILED ' + traceback.format_exc()[-800:]


def summary(stage, files):
    lab = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    nul = pd.concat([pd.read_csv(f.replace('_labels.csv', '_null.csv')) for f in files
                     if os.path.exists(f.replace('_labels.csv', '_null.csv'))], ignore_index=True)
    keep = lab.testable.astype(bool)
    if 'bc_label' in lab:
        keep &= lab.bc_label.isin(QC_LABELS)
    lab = lab[keep]
    out = []
    for lb in LABELS:
        r = dict(label=lb, n_sessions=lab.session_id.nunique(), n_units=len(lab), fraction=lab[lb].mean(),
                 session_median=lab.groupby('session_id')[lb].mean().median())
        if len(nul):
            z = nul[nul.label == lb].groupby('shift')[['n_label', 'n_testable']].sum()
            fr = z.n_label / z.n_testable
            r.update(null_mean=fr.mean(), null_p95=fr.quantile(0.95))
        out.append(r)
    out = pd.DataFrame(out)
    od = pathlib.Path(os.environ.get('ROC_RESULTS', '/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4')) / 'roc_decision'
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / f'roc_decision_summary_{stage}.csv', index=False)
    pd.set_option('display.width', 200)
    print(out.round(4).to_string(index=False), flush=True)


def main():
    import run_roc as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--stage', choices=['learning', 'expert', 'all'], default='learning')
    ap.add_argument('--n-proc', type=int, default=10)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-null', action='store_true')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    paths = [R.NWB_DIR / f'{s}.nwb' for s in a.sessions] if a.sessions else \
        [pathlib.Path(p) for p in sorted(glob.glob(str(R.NWB_DIR / '[A-Z][A-Z][0-9][0-9][0-9]_[0-9]*_[0-9]*.nwb')))]
    todo = []
    for p in paths:
        beh, day = R.session_day(p)
        if beh != 'whisker':
            continue
        if a.stage == 'learning' and day != 0 or a.stage == 'expert' and day <= 0:
            continue
        todo.append((p, day, a.force, not a.no_null))
    if a.summary:
        files = [str(R.out_dir(p, d) / f'{p.name[:5]}_roc_decision_labels{TAG}.csv') for p, d, *_ in todo]
        summary(a.stage, [f for f in files if os.path.exists(f)])
        return
    print(f'[roc_decision] {len(todo)} sessions', flush=True)
    with mp.get_context('fork').Pool(a.n_proc) as pool:
        for sid, status in pool.imap_unordered(job, todo):
            print(f'[roc_decision] {sid}: {status}', flush=True)


if __name__ == '__main__':
    main()
