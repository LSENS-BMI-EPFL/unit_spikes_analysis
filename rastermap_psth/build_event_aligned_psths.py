"""
build_event_aligned_psths.py -- Per-neuron active-trial PSTHs aligned to the stimulus, the jaw-movement onset and the
first lick, for the neurons of a rastermap feature matrix (written 2026-11-28 for the area latency rastermap and the
MC11 alignment analysis; the feature matrix itself has no jaw-aligned conditions).

Inputs
  feature_matrix.npz (unit_ids, row order kept), the tables pickle the variant was built from (unit_table with
  spike_times, trial_table), per-mouse jaw-onset tables combined_results_ks4/<mouse>/dlc_jaw_onset_times.pkl
  (behaviour_analysis + ephys_utilities dlc_helpers, jaw_dlc_onset in s from start_time). NOTE:
  ephys_utilities load_helpers.load_jaw_onset_data strips "_ks4" from the path and reads the stale combined_results/
  tables, so the ks4 pkl is read here directly.
Trials
  ephys_utilities data_utils.select_active_trials (active context, perf 6 / early licks dropped, session-end cut,
  auditory warm-up removed). Lick time = start_time + (lick_time - response_window_start_time) (NWB lick offset fix).
  Jaw onset valid for a lick trial when 0 < onset <= lick time (pre-stimulus onsets are not stimulus-evoked, so those
  lick trials are dropped from every lick-trial condition, keeping the stimulus- and jaw-aligned panels on the same
  trials); a miss "has jaw movement" when 0 < onset <= JAW_MISS_MAX_S.
Conditions (name, trial set, alignment)
  stim : W hit, W miss, W miss jaw, W miss no jaw, A hit, FA (no-stimulus time)
  jaw  : W hit, W miss jaw, A hit, FA
  lick : W hit, A hit, FA
  reaction-time terciles (jaw latency, within session): W hit T1-T3 and A hit T1-T3, stim- and jaw-aligned
  --period passive (separate file): W pre, W post, A pre, A post, stimulus-aligned; trials from ephys_utilities
  keep_passive_data + get_passive_epochs (rule 'mid', lick trials dropped), units of passive-excluded mice / probes NaN
Binning (--stride-ms, --kernel)
  default box10 at 5 ms: 10 ms windows centred on a 5 ms grid (as the feature matrix); halfgauss<SD>: causal
  half-Gaussian (only spikes before t, SD in ms, truncated at 10 ms) on a finer grid. spks/s, averaged over trials. Whisker-stimulus-aligned
  conditions get the -10..+5 ms artefact Poisson replacement (rastermap_utils.spikes_around_events, whisker stimulus
  onsets only); jaw / lick alignments and auditory / no-stimulus trials are not touched.
  Windows: stim from -0.1 s, jaw and lick from -0.3 s, 0.5 s long (100 bins at 5 ms, as the feature matrix).
  Baseline per neuron and half = mean rate in -100..-10 ms before the stimulus over all selected active trials.
  Odd / even = alternate trials (in time) within each condition and session.
Output (next to the feature matrix)
  event_aligned_psths.npz: unit_ids, cond_names, cond_align, t_stim, t_jaw, t_lick (s), rate_odd / rate_even
  (neurons x conditions x 100, float32, spks/s, NaN when a condition has < MIN_TRIALS trials in that half), n_odd /
  n_even (trials), baseline_odd / baseline_even (spks/s), provenance (json string).
  event_aligned_trials.parquet: one row per selected trial (session_id, trial_id, start_time, category, jaw / lick
  latency, tercile, half).
Run (haas): cd ~/code/unit_spikes_analysis; PYTHONPATH=/mnt/lsens-analysis/Axel_Bisi/Github/ephys_utilities:. \
            .venv/bin/python rastermap_psth/build_event_aligned_psths.py --feature-matrix <npz> --tables <pkl>
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4")
WIN_LEN = 0.5                                             # s per alignment window
WINDOWS = {"stim": 0.1, "jaw": 0.3, "lick": 0.3}          # t_pre (s); t = -t_pre + stride * k, k < n_bins
BINNING = dict(stride=0.005, kernel="box10")              # default = the feature matrix's 10 ms windows, 5 ms grid
BASE_WIN = (-0.100, -0.010)
ARTIFACT_WIN = (-0.010, 0.005)
JAW_MISS_MAX_S = 0.4
MIN_TRIALS = 2
CONDS = ([("W hit", "stim"), ("W miss", "stim"), ("W miss jaw", "stim"), ("W miss no jaw", "stim"), ("A hit", "stim"),
          ("FA", "stim"),
          ("W hit", "jaw"), ("W miss jaw", "jaw"), ("A hit", "jaw"), ("FA", "jaw"),
          ("W hit", "lick"), ("A hit", "lick"), ("FA", "lick")]
         + [(f"{m} T{q}", a) for m in ("W hit", "A hit") for a in ("stim", "jaw") for q in (1, 2, 3)])
PASSIVE_CONDS = [("W pre", "stim"), ("W post", "stim"), ("A pre", "stim"), ("A post", "stim")]
_G = {}


def n_bins():
    return int(round(WIN_LEN / BINNING["stride"]))


def t_axis(align):
    return -WINDOWS[align] + BINNING["stride"] * np.arange(n_bins())


def kernel_weights(kernel, d):
    """lags (in fine bins of width d; lag j covers [t - (j+1) d, t - j d), j < 0 = after t) and weights (sum 1).
    box10       centred 10 ms boxcar [t - 5 ms, t + 5 ms)
    halfgauss<s> causal half-Gaussian, SD s ms, truncated at 10 ms (only spikes before t: no leakage before onsets)"""
    if kernel == "box10":
        h = int(round(0.005 / d))
        lags = np.arange(-h, h)
        return lags, np.full(len(lags), 1.0 / len(lags))
    if kernel.startswith("halfgauss"):
        sd = float(kernel[len("halfgauss"):]) / 1000
        lags = np.arange(int(round(0.010 / d)))
        w = np.exp(-((lags + 0.5) * d) ** 2 / (2 * sd ** 2))
        return lags, w / w.sum()
    raise ValueError(kernel)


# ------------------------------------------------------------------------------------------------------- trials
def _read_jaw(mouse):
    f = RES / mouse / "dlc_jaw_onset_times.pkl"
    if not f.exists():
        return None
    d = pd.read_pickle(f)
    return d[["session_id", "start_time", "jaw_dlc_onset"]].copy()


def load_passive_trials(trial_table, sessions):
    """passive pre / post whisker and auditory trials (ephys_utilities keep_passive_data + get_passive_epochs, rule
    'mid', lick trials dropped); same columns as load_trials, jaw / lick NaN"""
    from ephys_utilities.helpers.data_utils import keep_passive_data, get_passive_epochs
    tr = keep_passive_data(trial_table[trial_table.session_id.isin(sessions)])
    rows = []
    for sid, g in tr.groupby("session_id"):
        for ep, d in zip(("pre", "post"), get_passive_epochs(g)):
            d = d.copy()
            d["category"] = np.where(d.trial_type == "whisker_trial", f"W {ep}", f"A {ep}")
            rows.append(d)
    tr = pd.concat(rows, ignore_index=True)
    tr["jaw"], tr["lick"], tr["tercile"], tr["lick_trial_no_jaw"] = np.nan, np.nan, 0, False
    return tr.sort_values(["session_id", "start_time"]).reset_index(drop=True)


def load_trials(trial_table, sessions, n_proc=20):
    from ephys_utilities.helpers.data_utils import select_active_trials
    tr = trial_table[trial_table.session_id.isin(sessions)]
    tr = select_active_trials(tr).copy()
    mice = sorted(tr.mouse_id.astype(str).unique())
    with mp.get_context("fork").Pool(min(n_proc, len(mice))) as pool:
        jaw = [j for j in pool.map(_read_jaw, mice) if j is not None]
    jaw = pd.concat(jaw, ignore_index=True)
    key = lambda d: d.session_id.astype(str) + "_" + d.start_time.round(3).astype(str)
    jaw["key"] = key(jaw)
    tr["key"] = key(tr)
    tr = tr.merge(jaw.drop_duplicates("key")[["key", "jaw_dlc_onset"]], on="key", how="left")
    tr["jaw"] = tr.jaw_dlc_onset.astype(float)
    tr["lick"] = (tr.lick_time - tr.response_window_start_time).astype(float)
    lick = tr.lick_flag.astype(int) == 1
    jaw_ok = (tr.jaw > 0) & (tr.jaw <= tr.lick)
    tt = tr.trial_type
    cat = np.full(len(tr), "", dtype=object)
    cat[(tt == "whisker_trial") & lick & jaw_ok] = "W hit"
    cat[(tt == "auditory_trial") & lick & jaw_ok] = "A hit"
    cat[(tt == "no_stim_trial") & lick & jaw_ok] = "FA"
    miss = (tt == "whisker_trial") & ~lick
    mj = miss & (tr.jaw > 0) & (tr.jaw <= JAW_MISS_MAX_S)
    cat[mj] = "W miss jaw"
    cat[miss & ~mj] = "W miss no jaw"
    tr["category"] = cat
    tr["lick_trial_no_jaw"] = lick & ~jaw_ok                       # dropped from lick-trial conditions
    tr["tercile"] = 0
    for (sid, c), g in tr[tr.category.isin(["W hit", "A hit"])].groupby(["session_id", "category"]):
        if len(g) >= 3:
            tr.loc[g.index, "tercile"] = pd.qcut(g.jaw.rank(method="first"), 3, labels=False).astype(int) + 1
    tr = tr.sort_values(["session_id", "start_time"]).reset_index(drop=True)
    return tr


def condition_trials(g):
    """trial index sets per condition name (rows of g, one session)"""
    c = g.category
    s = {"W hit": c == "W hit", "W miss": c.isin(["W miss jaw", "W miss no jaw"]), "W miss jaw": c == "W miss jaw",
         "W miss no jaw": c == "W miss no jaw", "A hit": c == "A hit", "FA": c == "FA"}
    for k in ("W pre", "W post", "A pre", "A post"):
        s[k] = c == k
    for m in ("W hit", "A hit"):
        for q in (1, 2, 3):
            s[f"{m} T{q}"] = (c == m) & (g.tercile == q)
    return {k: np.flatnonzero(v.to_numpy()) for k, v in s.items()}


# ------------------------------------------------------------------------------------------------------- counting
def _summed_rate(st, events, align, whisker_stim, rng):
    """trial-summed 10 ms window counts on the 5 ms grid -> summed spks/s (divide by n trials for the mean)"""
    pre, d, nb = WINDOWS[align], BINNING["stride"], n_bins()
    lags, w = _G.get("kernel") or kernel_weights(BINNING["kernel"], d)
    lmax, lmin = int(lags.max()), int(lags.min())
    edges = -pre - (lmax + 1) * d + d * np.arange(nb + lmax - lmin + 1)     # fine bins of width d
    if whisker_stim:
        from rastermap_psth.rastermap_utils import spikes_around_events
        ras = spikes_around_events(st, events, -edges[0], edges[-1], is_whisker=True, artifact_win_s=ARTIFACT_WIN,
                                   rng=rng, align_col="start_time")
        fine = np.histogram(np.concatenate(ras) if len(ras) else np.empty(0), bins=edges)[0]
    else:
        idx = np.searchsorted(st, (events[:, None] + edges[None, :]).ravel()).reshape(len(events), -1)
        fine = np.diff(idx, axis=1).sum(0)
    out = np.zeros(nb)
    for lag, wj in zip(lags, w):                                   # rate(t_k) = sum_j w_j c[k + lmax - j] / d
        out += wj * fine[lmax - lag: lmax - lag + nb]
    return out / d


def _session(sid):
    g = _G["trials"][_G["trials"].session_id == sid].reset_index(drop=True)
    units = _G["units"][sid]
    conds = _G.get("conds", CONDS)
    C = len(conds)
    out = {h: np.full((len(units), C, n_bins()), np.nan, np.float32) for h in ("odd", "even")}
    n = {h: np.zeros(C, np.int16) for h in ("odd", "even")}
    base = {h: np.full(len(units), np.nan, np.float32) for h in ("odd", "even")}
    if g.empty:
        return sid, [u for u, _ in units], out, n, base
    sets = condition_trials(g)
    t0 = g.start_time.to_numpy()
    ev = {"stim": t0, "jaw": t0 + g.jaw.to_numpy(), "lick": t0 + g.lick.to_numpy()}
    is_w = (g.trial_type == "whisker_trial").to_numpy()
    usable = ~g.lick_trial_no_jaw.to_numpy()
    halves = {"odd": np.arange(len(g)) % 2 == 0, "even": np.arange(len(g)) % 2 == 1}
    rng = np.random.default_rng(zlib.crc32(sid.encode()))
    for i, (_, st) in enumerate(units):
        st = np.asarray(st, float)
        for h, hm in halves.items():
            b = t0[usable & hm]
            base[h][i] = (np.searchsorted(st, b + BASE_WIN[1]) - np.searchsorted(st, b + BASE_WIN[0])).sum() \
                / (len(b) * (BASE_WIN[1] - BASE_WIN[0])) if len(b) else np.nan
        for c, (name, align) in enumerate(conds):
            idx = sets[name]
            for h in ("odd", "even"):
                k = idx[np.arange(len(idx)) % 2 == (0 if h == "odd" else 1)]   # alternate trials of the condition
                n[h][c] = len(k)
                if len(k) < MIN_TRIALS:
                    continue
                whisk = align == "stim" and bool(is_w[k].all())
                out[h][i, c] = _summed_rate(st, ev[align][k], align, whisk, rng) / len(k)
    return sid, [u for u, _ in units], out, n, base


# ------------------------------------------------------------------------------------------------------- run
def prepare(feature_matrix, tables, period="active"):
    """load the tables once: unit ids (feature-matrix order), selected trials, spike times per session (in _G).
    period 'passive': passive trials, and units of keep_passive_data mice / probes only (others stay NaN)"""
    t_start = time.time()
    uid = np.load(feature_matrix, allow_pickle=True)["unit_ids"]
    print("loading tables", flush=True)
    tb = pickle.load(open(tables, "rb"))
    ut = tb["unit_table"].loc[list(uid)]
    if period == "passive":
        from ephys_utilities.helpers.data_utils import keep_passive_data
        ut = keep_passive_data(ut.assign(mouse_id=ut.mouse_id.astype(str)))
        trials = load_passive_trials(tb["trial_table"], ut.session_id.unique())
    else:
        trials = load_trials(tb["trial_table"], ut.session_id.unique())
    del tb
    print(f"{len(trials)} active trials, {trials.session_id.nunique()} sessions, "
          f"{time.time() - t_start:.0f}s; categories:\n{trials.category.value_counts().to_string()}", flush=True)
    _G["trials"] = trials
    _G["units"] = {sid: list(zip(g.index, g.spike_times)) for sid, g in ut.groupby("session_id")}
    return uid, trials


def compute(uid, stride_ms=5.0, kernel="box10", conds=None, n_proc=40):
    """PSTHs of every neuron for one binning (call after prepare); returns rates, trial counts, baselines per half"""
    BINNING.update(stride=stride_ms / 1000, kernel=kernel)
    _G["conds"] = conds or CONDS
    _G["kernel"] = kernel_weights(kernel, BINNING["stride"])
    pos = {u: i for i, u in enumerate(uid)}
    C = len(_G["conds"])
    R = {h: np.full((len(uid), C, n_bins()), np.nan, np.float32) for h in ("odd", "even")}
    N = {h: np.zeros((len(uid), C), np.int16) for h in ("odd", "even")}
    B = {h: np.full(len(uid), np.nan, np.float32) for h in ("odd", "even")}
    t_start = time.time()
    with mp.get_context("fork").Pool(n_proc) as pool:
        for j, (sid, us, out, n, base) in enumerate(pool.imap_unordered(_session, sorted(_G["units"]))):
            ii = np.array([pos[u] for u in us])
            for h in ("odd", "even"):
                R[h][ii], N[h][ii], B[h][ii] = out[h], n[h][None, :], base[h]
    print(f"{kernel} stride {stride_ms} ms: {time.time() - t_start:.0f}s", flush=True)
    return R, N, B


def build_event_aligned_psths(feature_matrix, tables, n_proc=40, stride_ms=5.0, kernel="box10", out_name=None,
                              period="active"):
    t_start = time.time()
    fm = Path(feature_matrix)
    uid, trials = prepare(fm, tables, period)
    conds = PASSIVE_CONDS if period == "passive" else CONDS
    R, N, B = compute(uid, stride_ms, kernel, conds, n_proc)
    prov = dict(feature_matrix=str(fm), tables=str(tables), jaw_source=str(RES / "<mouse>/dlc_jaw_onset_times.pkl"),
                stride_s=BINNING["stride"], kernel=BINNING["kernel"], n_bins=n_bins(), t_pre=WINDOWS,
                baseline_win_s=BASE_WIN, artifact_win_s=ARTIFACT_WIN, jaw_miss_max_s=JAW_MISS_MAX_S,
                min_trials=MIN_TRIALS, period=period, n_lick_trials_dropped_no_jaw=int(trials.lick_trial_no_jaw.sum()),
                built=time.strftime("%Y-%m-%d %H:%M"))
    out = fm.parent / (out_name or "event_aligned_psths.npz")
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, unit_ids=uid, cond_names=np.array([c[0] for c in conds]), cond_align=np.array([c[1] for c in conds]),
             t_stim=t_axis("stim"), t_jaw=t_axis("jaw"), t_lick=t_axis("lick"),
             rate_odd=R["odd"], rate_even=R["even"], n_odd=N["odd"], n_even=N["even"],
             baseline_odd=B["odd"], baseline_even=B["even"], provenance=json.dumps(prov))
    tmp.replace(out)
    if period == "passive":
        print(f"DONE {out} {time.time() - t_start:.0f}s", flush=True)
        return out
    trials["half"] = np.where(trials.groupby(["session_id", "category"]).cumcount() % 2 == 0, "odd", "even")
    trials[["session_id", "mouse_id", "trial_id", "start_time", "trial_type", "lick_flag", "category", "jaw", "lick",
            "tercile", "lick_trial_no_jaw", "half"]].to_parquet(fm.parent / "event_aligned_trials.parquet", index=False)
    print(f"DONE {out} {time.time() - t_start:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-matrix", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--n-proc", type=int, default=40)
    ap.add_argument("--stride-ms", type=float, default=5.0)
    ap.add_argument("--kernel", default="box10", help="box10 (centred 10 ms) or halfgauss<SD ms> (causal, <= 10 ms)")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--period", default="active", choices=("active", "passive"))
    a = ap.parse_args()
    build_event_aligned_psths(a.feature_matrix, a.tables, a.n_proc, a.stride_ms, a.kernel, a.out_name, a.period)
