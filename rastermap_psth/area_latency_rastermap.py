"""
area_latency_rastermap.py -- Area-level population PSTH matrices ordered by Rastermap, per trial type and cohort, with
stimulus-aligned and jaw-aligned matrices side by side; all pages in one PDF.

Rewritten 2026-11-27, restructured 2026-11-28 (jaw alignment, one PDF, per-area z-score, parallel fits; the July
version is in git history).

Inputs
  feature_matrix.npz of a build_feature_matrix run: unit_ids (row order), area_arr, area_group_arr, mouse_arr.
  Next to it, from build_event_aligned_psths.py (default 2026-11-28: causal half-Gaussian SD 5 ms, truncated at
  10 ms, 1 ms grid; spks/s minus the neuron's pre-stimulus baseline -100..-10 ms of the same half and period):
    --active-psths  (event_aligned_psths_hg5_1ms.npz): active conditions aligned to the stimulus and to the jaw onset;
                    same trials in the stimulus- and jaw-aligned panels of a page.
    --passive-psths (passive_psths_hg5_1ms.npz): W / A pre / post (keep_passive_data + get_passive_epochs).
  Whisker-stimulus artefact (-10..+5 ms) Poisson-replaced (whisker stimulus-aligned conditions only).
  Cohort per mouse from the reference sheet (ephys_utilities.helpers.reference_sheets).

Pages (trial types; panels side by side)
  W pre, W post, A pre, A post (stimulus), W miss (stimulus), W miss with jaw movement (stimulus | jaw), W hit
  (stimulus | jaw), A hit (stimulus | jaw), FA (no-stimulus time | jaw).

Values: deviation from baseline (baseline = 0)
  Area row = mean |delta spks/s| across the area's neurons (excited and suppressed neurons do not cancel), then
  re-referenced so the pre-stimulus mean of the page's stimulus-aligned panel is 0 (removes the |noise| offset; the
  jaw panel uses the same reference, so pre-movement ramps stay visible).
  raw  mean |delta spks/s|
  z    each area row divided by its own SD over all bins of the page (baseline stays 0): the shape of each area's
       dynamics, comparable across areas whatever their firing rates and neuron counts.

Areas: >= MIN_MICE mice with >= MIN_NEURONS_MOUSE neurons, in EACH cohort (same rows in combined, R+, R-).

Order (to show the sequence)
  Rastermap on the area rows (<= 50 rows: Rastermap sorts them directly) over a grid of locality x time-lag window.
  Sequence score = Spearman rho(area rank, area peak time), averaged over the page's panels (peak window: 0-100 ms
  passive, 0-200 ms active stimulus-aligned, whole window jaw-aligned). Parameters chosen per page and mode on the
  combined cohort's ODD trials; the order is fitted per cohort on odd trials and scored on EVEN trials (cross-
  validated); direction set so that rank increases with peak time. Reference: order by odd-trial peak time.
  All fits run in parallel (n_proc workers).

Output: <out_root>/area_latency_rastermap/<tag>/
  area_latency_rastermap.pdf (page 1 summary table; then raw pages, then z pages; per page row 1 = each cohort in its
  own order, row 2 = all cohorts in the combined order; circles = peak time; even trials shown),
  area_order.csv, summary.json.
Run (haas): cd ~/code/unit_spikes_analysis; PYTHONPATH=/mnt/lsens-analysis/Axel_Bisi/Github/ephys_utilities:. \
            .venv/bin/python rastermap_psth/area_latency_rastermap.py --feature-matrix <npz> --out-root <combined_results_ks4>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker: the fits run in a process pool (60 x 112 threads
                                            # oversubscribed haas, load 5000); must be set before numpy is imported

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MIN_MICE, MIN_NEURONS_MOUSE = 3, 5
ACTIVE_PSTHS, PASSIVE_PSTHS = "event_aligned_psths_hg5_1ms.npz", "passive_psths_hg5_1ms.npz"
PAGES = {
    "W pre": [("pas", "W pre")], "W post": [("pas", "W post")], "A pre": [("pas", "A pre")], "A post": [("pas", "A post")],
    "W miss": [("stim", "W miss")],
    "W miss, jaw twitch": [("stim", "W miss jaw"), ("jaw", "W miss jaw")],   # miss jaw onsets = twitches (peak 1.2x thr)
    "W hit": [("stim", "W hit"), ("jaw", "W hit")],
    "A hit": [("stim", "A hit"), ("jaw", "A hit")],
    "FA": [("stim", "FA"), ("jaw", "FA")],
}
PEAK_WIN_MS = {"pas": (0, 100), "stim": (0, 200), "jaw": (-1e9, 1e9)}
XLABEL = {"pas": "ms from stimulus", "stim": "ms from stimulus", "jaw": "ms from jaw onset"}
GRID_LOCALITY = (0.0, 0.25, 0.5, 0.75, 0.95, 1.0)
GRID_LAG_MS = (0, 25, 50, 125, 250)          # Rastermap time_lag_window in ms (converted to bins of the page)
COHORT_SETS = ("combined", "R+", "R-")
MODES = ("raw", "z")
_G = {}


# ------------------------------------------------------------------------------------------------------- data
def load_inputs(feature_matrix, active_psths=ACTIVE_PSTHS, passive_psths=PASSIVE_PSTHS):
    f = np.load(feature_matrix, allow_pickle=True)
    panels, prov = {}, {}                                     # (source, name) -> (t in ms, {half: neurons x bins})
    for period, fname in (("active", active_psths), ("passive", passive_psths)):
        e = np.load(Path(feature_matrix).parent / fname, allow_pickle=True)
        assert (e["unit_ids"] == f["unit_ids"]).all(), f"{fname} row order differs from the feature matrix"
        prov[period] = json.loads(str(e["provenance"]))
        for i, (name, al) in enumerate(zip(e["cond_names"], e["cond_align"])):
            if al in ("stim", "jaw"):
                src = "pas" if period == "passive" else str(al)
                panels[src, str(name)] = (e[f"t_{al}"] * 1000, {h: e[f"rate_{h}"][:, i] - e[f"baseline_{h}"][:, None]
                                                                for h in ("odd", "even")})
    return dict(panels=panels, area=f["area_arr"].astype(str), group=f["area_group_arr"].astype(str),
                mouse=f["mouse_arr"].astype(str), provenance=prov)


def cohort_per_neuron(mouse):
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference
    ref = load_mouse_reference()
    m2c = dict(zip(ref.mouse_id.astype(str), ref.cohort.astype(str)))
    return np.array([m2c.get(m, "nan") for m in mouse])


def valid_areas(area, mouse, cohort, min_mice=MIN_MICE, min_n=MIN_NEURONS_MOUSE):
    d = pd.DataFrame(dict(area=area, mouse=mouse, cohort=cohort))
    ok = None
    for c in ("R+", "R-"):
        nm = d[d.cohort == c].groupby(["area", "mouse"]).size()
        good = set((nm >= min_n).groupby(level=0).sum().loc[lambda s: s >= min_mice].index)
        ok = good if ok is None else ok & good
    return sorted(a for a in ok if a.lower() not in ("unknown", "nan", "root", "void"))


def page_matrices(d, page, areas, sel):
    """area x bins matrices of one page, per cohort set and half: mean |delta|, baseline re-referenced"""
    pan = PAGES[page]
    ts = [d["panels"][p][0] for p in pan]
    out = {}
    for h in ("odd", "even"):
        D = np.concatenate([d["panels"][p][1][h] for p in pan], axis=1)
        ok = np.isfinite(D).all(1)
        A = np.abs(np.nan_to_num(D))
        for k, s in sel.items():
            rows = np.full((len(areas), D.shape[1]), np.nan)
            for i, a in enumerate(areas):
                m = s & ok & (d["area"] == a)
                if m.any():
                    rows[i] = A[m].mean(0)
            ref = rows[:, :len(ts[0])][:, ts[0] < 0].mean(1, keepdims=True)    # stimulus-aligned pre-stimulus mean
            out[k, h] = rows - ref
    return out, ts


def apply_mode(M, mode):
    if mode == "raw":
        return M
    sd = np.nanstd(M, axis=1, keepdims=True)
    return M / np.where(sd > 0, sd, np.nan)


def peak_times(M, page, ts):
    pk, o = [], 0
    for (src, _), t in zip(PAGES[page], ts):
        lo, hi = PEAK_WIN_MS[src]
        w = (t >= lo) & (t <= hi)
        seg = np.nan_to_num(M[:, o:o + len(t)][:, w], nan=-np.inf)
        pk.append(t[w][np.argmax(seg, axis=1)])
        o += len(t)
    return np.stack(pk, 1)                                                   # areas x panels


# ------------------------------------------------------------------------------------------------------- order
def fit_order(M, locality, lag):
    from rastermap import Rastermap
    n = len(M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Rastermap(n_clusters=n, n_PCs=min(n - 1, M.shape[1] - 1, 64), locality=locality,
                         time_lag_window=lag, grid_upsample=0, verbose=False).fit(np.nan_to_num(M)).isort


def seq_score(isort, pk):
    rank = np.empty(len(isort), int)
    rank[isort] = np.arange(len(isort))
    r = [spearmanr(rank, pk[:, j], nan_policy="omit")[0] for j in range(pk.shape[1])]
    return float(np.nanmean(r)), rank


def _single_thread():
    """pool initializer: also limits threads when numpy was imported before this module (unit_spikes_analysis.py)"""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    try:
        import numba
        numba.set_num_threads(1)
    except Exception:
        pass


def _grid_task(task):
    mode, page, loc, lag = task
    try:
        s, _ = seq_score(fit_order(_G["M"][mode, page]["combined", "odd"], loc, int(round(lag / _G["dt"][page]))), _G["PK"][mode, page]["combined", "odd"])
    except Exception:
        s = np.nan
    return task, s


def _final_task(task):
    mode, page, k, loc, lag = task
    M, PK = _G["M"][mode, page], _G["PK"][mode, page]
    iso = fit_order(M[k, "odd"], loc, int(round(lag / _G["dt"][page])))
    if seq_score(iso, PK[k, "odd"])[0] < 0:
        iso = iso[::-1]
    rho, rank = seq_score(iso, PK[k, "even"])
    ref = np.argsort(np.nanmean(PK[k, "odd"], axis=1))
    return task, iso, rho, rank, seq_score(ref, PK[k, "even"])[0]


# ------------------------------------------------------------------------------------------------------- plot
def _draw_page(pdf, title, page, ts, areas, groups, mats, pks, orders, rhos, gcol, mode):
    import matplotlib.pyplot as plt
    pan = PAGES[page]
    na, nb = len(areas), [len(t) for t in ts]
    vmax = np.nanpercentile(np.abs(np.concatenate([mats[k] for k in COHORT_SETS])), 99)   # bwr symmetric about 0
    fig = plt.figure(figsize=(3.4 * len(COHORT_SETS) * (0.55 + 0.45 * len(pan)), 2 * (0.12 * na + 1.4)))
    outer = fig.add_gridspec(2, len(COHORT_SETS), wspace=0.35, hspace=0.32)
    unit = "mean |delta spks/s|" if mode == "raw" else "mean |delta| / area SD (z)"
    im = None
    for r, (row_lab, order_of) in enumerate((("own order", None), ("combined order", "combined"))):
        for j, k in enumerate(COHORT_SETS):
            inner = outer[r, j].subgridspec(1, len(pan), width_ratios=nb, wspace=0.06)
            iso = orders[order_of or k]
            o = 0
            for p, ((src, _), t) in enumerate(zip(pan, ts)):
                ax = fig.add_subplot(inner[0, p])
                dt = t[1] - t[0]
                im = ax.imshow(mats[k][iso][:, o:o + len(t)], aspect="auto", cmap="bwr", vmin=-vmax, vmax=vmax,
                               interpolation="none", extent=(t[0] - dt / 2, t[-1] + dt / 2, na - 0.5, -0.5))
                ax.axvline(0, color="k", lw=0.5, ls=":")
                ax.plot(pks[k][iso, p], np.arange(na), "o", ms=1.6, mfc="none", mec="k", mew=0.4)
                ticks = np.arange(np.ceil(t[0] / 100) * 100, t[-1] + 1, 100)
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{x:.0f}" for x in ticks], fontsize=5)
                ax.set_xlabel(XLABEL[src], fontsize=5.5, labelpad=1)
                ax.tick_params(length=2, pad=1)
                if p == 0:
                    ax.set_yticks(range(na))
                    ax.set_yticklabels([areas[i] for i in iso], fontsize=4.5)
                    for tl, i in zip(ax.get_yticklabels(), iso):
                        tl.set_color(gcol.get(groups[i], "0.3"))
                else:
                    ax.set_yticks([])
                if p == 0:
                    ttl = f"{k} ({row_lab})" + (f"\nCV rho(rank, peak time) = {rhos[k]:.2f}" if r == 0 else "")
                    ax.set_title(ttl, fontsize=7, loc="left")
                o += len(t)
    fig.colorbar(im, ax=fig.axes, shrink=0.35, pad=0.01, label=unit)
    fig.suptitle(title, fontsize=8)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _draw_summary(pdf, summary, n_areas, n_mice):
    import matplotlib.pyplot as plt
    rows = []
    for mode in MODES:
        for page in PAGES:
            s = summary[mode][page]
            rows.append([mode, page, s["locality"], s["time_lag_window"]]
                        + [f"{s[k]['cv_rho']:.2f} ({s[k]['peak_sort_cv_rho']:.2f})" for k in COHORT_SETS])
    fig, ax = plt.subplots(figsize=(9, 0.25 * len(rows) + 1.5))
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["mode", "trial type", "locality", "time lag"]
                  + [f"{k} CV rho (peak-sort ref.)" for k in COHORT_SETS], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(6.5)
    tb.scale(1, 1.2)
    ax.set_title(f"Area latency rastermap: {n_areas} areas, mice {n_mice}. Order fit on odd trials (Rastermap, "
                 f"parameters tuned on combined odd), scored on even trials:\nSpearman rho(area rank, peak time); in "
                 f"brackets the reference order by odd-trial peak time", fontsize=7)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- run
def default_tag(feature_matrix):
    p = Path(feature_matrix).parts
    return "_".join(p[p.index("rastermap_variants") + 1:p.index("rastermap_variants") + 3]) \
        if "rastermap_variants" in p else Path(feature_matrix).parent.name


def run_area_latency_rastermap(feature_matrix, out_root, tag=None, n_proc=60, min_mice=MIN_MICE,
                               min_neurons_mouse=MIN_NEURONS_MOUSE, active_psths=ACTIVE_PSTHS,
                               passive_psths=PASSIVE_PSTHS):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    t0 = time.time()
    d = load_inputs(feature_matrix, active_psths, passive_psths)
    coh = cohort_per_neuron(d["mouse"])
    areas = valid_areas(d["area"], d["mouse"], coh, min_mice, min_neurons_mouse)
    groups = [pd.Series(d["group"][d["area"] == a]).value_counts().index[0] for a in areas]
    try:
        import ephys_utilities.allen_utils.allen_utils as au
        gcol = au.get_custom_area_groups_colors()
    except Exception:
        gcol = {}
    sel = {"combined": np.isin(coh, ["R+", "R-"]), "R+": coh == "R+", "R-": coh == "R-"}
    n_mice = {k: int(len(np.unique(d["mouse"][s]))) for k, s in sel.items()}
    base = Path(out_root) / "area_latency_rastermap" / (tag or default_tag(feature_matrix))
    base.mkdir(parents=True, exist_ok=True)

    M, PK, TS = {}, {}, {}
    for page in PAGES:
        raw, TS[page] = page_matrices(d, page, areas, sel)
        for mode in MODES:
            M[mode, page] = {key: apply_mode(v, mode) for key, v in raw.items()}
            PK[mode, page] = {key: peak_times(v, page, TS[page]) for key, v in M[mode, page].items()}
    _G.update(M=M, PK=PK, dt={p: float(TS[p][0][1] - TS[p][0][0]) for p in PAGES})
    print(f"matrices {time.time() - t0:.0f}s", flush=True)

    grid_tasks = [(mode, page, loc, lag) for mode in MODES for page in PAGES for loc in GRID_LOCALITY for lag in GRID_LAG_MS]
    with mp.get_context("fork").Pool(n_proc, initializer=_single_thread) as pool:
        grid = dict(pool.map(_grid_task, grid_tasks))
        best = {}
        for (mode, page, loc, lag), s in grid.items():
            if np.isfinite(s) and abs(s) > best.get((mode, page), (None, None, -1))[2]:
                best[mode, page] = (loc, lag, abs(s))
        final = pool.map(_final_task, [(mode, page, k, *best[mode, page][:2])
                                       for mode in MODES for page in PAGES for k in COHORT_SETS])
    print(f"fits {time.time() - t0:.0f}s", flush=True)

    summary = dict(feature_matrix=str(feature_matrix), event_psths=d["provenance"], n_areas=len(areas), areas=areas,
                   min_mice=min_mice, min_neurons_mouse=min_neurons_mouse, peak_win_ms=PEAK_WIN_MS, n_mice=n_mice,
                   pages={p: [list(x) for x in v] for p, v in PAGES.items()})
    orders, rhos, table = {}, {}, []
    for (mode, page, k, loc, lag), iso, rho, rank, rho_ref in final:
        orders[mode, page, k], rhos[mode, page, k] = iso, rho
        s = summary.setdefault(mode, {}).setdefault(page, dict(
            locality=loc, time_lag_window=lag, abs_rho_odd_combined=best[mode, page][2],
            grid=[dict(locality=g[2], time_lag_window=g[3], abs_rho_odd=abs(v)) for g, v in grid.items()
                  if g[:2] == (mode, page)]))
        s[k] = dict(cv_rho=rho, peak_sort_cv_rho=rho_ref)
        for i, a in enumerate(areas):
            table.append(dict(mode=mode, page=page, cohort=k, area=a, area_group=groups[i], rank=int(rank[i]),
                              **{f"peak_ms_{src}": float(PK[mode, page][k, "even"][i, j])
                                 for j, (src, _) in enumerate(PAGES[page])}))
    pdf_path = base / "area_latency_rastermap.pdf"
    tmp = pdf_path.with_suffix(".tmp.pdf")
    with PdfPages(tmp) as pdf:
        _draw_summary(pdf, summary, len(areas), n_mice)
        for mode in MODES:
            for page in PAGES:
                s = summary[mode][page]
                _draw_page(pdf, f"{page} ({mode}); Rastermap locality {s['locality']}, time lag {s['time_lag_window']} ms; "
                                f"order fit on odd trials, even trials shown; circles = peak time",
                           page, TS[page], areas, groups, {k: M[mode, page][k, "even"] for k in COHORT_SETS},
                           {k: PK[mode, page][k, "even"] for k in COHORT_SETS},
                           {k: orders[mode, page, k] for k in COHORT_SETS},
                           {k: rhos[mode, page, k] for k in COHORT_SETS}, gcol, mode)
    try:
        tmp.replace(pdf_path)
    except OSError:                                   # PDF open / locked on the PC: keep a time-stamped copy
        pdf_path = pdf_path.with_name(f"area_latency_rastermap_{time.strftime('%H%M')}.pdf")
        tmp.replace(pdf_path)
    pd.DataFrame(table).to_csv(base / "area_order.csv", index=False)
    json.dump(summary, open(base / "summary.json", "w"), indent=1, default=float)
    for mode in MODES:
        print(mode, " | ".join(f"{p}: " + " ".join(f"{rhos[mode, p, k]:.2f}" for k in COHORT_SETS) for p in PAGES))
    print(f"DONE {pdf_path} {time.time() - t0:.0f}s", flush=True)
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-matrix", required=True)
    ap.add_argument("--out-root", required=True, help="e.g. /mnt/lsens-analysis/Axel_Bisi/combined_results_ks4")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n-proc", type=int, default=60)
    ap.add_argument("--active-psths", default=ACTIVE_PSTHS)
    ap.add_argument("--passive-psths", default=PASSIVE_PSTHS)
    a = ap.parse_args()
    run_area_latency_rastermap(a.feature_matrix, a.out_root, a.tag, a.n_proc, active_psths=a.active_psths,
                               passive_psths=a.passive_psths)
