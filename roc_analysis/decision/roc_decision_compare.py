#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/decision/roc_decision_compare.py
@time: 2026-11-30

R+ vs R- and area comparison of the roc_decision.py labels (current definitions, no trial-count matching; per-session
trial counts reported alongside because labels depend on power).
Unit of analysis = session (learner day 0: one session per mouse). Cohort = reference sheet (ephys_utilities
reference_sheets.load_mouse_reference). Neurons: testable good + MUA ('all'), and the rastermap v2 stable subset ('v2',
joined on the unit keys), which also gives area / area_group (v2 tables, MO-tjM1 fix included).
Per session and label: fraction of neurons, shift-null mean (roc_decision null CSV), excess = fraction - null mean;
per label the sign split (lick_predictive_sign, gated_sign); per test the session median |selectivity| of valid neurons.
Areas (v2 neurons): fraction per session x area_group with >= MIN_N testable neurons; an area_group is compared only if
it has >= MIN_SES such sessions in each cohort (SSL area-inclusion rule). R+ vs R-: Mann-Whitney + Welch (two-sided),
uncorrected (exploratory) with BH q over areas reported.
Output: combined_results_ks4/roc_decision/compare/{cohort_stats.csv, session_table.csv, area_stats.csv,
        area_session_fractions.csv, roc_decision_compare.pdf}
Run (haas): same env as roc_decision.py; roc_decision_compare.py --sessions <ids>   (default: the v2 main sessions)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                       # decision/ + roc_analysis/ (roc_core, run_roc)
import roc_decision as D                                              # noqa: E402

RES = pathlib.Path(os.environ.get('ROC_RESULTS', '/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4'))
V2_TESTS = RES / 'rastermap_variants/v2/main/metacluster_description/decision_neurons/neuron_tests.parquet'
OUT = RES / 'roc_decision' / 'compare'
MAIN = ['sensory', 'lick_predictive', 'gated', 'lab_decision', 'lab_gated', 'choice_whisker', 'choice_nostim',
        'early_choice']
SEL_TESTS = ['whisker_sensory', 'whisker_choice_jaw', 'nostim_choice_jaw', 'whisker_hit_vs_fa_jaw', 'lab_hit_vs_miss_000',
             'whisker_choice_early']
AREA_LABELS = ['sensory', 'lick_predictive', 'gated', 'lab_gated']
MIN_N, MIN_SES = 10, 3
COL = {'R+': '#00B400', 'R-': '#C800C8'}


def two_tests(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if min(len(a), len(b)) < 3:
        return np.nan, np.nan
    return mannwhitneyu(a, b).pvalue, ttest_ind(a, b, equal_var=False).pvalue


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        from statsmodels.stats.multitest import multipletests
        q[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return q


def load(sessions):
    import run_roc as R
    from ephys_utilities.helpers.reference_sheets import load_mouse_reference
    ref = load_mouse_reference().set_index('mouse_id')
    L, N, T, SEL = [], [], [], []
    for sid in sessions:
        mid = sid[:5]
        od = R.RES / mid / 'whisker_0' / 'roc_analysis'
        f = od / f'{mid}_roc_decision_labels.csv'
        if not f.exists():
            continue
        lab = pd.read_csv(f)
        lab = lab[lab.testable.astype(bool) & lab.bc_label.isin(D.QC_LABELS)]
        if not len(lab):
            continue
        L.append(lab)
        N.append(pd.read_csv(od / f'{mid}_roc_decision_null.csv'))
        cfg = json.load(open(od / f'{mid}_roc_decision_run.json'))
        T.append(dict(session_id=sid, **{f'n_{k}': v for k, v in cfg['n_trials_anchored'].items()}))
        t = pd.read_csv(od / f'{mid}_roc_decision.csv', usecols=['neuron_id', 'analysis_type', 'selectivity'])
        t = t[t.analysis_type.isin(SEL_TESTS) & t.neuron_id.isin(lab.neuron_id)]
        SEL.append(t.assign(session_id=sid))
    lab = pd.concat(L, ignore_index=True)
    lab['cohort'] = lab.mouse_id.map(ref['cohort'])
    v2 = pd.read_parquet(V2_TESTS, columns=['session_id', 'electrode_group', 'cluster_id', 'area', 'area_group'])
    v2 = v2.assign(electrode_group=v2.electrode_group.astype(str), cluster_id=v2.cluster_id.astype(int))
    lab = lab.assign(electrode_group=lab.electrode_group.astype(str), cluster_id=lab.cluster_id.astype(int))
    lab = lab.merge(v2, on=['session_id', 'electrode_group', 'cluster_id'], how='left')
    lab['v2'] = lab.area_group.notna()
    return lab, pd.concat(N, ignore_index=True), pd.DataFrame(T), pd.concat(SEL, ignore_index=True), ref


def session_table(lab, nul, trials, sel, unitset):
    d = lab if unitset == 'all' else lab[lab.v2]
    g = d.groupby('session_id')
    st = g.agg(mouse_id=('mouse_id', 'first'), cohort=('cohort', 'first'), n_neurons=('neuron_id', 'size'))
    for lb in MAIN:
        st[lb] = g[lb].mean()
    for lb, sc in (('lick_predictive', 'lick_predictive_sign'), ('gated', 'gated_sign')):
        st[f'{lb}_up'] = g[sc].apply(lambda s: (s > 0).mean())
        st[f'{lb}_down'] = g[sc].apply(lambda s: (s < 0).mean())
    if unitset == 'all':                                              # the null was computed on all testable good + MUA
        nm = nul.assign(fr=nul.n_label / nul.n_testable).groupby(['session_id', 'label']).fr.mean().unstack()
        for lb in MAIN:
            st[f'{lb}_null'] = nm.reindex(st.index)[lb]
            st[f'{lb}_excess'] = st[lb] - st[f'{lb}_null']
    s = sel[sel.neuron_id.isin(d.neuron_id)].assign(a=lambda x: x.selectivity.abs())
    ms = s.groupby(['session_id', 'analysis_type']).a.median().unstack()
    for t in SEL_TESTS:
        st[f'abs_sel_{t}'] = ms.reindex(st.index)[t]
    st = st.join(trials.set_index('session_id'))
    return st.reset_index()


def cohort_stats(st, unitset):
    cols = [c for c in st.columns if c not in ('session_id', 'mouse_id', 'cohort')]
    rows = []
    for c in cols:
        a, b = st[st.cohort == 'R+'][c], st[st.cohort == 'R-'][c]
        pm, pw = two_tests(a, b)
        rows.append(dict(unitset=unitset, measure=c, n_rplus=int(a.notna().sum()), n_rminus=int(b.notna().sum()),
                         median_rplus=a.median(), median_rminus=b.median(), mean_rplus=a.mean(), mean_rminus=b.mean(),
                         p_mannwhitney=pm, p_welch=pw))
    return pd.DataFrame(rows)


def area_tables(lab):
    d = lab[lab.v2]
    g = d.groupby(['session_id', 'area_group'])
    af = g.agg(cohort=('cohort', 'first'), n=('neuron_id', 'size'), **{lb: (lb, 'mean') for lb in AREA_LABELS}).reset_index()
    af = af[af.n >= MIN_N]
    rows = []
    for ag, x in af.groupby('area_group'):
        ns = x.groupby('cohort').size()
        if ns.get('R+', 0) < MIN_SES or ns.get('R-', 0) < MIN_SES:
            continue
        r = dict(area_group=ag, ses_rplus=int(ns['R+']), ses_rminus=int(ns['R-']), neurons=int(x.n.sum()))
        for lb in AREA_LABELS:
            a, b = x[x.cohort == 'R+'][lb], x[x.cohort == 'R-'][lb]
            r[f'{lb}_rplus'], r[f'{lb}_rminus'] = a.mean(), b.mean()
            r[f'{lb}_all'] = x[lb].mean()
            r[f'{lb}_p_mw'], r[f'{lb}_p_welch'] = two_tests(a, b)
        rows.append(r)
    at = pd.DataFrame(rows)
    for lb in AREA_LABELS:
        at[f'{lb}_q_mw'], at[f'{lb}_q_welch'] = bh(at[f'{lb}_p_mw']), bh(at[f'{lb}_p_welch'])
    return at, af


def figure(st_all, cs, at, af, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rng = np.random.default_rng(0)
    p = cs[cs.unitset == 'all'].set_index('measure')

    def dots(ax, col, title):
        for i, coh in enumerate(('R+', 'R-')):
            v = st_all[st_all.cohort == coh][col].dropna()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=10, color=COL[coh], alpha=0.7, lw=0)
            ax.plot([i - 0.25, i + 0.25], [v.median()] * 2, color='k', lw=1.5)
        pm, pw = p.loc[col, 'p_mannwhitney'], p.loc[col, 'p_welch']
        ax.set_title(f'{title}\nMW p={pm:.3g}, Welch p={pw:.3g}', fontsize=7)
        ax.set_xticks([0, 1], ['R+', 'R-'])
        ax.tick_params(labelsize=7)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    with PdfPages(path) as pdf:
        for suffix, ttl in (('', 'fraction of testable good + MUA neurons'), ('_excess', 'fraction - shift-null mean')):
            fig, axs = plt.subplots(2, 4, figsize=(12, 6.5))
            for ax, lb in zip(axs.flat, MAIN):
                dots(ax, lb + suffix, lb)
                if suffix:
                    ax.axhline(0, color='k', lw=0.5)
            fig.suptitle(f'roc_decision labels per session, R+ vs R- ({ttl}); line = median', fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        fig, axs = plt.subplots(2, 6, figsize=(15, 6))
        for ax, t in zip(axs[0], SEL_TESTS):
            dots(ax, f'abs_sel_{t}', f'median |sel| {t}')
        for ax, c in zip(axs[1], ['n_hit', 'n_miss', 'n_fa', 'n_cr', 'n_ahit', 'n_amiss']):
            dots(ax, c, f'trials per session: {c[2:]}')
        fig.suptitle('Effect sizes (session median |selectivity| of valid testable neurons) and trial counts (power)',
                     fontsize=9)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(2, 2, figsize=(14, 8))
        for ax, lb in zip(axs.flat, AREA_LABELS):
            a = at.sort_values(f'{lb}_all', ascending=False).reset_index(drop=True)
            x = np.arange(len(a))
            for k, coh in enumerate(('R+', 'R-')):
                y = a[f'{lb}_{"rplus" if coh == "R+" else "rminus"}']
                se = [af[(af.area_group == g) & (af.cohort == coh)][lb].sem() for g in a.area_group]
                ax.errorbar(x + (k - 0.5) * 0.3, y, yerr=se, fmt='o', ms=3, color=COL[coh], lw=0.8, label=coh)
            for j, r in a.iterrows():
                if r[f'{lb}_p_mw'] < 0.05 and r[f'{lb}_p_welch'] < 0.05:
                    ax.text(j, ax.get_ylim()[1] * 0.95, '*', ha='center', fontsize=10)
            ax.set_xticks(x, a.area_group, rotation=90, fontsize=6)
            ax.set_ylabel(f'{lb} fraction', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7, frameon=False)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
        fig.suptitle(f'Area groups (v2 stable neurons; >= {MIN_N} neurons per session x area, >= {MIN_SES} sessions per '
                     f'cohort): session mean +- SEM; * MW and Welch p < 0.05 (uncorrected)', fontsize=9)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    a = ap.parse_args()
    sessions = a.sessions or sorted(pd.read_parquet(V2_TESTS, columns=['session_id']).session_id.unique())
    lab, nul, trials, sel, ref = load(sessions)
    OUT.mkdir(parents=True, exist_ok=True)
    sts = {u: session_table(lab, nul, trials, sel, u) for u in ('all', 'v2')}
    cs = pd.concat([cohort_stats(sts[u], u) for u in sts], ignore_index=True)
    at, af = area_tables(lab)
    pd.concat([s.assign(unitset=u) for u, s in sts.items()]).to_csv(OUT / 'session_table.csv', index=False)
    cs.to_csv(OUT / 'cohort_stats.csv', index=False)
    at.to_csv(OUT / 'area_stats.csv', index=False)
    af.to_csv(OUT / 'area_session_fractions.csv', index=False)
    figure(sts['all'], cs, at, af, OUT / 'roc_decision_compare.pdf')
    pd.set_option('display.width', 250)
    show = cs[cs.measure.isin(MAIN + [f'{m}_excess' for m in MAIN] + [f'abs_sel_{t}' for t in SEL_TESTS] +
                              ['lick_predictive_up', 'lick_predictive_down', 'gated_up', 'gated_down',
                               'n_hit', 'n_miss', 'n_fa', 'n_cr', 'n_ahit', 'n_amiss'])]
    print(show[['unitset', 'measure', 'n_rplus', 'n_rminus', 'median_rplus', 'median_rminus', 'p_mannwhitney',
                'p_welch']].round(4).to_string(index=False))
    cols = ['area_group', 'ses_rplus', 'ses_rminus'] + [f'{lb}_{s}' for lb in AREA_LABELS for s in ('rplus', 'rminus', 'p_mw', 'p_welch')]
    print(at[cols].round(3).to_string(index=False))
    print(f'mice in sheet cohorts: {lab.groupby("cohort").mouse_id.nunique().to_dict()}; v2 neurons joined: '
          f'{int(lab.v2.sum())} of {len(lab)}', flush=True)


if __name__ == '__main__':
    main()
