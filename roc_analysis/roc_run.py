#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/roc_run.py
@time: 2026-12-01

Driver of roc_session.py (scheme in its docstring). All whisker-day ephys sessions in NWB_ks4, all units.
  prep     (haas; needs pynwb, ephys_utilities, NWB_reader): NWB -> <RES>/roc/prep/<session>.pkl + prep_index.csv
  compute  (haas or Jed; numpy / scipy / pandas): prep -> <OUT>/<mouse>/whisker_<day>/roc_analysis/<mouse>_roc.csv, <mouse>_roc.json
           --chunk i/k runs every k-th session starting at i (SLURM arrays); existing outputs skipped unless --force
Run (haas):
  PYTHONPATH=/mnt/lsens-analysis/Axel_Bisi/Github/ephys_utilities:$HOME/code/NWB_reader \
    .venv/bin/python roc_analysis/roc_run.py prep --n-proc 30
  .venv/bin/python roc_analysis/roc_run.py compute --n-proc 30
  or both in one pass, no prep files (haas):  ... roc_run.py all --n-proc 30
"""
import argparse
import glob
import multiprocessing as mp
import os
import pathlib
import sys
import traceback

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NWB_DIR = pathlib.Path(os.environ.get('ROC_NWB_DIR', '/mnt/lsens-analysis/Axel_Bisi/NWB_ks4'))
RES = pathlib.Path(os.environ.get('ROC_RESULTS', '/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4'))
PREP = pathlib.Path(os.environ.get('ROC_PREP', str(RES / 'roc' / 'prep')))
OUT = pathlib.Path(os.environ.get('ROC_OUT', str(RES)))


def prep_job(args):
    p, force = args
    f = PREP / f'{p.stem}.pkl'
    try:
        import h5py
        with h5py.File(p, 'r') as h:
            if 'units' not in h:
                return p.stem, None, 'no units'
        import NWB_reader_functions as nwb_reader
        beh, day = nwb_reader.get_bhv_type_and_training_day_index(str(p))
        if beh != 'whisker':
            return p.stem, None, f'not whisker ({beh})'
        if f.exists() and not force:
            return p.stem, day, 'exists'
        import pickle
        import roc_session as H
        P = H.prep_session(p, day)
        tmp = pathlib.Path(str(f) + '.partial')
        with open(tmp, 'wb') as fh:
            pickle.dump(P, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(f)
        return p.stem, day, f"ok units {len(P['units'])} jaw {P['has_jaw']} passive {P['has_passive']}"
    except Exception:
        return p.stem, None, 'FAILED ' + traceback.format_exc()[-600:]


def all_job(args):
    """prep + compute in one process (haas), no prep file written"""
    p, force, n_perm = args
    try:
        import h5py
        with h5py.File(p, 'r') as h:
            if 'units' not in h:
                return p.stem, 'skip: no units'
        import NWB_reader_functions as nwb_reader
        beh, day = nwb_reader.get_bhv_type_and_training_day_index(str(p))
        if beh != 'whisker':
            return p.stem, f'skip: not whisker ({beh})'
        mouse = p.stem[:5]
        od = OUT / mouse / f'whisker_{day}' / 'roc_analysis'
        if not force and (od / f'{mouse}_roc.json').exists():
            return p.stem, 'exists'
        import roc_session as H
        cfg = H.compute_session(H.prep_session(p, day), od, n_perm)
        return p.stem, f"ok day {day} {cfg['n_units']} units {cfg['n_tests']} tests {cfg['seconds']} s"
    except Exception:
        return p.stem, 'FAILED ' + traceback.format_exc()[-800:]


def compute_job(args):
    f, day, force, n_perm = args
    import roc_session as H
    mouse = f.stem[:5]
    od = OUT / mouse / f'whisker_{day}' / 'roc_analysis'
    if not force and (od / f'{mouse}_roc.json').exists():
        return f.stem, 'exists'
    try:
        cfg = H.compute_session(f, od, n_perm)
        return f.stem, f"ok {cfg['n_units']} units {cfg['n_tests']} tests {cfg['seconds']} s"
    except Exception:
        return f.stem, 'FAILED ' + traceback.format_exc()[-800:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['prep', 'compute', 'all'])
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--n-proc', type=int, default=20)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--chunk', default='0/1')
    ap.add_argument('--n-perm', type=int, default=1000)
    a = ap.parse_args()
    PREP.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('fork')
    if a.stage == 'all':
        paths = [NWB_DIR / f'{s}.nwb' for s in a.sessions] if a.sessions else             [pathlib.Path(p) for p in sorted(glob.glob(str(NWB_DIR / '[A-Z][A-Z][0-9][0-9][0-9]_[0-9]*_[0-9]*.nwb')))]
        with ctx.Pool(a.n_proc, maxtasksperchild=1) as pool:
            for sid, status in pool.imap_unordered(all_job, [(p, a.force, a.n_perm) for p in paths]):
                if not status.startswith('skip'):
                    print(f'[all] {sid}: {status}', flush=True)
        return
    if a.stage == 'prep':
        paths = [NWB_DIR / f'{s}.nwb' for s in a.sessions] if a.sessions else \
            [pathlib.Path(p) for p in sorted(glob.glob(str(NWB_DIR / '[A-Z][A-Z][0-9][0-9][0-9]_[0-9]*_[0-9]*.nwb')))]
        rows = []
        with ctx.Pool(a.n_proc, maxtasksperchild=1) as pool:
            for sid, day, status in pool.imap_unordered(prep_job, [(p, a.force) for p in paths]):
                print(f'[prep] {sid}: {status}', flush=True)
                if day is not None and (status.startswith('ok') or status == 'exists'):
                    rows.append(dict(session_id=sid, mouse_id=sid[:5], day=day, prep=f'{sid}.pkl'))
        idx = PREP / 'prep_index.csv'
        new = pd.DataFrame(rows)
        if idx.exists() and a.sessions:
            new = pd.concat([pd.read_csv(idx), new]).drop_duplicates('session_id', keep='last')
        new.sort_values('session_id').to_csv(idx, index=False)
        print(f'[prep] index: {len(new)} sessions -> {idx}')
    else:
        I = pd.read_csv(PREP / 'prep_index.csv')
        if a.sessions:
            I = I[I.session_id.isin(a.sessions)]
        i, k = map(int, a.chunk.split('/'))
        I = I.sort_values('session_id').iloc[i::k]
        todo = [(PREP / r.prep, int(r.day), a.force, a.n_perm) for r in I.itertuples()]
        print(f'[compute] {len(todo)} sessions (chunk {a.chunk})', flush=True)
        with ctx.Pool(a.n_proc, maxtasksperchild=1) as pool:
            for sid, status in pool.imap_unordered(compute_job, todo):
                print(f'[compute] {sid}: {status}', flush=True)


if __name__ == '__main__':
    main()
