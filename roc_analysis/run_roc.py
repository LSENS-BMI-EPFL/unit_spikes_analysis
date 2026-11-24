#! /usr/bin/env/python3
"""
@project: unit_spikes_analysis
@file: roc_analysis/run_roc.py
@time: 2026-11-24

Run the ROC (roc_core.py + roc_types.py) per session; results per session in
combined_results_ks4/<mouse>/whisker_<day>/roc_analysis/: <mouse>_roc_<family>.csv, <mouse>_roc_trials.npz, <mouse>_roc_run.json.
Sessions: --sessions (session ids) or --stage learning | expert | all (whisker-day ephys NWBs in NWB_ks4; day from the NWB).
One process per session (each session is vectorised); --n-proc sessions in parallel; existing results skipped unless --force.
Run (haas): PYTHONPATH=/mnt/lsens-analysis/Axel_Bisi/Github/ephys_utilities:$HOME/code/NWB_reader \
            python roc_analysis/run_roc.py --stage learning --n-proc 20 [--families stimulus state spont lick jaw]
"""
import argparse
import glob
import multiprocessing as mp
import os
import pathlib
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NWB_DIR = pathlib.Path(os.environ.get('ROC_NWB_DIR', '/mnt/lsens-analysis/Axel_Bisi/NWB_ks4'))
RES = pathlib.Path(os.environ.get('ROC_RESULTS', '/mnt/lsens-analysis/Axel_Bisi/combined_results_ks4'))
ALL_FAMILIES = ['stimulus', 'state', 'spont', 'lick', 'jaw']


def session_day(nwb_path):
    import NWB_reader_functions as nwb_reader
    beh, day = nwb_reader.get_bhv_type_and_training_day_index(str(nwb_path))
    return beh, day


def out_dir(nwb_path, day):
    return RES / nwb_path.name[:5] / f'whisker_{day}' / 'roc_analysis'


def job(args):
    nwb_path, day, families, force = args
    import roc_core as C
    od = out_dir(nwb_path, day)
    if not force and (od / f'{nwb_path.name[:5]}_roc_run.json').exists():
        return nwb_path.stem, 'exists'
    try:
        cfg = C.run_session(nwb_path, families, od)
        return nwb_path.stem, f"ok {cfg['seconds']} s"
    except Exception:
        return nwb_path.stem, 'FAILED ' + traceback.format_exc()[-800:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--stage', choices=['learning', 'expert', 'all'])
    ap.add_argument('--families', nargs='*', default=ALL_FAMILIES)
    ap.add_argument('--n-proc', type=int, default=10)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    paths = [NWB_DIR / f'{s}.nwb' for s in a.sessions] if a.sessions else \
        [pathlib.Path(p) for p in sorted(glob.glob(str(NWB_DIR / '[A-Z][A-Z][0-9][0-9][0-9]_[0-9]*_[0-9]*.nwb')))]
    todo = []
    for p in paths:
        beh, day = session_day(p)
        if beh != 'whisker':
            continue
        if a.stage == 'learning' and day != 0 or a.stage == 'expert' and day <= 0:
            continue
        todo.append((p, day, a.families, a.force))
    print(f'[run_roc] {len(todo)} sessions, families {a.families}', flush=True)
    with mp.get_context('fork').Pool(a.n_proc) as pool:
        for sid, status in pool.imap_unordered(job, todo):
            print(f'[run_roc] {sid}: {status}', flush=True)


if __name__ == '__main__':
    main()
