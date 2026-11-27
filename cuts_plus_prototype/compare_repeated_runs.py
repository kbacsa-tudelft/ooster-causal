"""
Compares N identically-configured trials of the same --input-step (see repeat_input_step.sh) to measure
how much a single input_step value's results actually vary run-to-run - motivated by this project's own
finding that cudnn.benchmark=True silently overriding set_seed()'s determinism was enough on its own to
swing root-cause AC@k ~10x between two otherwise-identical runs. Reads each trial's TensorBoard event
file directly - no training code involved, so it's safe to run against in-progress trials too (anything
not yet scored is reported as incomplete).

Usage:
    python3 cuts_plus_prototype/compare_repeated_runs.py --repeat-root cuts_plus_prototype/scratch/repeat_input_step/zeeland/input_stepN_deterministicfalse
"""
import argparse
import glob
import os

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def summarize_run(run_dir: str) -> dict:
    summary = {'status': 'incomplete'}
    event_files = glob.glob(os.path.join(run_dir, 'runs', '**', 'events.out.tfevents.*'), recursive=True)
    if not event_files:
        return summary
    ea = EventAccumulator(os.path.dirname(event_files[0]))
    ea.Reload()
    tags = ea.Tags()['scalars']

    if 'held_out/val_mse' in tags:
        vals = ea.Scalars('held_out/val_mse')
        summary['val_mse_final'] = float(vals[-1].value)
        summary['val_mse_epoch'] = vals[-1].step
    if 'graph_discov/sparsity_loss' in tags:
        summary['sparsity_loss'] = float(ea.Scalars('graph_discov/sparsity_loss')[-1].value)

    ac_by_k = {1: [], 3: [], 5: [], 10: []}
    avg10 = []
    for tag in tags:
        for k in ac_by_k:
            if tag.endswith(f'_ac@{k}'):
                ac_by_k[k].append(ea.Scalars(tag)[-1].value)
        if tag.endswith('_avg@10'):
            avg10.append(ea.Scalars(tag)[-1].value)
    summary['n_sessions_scored'] = len(avg10)
    if avg10:
        summary['status'] = 'complete'
        for k, vals in ac_by_k.items():
            summary[f'ac@{k}'] = float(np.mean(vals))
        summary['avg@10'] = float(np.mean(avg10))
    return summary


def print_table(rows: list, cols: list):
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ''
        if isinstance(v, float):
            return f'{v:.4f}'
        return str(v)

    cells = [[fmt(r.get(c)) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    print('  '.join(c.ljust(w) for c, w in zip(cols, widths)))
    for row in cells:
        print('  '.join(v.ljust(w) for v, w in zip(row, widths)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repeat-root', required=True)
    args = p.parse_args()

    trials = sorted((d for d in os.listdir(args.repeat_root)
                      if os.path.isdir(os.path.join(args.repeat_root, d))),
                     key=lambda d: int(d.split('_')[-1]) if d.split('_')[-1].isdigit() else d)
    if not trials:
        raise ValueError(f'No trial directories found under {args.repeat_root}')

    cols = ['trial', 'status', 'n_sessions_scored', 'val_mse_final', 'sparsity_loss',
            'ac@1', 'ac@3', 'ac@5', 'ac@10', 'avg@10']
    rows = []
    for trial in trials:
        summary = summarize_run(os.path.join(args.repeat_root, trial))
        summary['trial'] = trial
        rows.append(summary)
    print_table(rows, cols)

    complete = [r for r in rows if r['status'] == 'complete']
    if len(complete) >= 2:
        print()
        print(f'Across {len(complete)}/{len(rows)} complete trial(s) (mean +/- std - how much a single '
              f'input_step value varies run-to-run with identical config/seed):')
        stat_cols = ['val_mse_final', 'sparsity_loss', 'ac@1', 'ac@3', 'ac@5', 'ac@10', 'avg@10']
        stats_row = {'trial': 'mean +/- std', 'status': '', 'n_sessions_scored': ''}
        for c in stat_cols:
            vals = [r[c] for r in complete if c in r]
            if vals:
                stats_row[c] = f'{np.mean(vals):.4f} +/- {np.std(vals):.4f}'
        print_table([stats_row], cols)
    elif rows:
        print()
        print(f'Only {len(complete)}/{len(rows)} trial(s) complete so far - rerun once more finish.')


if __name__ == '__main__':
    main()
