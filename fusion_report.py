"""Compare score fusions across reference choices (seeds).

Every run with --ref-check N stores three test AUROCs computed from the same
visual and text scores, so the comparison is paired:
    auroc_text           text branch only
    auroc_fusion_mean    WinCLIP's (vis + text) / 2
    auroc_fusion_zscore  each branch standardized on held-out normal train images

Success criterion, fixed before looking at the results (notes/experiment_summary.txt):
zscore beats mean on average over all classes and seeds, and no class loses
more than --max-class-drop on its seed average.

Usage:
    python fusion_report.py --results-dir results --dataset visa
"""
import argparse
import glob
import json
import os

import pandas as pd

GROUP = ['class', 'shot', 'selection', 'ref_augment']
COLUMNS = ['auroc_text', 'auroc_fusion_mean', 'auroc_fusion_zscore']


def load_runs(results_dir, dataset):
    rows = []
    pattern = os.path.join(results_dir, dataset, '*', '*', 'summary.json')
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding='utf-8') as f:
            record = json.load(f)
        if 'auroc_fusion_zscore' not in record:
            continue  # run without --ref-check, or from before --fusion existed
        rows.append(record)
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    # The --fusion flag only changes which AUROC is reported as 'auroc'; the
    # three compared values are identical for both runs of a seed.
    return runs.drop_duplicates(GROUP + ['seed']).reset_index(drop=True)


def summarize(runs):
    runs = runs.assign(gain=runs['auroc_fusion_zscore'] - runs['auroc_fusion_mean'])
    per_class = runs.groupby(GROUP).agg(
        n_seeds=('seed', 'nunique'),
        text=('auroc_text', 'mean'),
        mean_fusion=('auroc_fusion_mean', 'mean'),
        mean_fusion_std=('auroc_fusion_mean', 'std'),
        zscore_fusion=('auroc_fusion_zscore', 'mean'),
        zscore_fusion_std=('auroc_fusion_zscore', 'std'),
        gain=('gain', 'mean'),
        seeds_won=('gain', lambda g: int((g > 0).sum())),
    ).reset_index()
    return runs, per_class


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--dataset', default='visa')
    parser.add_argument('--out-dir', default=None, help='Default: <results-dir>/<dataset>.')
    parser.add_argument('--max-class-drop', type=float, default=0.01)
    args = parser.parse_args()

    runs = load_runs(args.results_dir, args.dataset)
    if runs.empty:
        raise SystemExit('No runs with auroc_fusion_zscore found: run main.py with --ref-check N.')
    runs, per_class = summarize(runs)

    pd.set_option('display.width', 200)
    print('Per run:')
    print(runs.sort_values(GROUP + ['seed'])[GROUP + ['seed'] + COLUMNS + ['gain']]
          .to_string(index=False, float_format='%.4f'))
    print('\nPer class (mean over seeds):')
    print(per_class.to_string(index=False, float_format='%.4f'))

    for keys, block in per_class.groupby(['shot', 'selection', 'ref_augment']):
        mean_gain = block['gain'].mean()
        worst = block.loc[block['gain'].idxmin()]
        passed = mean_gain > 0 and worst['gain'] >= -args.max_class_drop
        print(f'\n[shot={keys[0]}, {keys[1]}, aug={keys[2]}] {len(block)} classes: '
              f'mean fusion {block["mean_fusion"].mean():.4f} -> zscore {block["zscore_fusion"].mean():.4f} '
              f'(gain {mean_gain:+.4f}); text only {block["text"].mean():.4f}')
        print(f'  classes improved: {int((block["gain"] > 0).sum())} / {len(block)}; '
              f'worst class {worst["class"]} {worst["gain"]:+.4f}')
        print(f'  success criterion (mean gain > 0, no class below -{args.max_class_drop:g}): '
              f'{"PASS" if passed else "FAIL"}')

    out_dir = args.out_dir or os.path.join(args.results_dir, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    runs.to_csv(os.path.join(out_dir, 'fusion_runs.csv'), index=False, encoding='utf-8-sig')
    per_class.to_csv(os.path.join(out_dir, 'fusion_report.csv'), index=False, encoding='utf-8-sig')
    print(f"\nSaved {os.path.join(out_dir, 'fusion_runs.csv')} and {os.path.join(out_dir, 'fusion_report.csv')}")


if __name__ == '__main__':
    main()
