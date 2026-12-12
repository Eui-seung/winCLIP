"""Collect --ref-check runs and test whether reference reliability is measurable.

Hypothesis: a reference that gives held-out normal *train* images high visual
anomaly scores (ref_check_mean) represents the normal class poorly, so its
visual AUROC on the test set is low. Across reference choices (seeds) of one
class this shows up as a negative correlation between ref_check_mean and
auroc_visual.

It also reports what picking the reference with the lowest ref_check_mean
would have given, next to the average over the random choices (what a random
pick gets in expectation) and the best choice in hindsight (oracle).

Usage:
    python ref_check_report.py --results-dir results --dataset visa
"""
import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GROUP = ['class', 'shot', 'selection', 'ref_augment']


def load_runs(results_dir, dataset):
    rows = []
    pattern = os.path.join(results_dir, dataset, '*', '*', 'summary.json')
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding='utf-8') as f:
            record = json.load(f)
        if 'ref_check_mean' not in record:
            continue  # run without --ref-check
        record['run_dir'] = os.path.dirname(os.path.dirname(path))
        rows.append(record)
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    # A --fusion zscore run repeats the same reference check as its mean run.
    return runs.drop_duplicates(GROUP + ['seed']).reset_index(drop=True)


def _spearman(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = spearmanr(x, y)
    return float(result[0]), float(result[1])


def summarize(runs):
    rows = []
    for key, group in runs.groupby(GROUP):
        group = group.sort_values('seed')
        rho_vis, p_vis = _spearman(group['ref_check_mean'], group['auroc_visual'])
        rho_fused, _ = _spearman(group['ref_check_mean'], group['auroc'])
        picked = group.loc[group['ref_check_mean'].idxmin()]
        rows.append({
            **dict(zip(GROUP, key)),
            'n_seeds': len(group),
            'spearman_refcheck_vs_visual': rho_vis,
            'p_value': p_vis,
            'spearman_refcheck_vs_fused': rho_fused,
            'picked_seed': int(picked['seed']),
            'visual_picked': picked['auroc_visual'],
            'visual_random_mean': group['auroc_visual'].mean(),
            'visual_oracle': group['auroc_visual'].max(),
            'fused_picked': picked['auroc'],
            'fused_random_mean': group['auroc'].mean(),
            'fused_oracle': group['auroc'].max(),
        })
    report = pd.DataFrame(rows)
    report['visual_gain'] = report['visual_picked'] - report['visual_random_mean']
    report['fused_gain'] = report['fused_picked'] - report['fused_random_mean']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--dataset', default='visa')
    parser.add_argument('--out-dir', default=None,
                        help='Where to write the CSVs (default: <results-dir>/<dataset>).')
    args = parser.parse_args()

    runs = load_runs(args.results_dir, args.dataset)
    if runs.empty:
        raise SystemExit(f'No --ref-check runs under {os.path.join(args.results_dir, args.dataset)}')
    out_dir = args.out_dir or os.path.join(args.results_dir, args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    cols = GROUP + ['seed', 'references', 'ref_check_mean', 'ref_check_std',
                    'auroc_visual', 'auroc_text', 'auroc']
    runs = runs.sort_values(GROUP + ['seed'])
    runs[cols].to_csv(os.path.join(out_dir, 'ref_check_runs.csv'), index=False, encoding='utf-8-sig')
    report = summarize(runs)
    report.to_csv(os.path.join(out_dir, 'ref_check_report.csv'), index=False, encoding='utf-8-sig')

    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 30)
    print('Per run (one reference choice each):')
    print(runs[cols].round(4).to_string(index=False))
    print('\nPer class:')
    show = GROUP + ['n_seeds', 'spearman_refcheck_vs_visual', 'p_value', 'picked_seed',
                    'visual_picked', 'visual_random_mean', 'visual_oracle', 'visual_gain',
                    'fused_gain']
    print(report[show].round(4).to_string(index=False))

    valid = report['spearman_refcheck_vs_visual'].dropna()
    print(f'\nClasses with a correlation (>= 3 seeds): {len(valid)}')
    if len(valid):
        print(f'  negative (supports the hypothesis): {(valid < 0).sum()} / {len(valid)}, '
              f'mean rho = {valid.mean():.3f}')
        print(f'  mean visual gain of picking the lowest ref_check: {report["visual_gain"].mean():+.4f}')
        print(f'  mean fused gain of picking the lowest ref_check:  {report["fused_gain"].mean():+.4f}')
    print(f'\nSaved {os.path.join(out_dir, "ref_check_runs.csv")} and '
          f'{os.path.join(out_dir, "ref_check_report.csv")}')


if __name__ == '__main__':
    main()
