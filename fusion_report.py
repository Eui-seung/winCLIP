"""Compare score fusions across reference choices (seeds).

Every run stores test AUROCs computed from the same visual and text scores,
so the comparison is paired:
    auroc_text               text branch only
    auroc_fusion_mean        WinCLIP's (vis + text) / 2
    auroc_fusion_zscore      each branch standardized on held-out normal train
                             images (runs with --ref-check N; extra images)
    auroc_fusion_zscore_loo  each branch standardized leave-one-out on the k
                             references themselves (runs with --shot >= 2)

--method picks the fusion compared against mean. Success criterion, fixed before
looking at the results (notes/experiment_summary.txt): the method beats mean on
average over all classes and seeds; with --max-class-drop, no class may lose
more than that on its seed average (default: no per-class condition for
zscore_loo, 0.01 for zscore).

Usage:
    python fusion_report.py --results-dir results --dataset visa
    python fusion_report.py --results-dir results --dataset visa --method zscore_loo
"""
import argparse
import glob
import json
import os

import pandas as pd

GROUP = ['class', 'shot', 'selection', 'ref_augment']
METHODS = ('zscore', 'zscore_loo')


def load_runs(results_dir, dataset, method='zscore'):
    rows = []
    pattern = os.path.join(results_dir, dataset, '*', '*', 'summary.json')
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding='utf-8') as f:
            record = json.load(f)
        if f'auroc_fusion_{method}' not in record:
            continue  # run without this fusion's calibration (or from an older version)
        rows.append(record)
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    # The --fusion flag only changes which AUROC is reported as 'auroc'; the
    # three compared values are identical for both runs of a seed.
    return runs.drop_duplicates(GROUP + ['seed']).reset_index(drop=True)


def summarize(runs, method='zscore'):
    col = f'auroc_fusion_{method}'
    runs = runs.assign(gain=runs[col] - runs['auroc_fusion_mean'])
    per_class = runs.groupby(GROUP).agg(
        n_seeds=('seed', 'nunique'),
        text=('auroc_text', 'mean'),
        mean_fusion=('auroc_fusion_mean', 'mean'),
        mean_fusion_std=('auroc_fusion_mean', 'std'),
        method_fusion=(col, 'mean'),
        method_fusion_std=(col, 'std'),
        gain=('gain', 'mean'),
        seeds_won=('gain', lambda g: int((g > 0).sum())),
    ).reset_index()
    return runs, per_class


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--dataset', default='visa')
    parser.add_argument('--out-dir', default=None, help='Default: <results-dir>/<dataset>.')
    parser.add_argument('--method', choices=METHODS, default='zscore')
    parser.add_argument('--max-class-drop', type=float, default=None,
                        help='Per-class condition of the criterion (default: 0.01 for zscore, '
                             'none for zscore_loo).')
    args = parser.parse_args()
    max_drop = args.max_class_drop
    if max_drop is None and args.method == 'zscore':
        max_drop = 0.01

    runs = load_runs(args.results_dir, args.dataset, args.method)
    if runs.empty:
        hint = '--ref-check N' if args.method == 'zscore' else '--shot >= 2'
        raise SystemExit(f'No runs with auroc_fusion_{args.method} found: run main.py with {hint}.')
    runs, per_class = summarize(runs, args.method)
    per_class = per_class.rename(columns={'method_fusion': f'{args.method}_fusion',
                                          'method_fusion_std': f'{args.method}_fusion_std'})
    columns = ['auroc_text', 'auroc_fusion_mean', f'auroc_fusion_{args.method}']

    pd.set_option('display.width', 200)
    print('Per run:')
    print(runs.sort_values(GROUP + ['seed'])[GROUP + ['seed'] + columns + ['gain']]
          .to_string(index=False, float_format='%.4f'))
    print('\nPer class (mean over seeds):')
    print(per_class.to_string(index=False, float_format='%.4f'))

    for keys, block in per_class.groupby(['shot', 'selection', 'ref_augment']):
        mean_gain = block['gain'].mean()
        worst = block.loc[block['gain'].idxmin()]
        passed = mean_gain > 0 and (max_drop is None or worst['gain'] >= -max_drop)
        print(f'\n[shot={keys[0]}, {keys[1]}, aug={keys[2]}] {len(block)} classes: '
              f'mean fusion {block["mean_fusion"].mean():.4f} -> {args.method} '
              f'{block[f"{args.method}_fusion"].mean():.4f} '
              f'(gain {mean_gain:+.4f}); text only {block["text"].mean():.4f}')
        print(f'  classes improved: {int((block["gain"] > 0).sum())} / {len(block)}; '
              f'worst class {worst["class"]} {worst["gain"]:+.4f}')
        rule = 'mean gain > 0' + ('' if max_drop is None else f', no class below -{max_drop:g}')
        print(f'  success criterion ({rule}): {"PASS" if passed else "FAIL"}')

    out_dir = args.out_dir or os.path.join(args.results_dir, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    suffix = '' if args.method == 'zscore' else f'_{args.method}'
    runs_path = os.path.join(out_dir, f'fusion_runs{suffix}.csv')
    report_path = os.path.join(out_dir, f'fusion_report{suffix}.csv')
    runs.to_csv(runs_path, index=False, encoding='utf-8-sig')
    per_class.to_csv(report_path, index=False, encoding='utf-8-sig')
    print(f"\nSaved {runs_path} and {report_path}")


if __name__ == '__main__':
    main()
