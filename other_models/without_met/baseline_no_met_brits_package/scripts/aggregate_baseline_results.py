#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for f in root.glob('*/seed*/results/test_metrics_by_length.csv'):
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        parts = f.parts
        # .../root/model/seed/results/file
        model = f.parents[2].name
        seed = f.parents[1].name.replace('seed', '')
        df['model'] = model
        df['seed'] = seed
        df['source_file'] = str(f)
        rows.append(df)
    if not rows:
        raise FileNotFoundError(f'No test_metrics_by_length.csv found under {root}')
    all_df = pd.concat(rows, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out, index=False, encoding='utf-8-sig')
    mean_cols = [c for c in ['loss','mae','rmse','r2','nse','count'] if c in all_df.columns]
    summary = all_df.groupby(['model','block_length'], as_index=False)[mean_cols].mean()
    summary.to_csv(out.with_name(out.stem + '_mean.csv'), index=False, encoding='utf-8-sig')
    print('[SAVE]', out)
    print('[SAVE]', out.with_name(out.stem + '_mean.csv'))

if __name__ == '__main__':
    main()
