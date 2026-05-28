#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import subprocess
import sys
from pathlib import Path

MODELS = [
    'sarimax', 'mice', 'knn', 'random_forest',
    'rnn', 'lstm', 'grin', 'gain', 'transformer'
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config_dir', default='configs')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--script', default=None, help='Path to benchmark_baselines.py; default is package root/benchmark_baselines.py')
    ap.add_argument('--models', nargs='*', default=MODELS)
    ap.add_argument('--eval_only', action='store_true')
    args = ap.parse_args()
    here = Path(__file__).resolve().parents[1]
    script = Path(args.script) if args.script else here / 'benchmark_baselines.py'
    cfg_dir = Path(args.config_dir)
    if not cfg_dir.is_absolute():
        cfg_dir = here / cfg_dir
    for m in args.models:
        cfg = cfg_dir / f'{m}.yaml'
        if not cfg.exists():
            print(f'[SKIP] config not found: {cfg}')
            continue
        cmd = [args.python, str(script), '--config', str(cfg)]
        if args.eval_only:
            cmd.append('--eval_only')
        print('='*100)
        print('[RUN]', ' '.join(cmd))
        print('='*100)
        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            print(f'[ERROR] model={m} failed with code={ret.returncode}')
        else:
            print(f'[DONE] model={m}')

if __name__ == '__main__':
    main()
