#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate four-seed configs for all baselines from configs/*.yaml."""
import argparse
from pathlib import Path
import yaml

SEEDS = [42, 2024, 3407, 5051]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config_dir', default='configs')
    ap.add_argument('--out_dir', default='seed_configs')
    ap.add_argument('--seeds', nargs='*', type=int, default=SEEDS)
    args = ap.parse_args()
    here = Path(__file__).resolve().parents[1]
    cfg_dir = Path(args.config_dir)
    if not cfg_dir.is_absolute(): cfg_dir = here / cfg_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute(): out_dir = here / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg_path in cfg_dir.glob('*.yaml'):
        if cfg_path.name.startswith('_'):
            continue
        obj = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        c = obj.get('BENCHMARK_BASELINE_training', obj)
        model = c['MODEL_NAME']
        for seed in args.seeds:
            obj2 = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
            c2 = obj2.get('BENCHMARK_BASELINE_training', obj2)
            c2['SEED'] = seed
            c2['OUTPUT_DIR'] = f'/home/fanyunkai/FYK_Saits_feature/other_models/without_met/baseline_no_met_results/{model}/seed{seed}/results'
            out = out_dir / f'{model}_seed{seed}.yaml'
            out.write_text(yaml.safe_dump(obj2, allow_unicode=True, sort_keys=False), encoding='utf-8')
            print('[SAVE]', out)

if __name__ == '__main__':
    main()
