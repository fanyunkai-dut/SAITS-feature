# -*- coding: utf-8 -*-
from pathlib import Path
import importlib.util
import sys


ROOT = Path("/home/fanyunkai/FYK_Saits_feature/other_models/without_met/baseline_no_met_brits_package")
ALLOWED_OUTPUT_ROOT = Path("/home/fanyunkai/FYK_Saits_feature/other_models/without_met").resolve()


def load_module():
    path = ROOT / "benchmark_baselines.py"
    spec = importlib.util.spec_from_file_location("benchmark_baselines_no_met", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    mod = load_module()
    configs = sorted((ROOT / "seed_configs").glob("*.yaml"))
    if len(configs) != 32:
        raise RuntimeError(f"Expected 32 seed configs, found {len(configs)}")

    for cfg_path in configs:
        cfg = mod.load_yaml(cfg_path)
        out_dir = Path(cfg["OUTPUT_DIR"]).resolve()
        if ALLOWED_OUTPUT_ROOT not in [out_dir, *out_dir.parents]:
            raise RuntimeError(f"OUTPUT_DIR outside without_met: {cfg_path} -> {out_dir}")
        if cfg.get("USE_MET_FEATURES", True):
            raise RuntimeError(f"USE_MET_FEATURES must be false: {cfg_path}")
        if cfg.get("meteorological_feature_names"):
            raise RuntimeError(f"meteorological_feature_names must be empty: {cfg_path}")

        bundle = mod.load_data_bundle(cfg)
        if bundle.met_std is not None:
            raise RuntimeError(f"met_std should be None for no-met config: {cfg_path}")
        print("[VALID]", cfg_path.name)

    print(f"Validated {len(configs)} configs")


if __name__ == "__main__":
    main()
