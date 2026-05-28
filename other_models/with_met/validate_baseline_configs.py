# -*- coding: utf-8 -*-
from pathlib import Path
import importlib.util
import sys


ROOT = Path("/home/fanyunkai/FYK_Saits_feature/other_models/benchmark_baselines_package")
ALLOWED_OUTPUT_ROOT = Path("/home/fanyunkai/FYK_Saits_feature/other_models").resolve()


def load_module():
    path = ROOT / "benchmark_baselines.py"
    spec = importlib.util.spec_from_file_location("benchmark_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    mod = load_module()
    configs = sorted((ROOT / "seed_configs").glob("*.yaml"))
    if len(configs) != 36:
        raise RuntimeError(f"Expected 36 seed configs, found {len(configs)}")

    for cfg_path in configs:
        cfg = mod.load_yaml(cfg_path)
        out_dir = Path(cfg["OUTPUT_DIR"]).resolve()
        if ALLOWED_OUTPUT_ROOT not in [out_dir, *out_dir.parents]:
            raise RuntimeError(f"OUTPUT_DIR outside other_models: {cfg_path} -> {out_dir}")
        mod.load_data_bundle(cfg)
        print("[VALID]", cfg_path.name)

    print(f"Validated {len(configs)} configs")


if __name__ == "__main__":
    main()
