# -*- coding: utf-8 -*-
from pathlib import Path

import yaml


ROOT = Path("/home/fanyunkai/FYK_Saits_feature/other_models/benchmark_baselines_package")
RESULT_ROOT = "/home/fanyunkai/FYK_Saits_feature/other_models/baseline_benchmark_results"


def main():
    for cfg_path in (ROOT / "configs").glob("*.yaml"):
        obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        section = obj.get("BENCHMARK_BASELINE_training", obj)
        model = section.get("MODEL_NAME", "rnn")
        seed = int(section.get("SEED", 42))
        section["OUTPUT_DIR"] = f"{RESULT_ROOT}/{model}/seed{seed}/results"
        cfg_path.write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print("[PATCH CONFIG]", cfg_path)

    script = ROOT / "scripts" / "make_seed_configs.py"
    text = script.read_text(encoding="utf-8")
    old = "/home/fanyunkai/FYK_Saits_feature/baseline_benchmark_results/{model}/seed{seed}/results"
    new = "/home/fanyunkai/FYK_Saits_feature/other_models/baseline_benchmark_results/{model}/seed{seed}/results"
    if old in text:
        text = text.replace(old, new)
        script.write_text(text, encoding="utf-8")
        print("[PATCH SCRIPT]", script)
    else:
        print("[WARN] old output template not found in make_seed_configs.py")


if __name__ == "__main__":
    main()
