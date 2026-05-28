# -*- coding: utf-8 -*-
from pathlib import Path

import yaml


ROOT = Path("/home/fanyunkai/FYK_Saits_feature/other_models/without_met/baseline_no_met_brits_package")
RESULT_ROOT = "/home/fanyunkai/FYK_Saits_feature/other_models/without_met/baseline_no_met_results"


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
    old_templates = [
        "/home/fanyunkai/FYK_Saits_feature/baseline_benchmark_results/{model}/seed{seed}/results",
        "/home/fanyunkai/FYK_Saits_feature/baseline_no_met_results/{model}/seed{seed}/results",
    ]
    for old in old_templates:
        text = text.replace(old, f"{RESULT_ROOT}/{{model}}/seed{{seed}}/results")
    script.write_text(text, encoding="utf-8")
    print("[PATCH SCRIPT]", script)


if __name__ == "__main__":
    main()
