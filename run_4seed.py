#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import copy
import yaml
import subprocess
from pathlib import Path


# ============================================================
# 1. 需要你确认的路径
# ============================================================

# 你的基础 config，只保留一份即可
BASE_CONFIG = "/home/fanyunkai/FYK_Saits_feature/saits_1_baseline_configs.yaml"

# 你的纯 SAITS 训练代码，只保留一份即可
TRAIN_SCRIPT = "/home/fanyunkai/FYK_Saits_feature/saits_model/saits_1_baseline.py"

# Python 环境
PYTHON_BIN = "/home/fanyunkai/.conda/envs/tf_env_gpu/bin/python"

# 四个 seed 的总输出目录
EXP_ROOT = "/home/fanyunkai/FYK_Saits_feature/赣江/saits_1_baseline"

# 四个随机种子
SEEDS = [42, 2024, 3407, 5051]

# 先设成 1：自动一个接一个跑，最稳，不容易爆显存
MAX_PARALLEL = 4

# 使用哪张 GPU
CUDA_DEVICE = "0"


# ============================================================
# 2. 工具函数
# ============================================================

def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            obj,
            f,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )


def make_seed_config(base_cfg: dict, seed: int) -> dict:
    """
    基于 base config 自动生成某个 seed 的 config。

    设计原则：
    1. SEED 不同：模型初始化、DataLoader shuffle 不同；
    2. train_block_seed 不同：训练阶段人工缺失位置不同；
    3. val/test seed 固定：四个 seed 在同一验证/测试缺失位置上比较；
    4. OUTPUT_DIR 不同：避免结果互相覆盖。
    """
    cfg = copy.deepcopy(base_cfg)

    if "SAITS_BASELINE_training" not in cfg:
        raise KeyError("base config 里没有 SAITS_BASELINE_training，请检查 YAML 顶层名称。")

    c = cfg["SAITS_BASELINE_training"]

    if "block_masking" not in c:
        raise KeyError("SAITS_BASELINE_training 下面没有 block_masking，请检查 config。")

    block = c["block_masking"]

    # 模型随机种子
    c["SEED"] = int(seed)

    # 训练 mask 随 seed 改变
    block["train_block_seed"] = int(seed) + 1000

    # 验证和测试固定，便于公平比较
    block["val_block_seed"] = 202
    block["test_block_seed"] = 303
    c["TEST_EVAL_BLOCK_SEED"] = 5051

    # 每个 seed 单独输出目录
    c["OUTPUT_DIR"] = str(Path(EXP_ROOT) / f"seed{seed}" / "results")

    return cfg


def launch_one(seed: int, config_path: Path, log_path: Path):
    env = os.environ.copy()
    env["CONFIG_PATH"] = str(config_path)
    env["CUDA_VISIBLE_DEVICES"] = CUDA_DEVICE

    log_f = open(log_path, "w", encoding="utf-8")

    print("=" * 80, flush=True)
    print(f"[LAUNCH] seed = {seed}", flush=True)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[LOG]    {log_path}", flush=True)
    print("=" * 80, flush=True)

    p = subprocess.Popen(
        [PYTHON_BIN, TRAIN_SCRIPT],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )

    return p, log_f


# ============================================================
# 3. 主程序
# ============================================================

def main():
    base_cfg = load_yaml(BASE_CONFIG)

    run_root = Path(EXP_ROOT)
    config_dir = run_root / "seed_configs"
    log_dir = run_root / "logs"

    config_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    pending = []

    for seed in SEEDS:
        seed_cfg = make_seed_config(base_cfg, seed)

        config_path = config_dir / f"saits_seed{seed}.yaml"
        log_path = log_dir / f"seed{seed}.log"

        save_yaml(seed_cfg, config_path)
        pending.append((seed, config_path, log_path))

    print("[INFO] 已生成 4 个 seed config：", flush=True)
    for seed, config_path, _ in pending:
        print(f"  seed{seed}: {config_path}", flush=True)

    jobs = []

    while pending or jobs:
        # 启动新任务
        while pending and len(jobs) < MAX_PARALLEL:
            seed, config_path, log_path = pending.pop(0)
            p, log_f = launch_one(seed, config_path, log_path)
            jobs.append((seed, p, log_f))

        # 检查任务状态
        alive = []
        for seed, p, log_f in jobs:
            ret = p.poll()

            if ret is None:
                alive.append((seed, p, log_f))
            else:
                log_f.close()

                if ret == 0:
                    print(f"[DONE] seed={seed} finished successfully.", flush=True)
                else:
                    print(f"[ERROR] seed={seed} failed with return code {ret}.", flush=True)
                    print(f"        请查看日志：{Path(EXP_ROOT) / 'logs' / f'seed{seed}.log'}", flush=True)

        jobs = alive

        if pending or jobs:
            time.sleep(10)

    print("=" * 80, flush=True)
    print("[ALL DONE] 四个 seed 全部运行结束。", flush=True)
    print(f"[RESULT ROOT] {EXP_ROOT}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()