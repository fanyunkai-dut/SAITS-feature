#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pure SAITS + indicator-level upstream residual + indicator-level downstream residual
+ indicator-level meteorological residual, with optional three-source fusion gate.

This file is used for the new spatial-meteorological source fusion experiments:
1) simple addition: x = x_saits + C_up + C_down + C_met
2) sigmoid source gate: x = x_saits + sigmoid_up*C_up + sigmoid_down*C_down + sigmoid_met*C_met
3) scale source gate: x = x_saits + scale_up*C_up + scale_down*C_down + scale_met*C_met

Adjacency convention used here follows the confirmed matrix semantics:
- A[target, upstream] = 1 means the column station is upstream of the row station.
- Therefore set UPSTREAM_ADJ_IS_SOURCE_TO_TARGET: false.
- Upstream neighbors of station i: A[i, :] > 0.
- Downstream neighbors of station i: A[:, i] > 0.

The SAITS backbone remains pure: no time embedding, no static features, no station embedding,
no GAT. Gap features are used only by the optional source fusion gate.
"""

import os
import csv
import json
import math
import random
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 0. Config
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用的设备: {device}", flush=True)

CONFIG_PATH = os.environ.get("CONFIG_PATH", "saits_6.3_气象和上下游调节门控_configs.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config_all = yaml.safe_load(f)

cfg = config_all.get("WQ_UP_DOWN_RESIDUAL_SAITS_training")
if cfg is None:
    raise KeyError("配置文件顶层必须包含 WQ_UP_DOWN_RESIDUAL_SAITS_training")

DATA_PATH = cfg.get("DATA_PATH")
FEATURE_NAMES_PATH = cfg.get("FEATURE_NAMES_PATH")
ADJ_PATH = cfg.get("ADJ_PATH")
OUTPUT_DIR = cfg.get("OUTPUT_DIR")

SEQ_LEN = int(cfg.get("SEQ_LEN", 512))
WINDOW_STRIDE = int(cfg.get("WINDOW_STRIDE", 12))
BATCH_SIZE = int(cfg.get("BATCH_SIZE", 4))
D_MODEL = int(cfg.get("D_MODEL", 128))
N_HEAD = int(cfg.get("N_HEAD", 4))
N_LAYERS = int(cfg.get("N_LAYERS", 2))
D_FF = int(cfg.get("D_FF", 256))
DROPOUT = float(cfg.get("DROPOUT", 0.1))
LEARNING_RATE = float(cfg.get("LEARNING_RATE", 1e-3))
WEIGHT_DECAY = float(cfg.get("WEIGHT_DECAY", 1e-4))
PATIENCE = int(cfg.get("PATIENCE", 10))
MAX_EPOCHS = int(cfg.get("MAX_EPOCHS", 100))
TRAIN_RATIO = float(cfg.get("TRAIN_RATIO", 0.7))
VAL_RATIO = float(cfg.get("VAL_RATIO", 0.15))
TEST_RATIO = float(cfg.get("TEST_RATIO", 0.15))
SEED = int(cfg.get("SEED", 42))
NUM_WORKERS = int(cfg.get("NUM_WORKERS", 4))
PERSISTENT_WORKERS = bool(cfg.get("PERSISTENT_WORKERS", True))

MASK_SUFFIX = cfg.get("MASK_SUFFIX", "_mask")
DT_SUFFIX = cfg.get("DT_SUFFIX", "_dt")

TARGET_NAMES = cfg.get("target_names", ["总氮", "总磷", "水温", "pH", "溶解氧"])
TARGET_UNITS = cfg.get("target_units", {
    "总氮": "mg/L",
    "总磷": "mg/L",
    "水温": "℃",
    "pH": "",
    "溶解氧": "mg/L",
})

# Pure upstream ablation: no time/static/station/gap context in the SAITS backbone.
TIME_FEATURE_NAMES: List[str] = []
STATIC_FEATURE_NAMES: List[str] = []
USE_STATION_ID_EMBEDDING = False
USE_CALENDAR_TIME_EMBEDDING = False
OBS_RECON_LOSS_WEIGHT = float(cfg.get("OBS_RECON_LOSS_WEIGHT", 0.0))

# Upstream branch settings.
USE_UPSTREAM_BRANCH = bool(cfg.get("USE_UPSTREAM_BRANCH", True))
UPSTREAM_ADJ_IS_SOURCE_TO_TARGET = bool(cfg.get("UPSTREAM_ADJ_IS_SOURCE_TO_TARGET", True))
UPSTREAM_EXCLUDE_SELF = bool(cfg.get("UPSTREAM_EXCLUDE_SELF", True))
UPSTREAM_N_HEAD = int(cfg.get("UPSTREAM_N_HEAD", N_HEAD))
UPSTREAM_N_LAYERS = int(cfg.get("UPSTREAM_N_LAYERS", 1))
UPSTREAM_D_FF = int(cfg.get("UPSTREAM_D_FF", D_FF))
UPSTREAM_DROPOUT = float(cfg.get("UPSTREAM_DROPOUT", DROPOUT))
UPSTREAM_RESIDUAL_ALPHA_INIT = float(cfg.get("UPSTREAM_RESIDUAL_ALPHA_INIT", 0.1))
UPSTREAM_RESIDUAL_ZERO_INIT = bool(cfg.get("UPSTREAM_RESIDUAL_ZERO_INIT", True))
# same_indicator: correction for indicator f is zero when upstream indicator f is unavailable.
# any_indicator: correction is allowed as long as at least one upstream indicator is available at that time.
UPSTREAM_HARD_AVAIL_MODE = str(cfg.get("UPSTREAM_HARD_AVAIL_MODE", "same_indicator"))

# Downstream branch settings. It uses the opposite direction of upstream under the same adjacency convention.
USE_DOWNSTREAM_BRANCH = bool(cfg.get("USE_DOWNSTREAM_BRANCH", True))
DOWNSTREAM_N_HEAD = int(cfg.get("DOWNSTREAM_N_HEAD", UPSTREAM_N_HEAD))
DOWNSTREAM_N_LAYERS = int(cfg.get("DOWNSTREAM_N_LAYERS", UPSTREAM_N_LAYERS))
DOWNSTREAM_D_FF = int(cfg.get("DOWNSTREAM_D_FF", UPSTREAM_D_FF))
DOWNSTREAM_DROPOUT = float(cfg.get("DOWNSTREAM_DROPOUT", UPSTREAM_DROPOUT))
DOWNSTREAM_RESIDUAL_ALPHA_INIT = float(cfg.get("DOWNSTREAM_RESIDUAL_ALPHA_INIT", UPSTREAM_RESIDUAL_ALPHA_INIT))
DOWNSTREAM_RESIDUAL_ZERO_INIT = bool(cfg.get("DOWNSTREAM_RESIDUAL_ZERO_INIT", UPSTREAM_RESIDUAL_ZERO_INIT))
DOWNSTREAM_HARD_AVAIL_MODE = str(cfg.get("DOWNSTREAM_HARD_AVAIL_MODE", UPSTREAM_HARD_AVAIL_MODE))

# Meteorological residual branch settings. This branch is independent of the SAITS backbone and
# performs target-specific residual correction only.
DEFAULT_METEOROLOGICAL_FEATURE_NAMES = [
    "P4", "P12", "P24", "P72", "Imax24", "API72",
    "T_now", "T24_mean", "SWD24_mean", "Wind24_mean", "SWD_now",
]
METEOROLOGICAL_FEATURE_NAMES = cfg.get("meteorological_feature_names", [])
USE_MET_BRANCH = bool(cfg.get("USE_MET_BRANCH", False))
MET_N_HEAD = int(cfg.get("MET_N_HEAD", N_HEAD))
MET_N_LAYERS = int(cfg.get("MET_N_LAYERS", 1))
MET_D_FF = int(cfg.get("MET_D_FF", D_FF))
MET_DROPOUT = float(cfg.get("MET_DROPOUT", DROPOUT))
MET_RESIDUAL_ALPHA_INIT = float(cfg.get("MET_RESIDUAL_ALPHA_INIT", 0.1))
MET_RESIDUAL_ZERO_INIT = bool(cfg.get("MET_RESIDUAL_ZERO_INIT", True))

# Three-source fusion gate settings: upstream / downstream / meteorology.
# SOURCE_GATE_TYPE:
#   none    -> simple addition, all source multipliers are 1.
#   sigmoid -> multiplier = sigmoid(logits), range [0, 1], initial 0.5 if bias=0.
#   scale   -> multiplier = SOURCE_GATE_SCALE_MAX * sigmoid(logits), range [0, SOURCE_GATE_SCALE_MAX].
#              With max=2 and bias=0, initial multiplier=1, i.e. starts from simple addition.
SOURCE_GATE_TYPE = str(cfg.get("SOURCE_GATE_TYPE", "none")).lower()
USE_SOURCE_RELIABILITY_GATE = bool(cfg.get("USE_SOURCE_RELIABILITY_GATE", SOURCE_GATE_TYPE in ["sigmoid", "scale"]))
SOURCE_GATE_USE_GAP = bool(cfg.get("SOURCE_GATE_USE_GAP", True))
SOURCE_GATE_USE_UP_AVAIL = bool(cfg.get("SOURCE_GATE_USE_UP_AVAIL", True))
SOURCE_GATE_USE_DOWN_AVAIL = bool(cfg.get("SOURCE_GATE_USE_DOWN_AVAIL", True))
SOURCE_GATE_DROPOUT = float(cfg.get("SOURCE_GATE_DROPOUT", DROPOUT))
SOURCE_GATE_HIDDEN_DIM = int(cfg.get("SOURCE_GATE_HIDDEN_DIM", D_MODEL))
SOURCE_GATE_SCALE_MAX = float(cfg.get("SOURCE_GATE_SCALE_MAX", 2.0))
SOURCE_GATE_INIT_BIAS = float(cfg.get("SOURCE_GATE_INIT_BIAS", 0.0))
if SOURCE_GATE_TYPE not in ["none", "sigmoid", "scale"]:
    raise ValueError(f"SOURCE_GATE_TYPE 必须为 none/sigmoid/scale，当前为: {SOURCE_GATE_TYPE}")

block_cfg = cfg.get("block_masking", {})
TRAIN_BLOCK_LENGTHS = [int(x) for x in block_cfg.get("train_block_lengths", [6, 18, 42, 84, 126, 168, 210, 252])]
TRAIN_NUM_BLOCKS_PER_SAMPLE = int(block_cfg.get("train_num_blocks_per_sample", 1))
TRAIN_BLOCK_SEED = int(block_cfg.get("train_block_seed", 42))
VAL_BLOCK_LENGTHS = [int(x) for x in block_cfg.get("val_block_lengths", TRAIN_BLOCK_LENGTHS)]
VAL_NUM_BLOCKS_PER_SAMPLE = int(block_cfg.get("val_num_blocks_per_sample", 1))
VAL_BLOCK_SEED = int(block_cfg.get("val_block_seed", 202))
TEST_BLOCK_LENGTHS = [int(x) for x in block_cfg.get("test_block_lengths", VAL_BLOCK_LENGTHS)]
TEST_NUM_BLOCKS_PER_SAMPLE = int(block_cfg.get("test_num_blocks_per_sample", VAL_NUM_BLOCKS_PER_SAMPLE))
TEST_BLOCK_SEED = int(block_cfg.get("test_block_seed", 303))
MASK_MODE = block_cfg.get("mask_mode", "all_targets")
MIN_WINDOW_OBSERVED_RATIO = float(block_cfg.get("min_window_observed_ratio", 0.8))
ALLOW_FALLBACK_SHORTER = bool(block_cfg.get("allow_fallback_shorter", False))
MIN_CONTEXT_BY_LENGTH = block_cfg.get("min_context_by_length", {6: 12, 18: 24, 42: 48, 84: 72, 126: 72, 168: 72, 210: 72, 252: 72})
MIN_CONTEXT_BY_LENGTH = {int(k): int(v) for k, v in MIN_CONTEXT_BY_LENGTH.items()}
for _length, _ctx in {6: 12, 18: 24, 42: 48, 84: 72, 126: 72, 168: 72, 210: 72, 252: 72}.items():
    MIN_CONTEXT_BY_LENGTH.setdefault(int(_length), int(_ctx))

TEST_EVAL_BLOCK_LENGTHS = [int(x) for x in cfg.get("TEST_EVAL_BLOCK_LENGTHS", [6, 18, 42, 84, 126, 168, 210, 252])]
TEST_EVAL_BLOCK_SEED = int(cfg.get("TEST_EVAL_BLOCK_SEED", 5051))
MAX_SCATTER_POINTS_PER_TARGET = int(cfg.get("MAX_SCATTER_POINTS_PER_TARGET", 20000))
EVAL_IN_ORIGINAL_SCALE = bool(cfg.get("EVAL_IN_ORIGINAL_SCALE", False))

if DATA_PATH is None:
    raise ValueError("DATA_PATH 不能为空")
if FEATURE_NAMES_PATH is None:
    raise ValueError("FEATURE_NAMES_PATH 不能为空")
if OUTPUT_DIR is None:
    raise ValueError("OUTPUT_DIR 不能为空")
if (USE_UPSTREAM_BRANCH or USE_DOWNSTREAM_BRANCH) and ADJ_PATH is None:
    raise ValueError("USE_UPSTREAM_BRANCH/USE_DOWNSTREAM_BRANCH=True 时 ADJ_PATH 不能为空")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("========== 当前 SAITS + 上下游 + 气象 源融合配置 =========", flush=True)
print(f"CONFIG_PATH: {CONFIG_PATH}")
print(f"DATA_PATH: {DATA_PATH}")
print(f"FEATURE_NAMES_PATH: {FEATURE_NAMES_PATH}")
print(f"ADJ_PATH: {ADJ_PATH}")
print(f"OUTPUT_DIR: {OUTPUT_DIR}")
print(f"SEQ_LEN: {SEQ_LEN}, WINDOW_STRIDE: {WINDOW_STRIDE}, BATCH_SIZE: {BATCH_SIZE}")
print(f"D_MODEL: {D_MODEL}, N_HEAD: {N_HEAD}, N_LAYERS: {N_LAYERS}, D_FF: {D_FF}")
print(f"TARGET_NAMES: {TARGET_NAMES}")
print(f"USE_UPSTREAM_BRANCH: {USE_UPSTREAM_BRANCH}")
print(f"USE_DOWNSTREAM_BRANCH: {USE_DOWNSTREAM_BRANCH}")
print(f"UPSTREAM_ADJ_IS_SOURCE_TO_TARGET: {UPSTREAM_ADJ_IS_SOURCE_TO_TARGET}")
print(f"UPSTREAM_EXCLUDE_SELF: {UPSTREAM_EXCLUDE_SELF}")
print(f"UPSTREAM_HARD_AVAIL_MODE: {UPSTREAM_HARD_AVAIL_MODE}")
print(f"DOWNSTREAM_HARD_AVAIL_MODE: {DOWNSTREAM_HARD_AVAIL_MODE}")
print(f"USE_MET_BRANCH: {USE_MET_BRANCH}")
print(f"METEOROLOGICAL_FEATURE_NAMES: {METEOROLOGICAL_FEATURE_NAMES}")
print(f"SOURCE_GATE_TYPE: {SOURCE_GATE_TYPE}")
print(f"USE_SOURCE_RELIABILITY_GATE: {USE_SOURCE_RELIABILITY_GATE}")
print(f"SOURCE_GATE_USE_GAP: {SOURCE_GATE_USE_GAP}, SOURCE_GATE_USE_UP_AVAIL: {SOURCE_GATE_USE_UP_AVAIL}, SOURCE_GATE_USE_DOWN_AVAIL: {SOURCE_GATE_USE_DOWN_AVAIL}")
print(f"SOURCE_GATE_INIT_BIAS: {SOURCE_GATE_INIT_BIAS}")
print(f"TRAIN_BLOCK_LENGTHS: {TRAIN_BLOCK_LENGTHS}")
print(f"TEST_EVAL_BLOCK_LENGTHS: {TEST_EVAL_BLOCK_LENGTHS}")
print(f"MIN_CONTEXT_BY_LENGTH: {MIN_CONTEXT_BY_LENGTH}")
print(f"ALLOW_FALLBACK_SHORTER: {ALLOW_FALLBACK_SHORTER}")
print(f"EVAL_IN_ORIGINAL_SCALE: {EVAL_IN_ORIGINAL_SCALE}")
print("====================================================", flush=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


set_seed(SEED)


# ============================================================
# 1. Utilities
# ============================================================

def load_feature_names(path: str) -> List[str]:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, (list, tuple)):
        return list(obj)
    if isinstance(obj, dict):
        for key in ["feature_names", "features", "columns", "names"]:
            if key in obj:
                return list(obj[key])
        if all(isinstance(k, int) for k in obj.keys()):
            return [obj[i] for i in sorted(obj.keys())]
        if all(isinstance(v, int) for v in obj.values()):
            return [k for k, _ in sorted(obj.items(), key=lambda kv: kv[1])]
    raise ValueError(f"无法从 {path} 解析 feature_names，实际类型：{type(obj)}")


def get_indices(feature_names: Sequence[str], wanted: Sequence[str], group_name: str) -> List[int]:
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    missing = [name for name in wanted if name not in name_to_idx]
    if missing:
        raise ValueError(f"{group_name} 中这些特征名不在 feature_names.pkl 里：{missing}")
    return [name_to_idx[name] for name in wanted]


def get_optional_indices(feature_names: Sequence[str], wanted: Sequence[str]) -> Tuple[List[int], List[str]]:
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    idx, found = [], []
    for name in wanted:
        if name in name_to_idx:
            idx.append(name_to_idx[name])
            found.append(name)
    return idx, found


def robust_std(x: np.ndarray, axis=None, keepdims=False, eps: float = 1e-6) -> np.ndarray:
    s = np.nanstd(x, axis=axis, keepdims=keepdims)
    return np.where(s < eps, 1.0, s)


def split_by_time(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = arr.shape[0]
    n_train = int(T * TRAIN_RATIO)
    n_val = int(T * VAL_RATIO)
    train = arr[:n_train]
    val = arr[n_train:n_train + n_val]
    test = arr[n_train + n_val:]
    return train, val, test


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum()
    if denom.item() < 1.0:
        return pred.sum() * 0.0
    return (((pred - target) ** 2) * mask).sum() / denom.clamp_min(1.0)


def finalize_metric_sums(total_abs: float, total_sq: float, total_y: float, total_y2: float, total_count: int) -> Dict[str, float]:
    if total_count <= 0:
        return {"loss": float("nan"), "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "nse": float("nan")}
    mse = total_sq / max(total_count, 1)
    mae = total_abs / max(total_count, 1)
    rmse = math.sqrt(mse)
    sst = total_y2 - (total_y * total_y) / max(total_count, 1)
    if sst <= 1e-12:
        r2 = float("nan")
        nse = float("nan")
    else:
        r2 = 1.0 - total_sq / sst
        nse = 1.0 - total_sq / sst
    return {"loss": mse, "mae": mae, "rmse": rmse, "r2": r2, "nse": nse}


def compute_metrics_np(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = int(y_true.size)
    if n == 0:
        return {"loss": float("nan"), "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "nse": float("nan"), "count": 0}
    err = y_pred - y_true
    sse = float(np.sum(err ** 2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if sst <= 1e-12:
        r2 = float("nan")
        nse = float("nan")
    else:
        r2 = 1.0 - sse / sst
        nse = 1.0 - sse / sst
    return {"loss": sse / n, "mae": mae, "rmse": rmse, "r2": r2, "nse": nse, "count": n}


def safe_filename(name: str) -> str:
    keep = []
    for ch in str(name):
        if ch.isalnum() or ch in ("_", "-", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def move_batch(batch: Dict[str, torch.Tensor], dev: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


def load_adjacency(path: str, num_stations: int) -> np.ndarray:
    """Robustly load a station adjacency matrix from csv."""
    try:
        import pandas as pd
        df = pd.read_csv(path, header=None)
        arr = df.apply(lambda col: np.asarray(col), axis=0)
        mat = pd.read_csv(path, header=None).apply(lambda s: pd.to_numeric(s, errors="coerce"))
        # Drop all-NaN rows/cols caused by headers/index labels.
        mat = mat.dropna(axis=0, how="all").dropna(axis=1, how="all")
        a = mat.values.astype(np.float32)
    except Exception:
        a = np.genfromtxt(path, delimiter=",", dtype=np.float32)
        if a.ndim == 1:
            raise ValueError(f"ADJ_PATH 无法解析成二维矩阵: {path}")
        # Drop rows/cols that are all nan.
        a = a[~np.all(np.isnan(a), axis=1)]
        a = a[:, ~np.all(np.isnan(a), axis=0)]
        a = np.nan_to_num(a, nan=0.0).astype(np.float32)

    # If an index/header row or col remains, try to align to num_stations.
    if a.shape == (num_stations, num_stations):
        out = a
    elif a.shape[0] >= num_stations and a.shape[1] >= num_stations:
        # Prefer the last SxS numeric block; works for csv with first row/col labels.
        out = a[-num_stations:, -num_stations:]
    else:
        raise ValueError(f"邻接矩阵 shape={a.shape}，无法匹配站点数 S={num_stations}")
    out = np.nan_to_num(out, nan=0.0).astype(np.float32)
    return (out > 0).astype(np.float32)


def build_upstream_indices(adj: np.ndarray, source_to_target: bool, exclude_self: bool) -> List[np.ndarray]:
    S = adj.shape[0]
    indices: List[np.ndarray] = []
    for target in range(S):
        if source_to_target:
            # adj[source, target] = 1 means source is upstream of target.
            ups = np.where(adj[:, target] > 0.5)[0]
        else:
            # adj[target, source] = 1 means source is upstream of target.
            ups = np.where(adj[target, :] > 0.5)[0]
        if exclude_self:
            ups = ups[ups != target]
        indices.append(ups.astype(np.int64))
    return indices


def build_downstream_indices(adj: np.ndarray, source_to_target: bool, exclude_self: bool) -> List[np.ndarray]:
    """Build downstream neighbors using the opposite direction of upstream.

    If source_to_target=True:
        adj[source, target] = 1 means source is upstream of target.
        Therefore downstream neighbors of station target are columns where adj[target, downstream] = 1.
    If source_to_target=False:
        adj[target, source] = 1 means source is upstream of target.
        Therefore downstream neighbors of station target are rows where adj[downstream, target] = 1.
    """
    S = adj.shape[0]
    indices: List[np.ndarray] = []
    for target in range(S):
        if source_to_target:
            downs = np.where(adj[target, :] > 0.5)[0]
        else:
            downs = np.where(adj[:, target] > 0.5)[0]
        if exclude_self:
            downs = downs[downs != target]
        indices.append(downs.astype(np.int64))
    return indices


# ============================================================
# 2. Data preparation
# ============================================================

class PreparedArrays:
    def __init__(
        self,
        target_true_std: np.ndarray,
        m_orig: np.ndarray,
        met_std: np.ndarray,
        target_mean: np.ndarray,
        target_std_val: np.ndarray,
        met_mean: np.ndarray,
        met_std_val: np.ndarray,
        feature_names: List[str],
        upstream_indices: List[np.ndarray],
        downstream_indices: List[np.ndarray],
        adj: Optional[np.ndarray],
    ):
        self.target_true_std = target_true_std
        self.m_orig = m_orig
        self.met_std = met_std
        self.target_mean = target_mean
        self.target_std_val = target_std_val
        self.met_mean = met_mean
        self.met_std_val = met_std_val
        self.feature_names = feature_names
        self.upstream_indices = upstream_indices
        self.downstream_indices = downstream_indices
        self.adj = adj


def prepare_arrays() -> PreparedArrays:
    data = np.load(DATA_PATH).astype(np.float32)
    if data.ndim == 2:
        data = data[:, None, :]
    if data.ndim != 3:
        raise ValueError(f"preprocessed_data.npy 需要是 [T,S,F] 或 [T,F]，实际 shape={data.shape}")

    T, S, F_all = data.shape
    feature_names = load_feature_names(FEATURE_NAMES_PATH)
    if len(feature_names) != F_all:
        raise ValueError(f"feature_names 数量 {len(feature_names)} 与 data 最后一维 {F_all} 不一致")

    target_idx = get_indices(feature_names, TARGET_NAMES, "target_names")
    met_idx = get_indices(feature_names, METEOROLOGICAL_FEATURE_NAMES, "meteorological_feature_names") if (USE_MET_BRANCH and METEOROLOGICAL_FEATURE_NAMES) else []
    target_raw = data[:, :, target_idx].astype(np.float32)

    mask_idx, found_mask_names = get_optional_indices(feature_names, [name + MASK_SUFFIX for name in TARGET_NAMES])
    if len(mask_idx) == len(TARGET_NAMES):
        m_orig = (data[:, :, mask_idx] > 0.5).astype(np.float32)
        print(f"[INFO] 使用 mask 列构造 M_orig: {found_mask_names}", flush=True)
    else:
        m_orig = np.isfinite(target_raw).astype(np.float32)
        print("[INFO] 未找到完整 target mask 列，使用 np.isfinite(target) 构造 M_orig。", flush=True)

    target_for_stat = target_raw.copy()
    target_for_stat[m_orig < 0.5] = np.nan

    n_train = int(T * TRAIN_RATIO)
    train_target = target_for_stat[:n_train]
    target_mean = np.nanmean(train_target, axis=(0, 1)).astype(np.float32)
    target_std_val = robust_std(train_target, axis=(0, 1)).astype(np.float32)

    target_std = (target_for_stat - target_mean.reshape(1, 1, -1)) / target_std_val.reshape(1, 1, -1)
    target_true_std = np.nan_to_num(target_std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Meteorological dynamic features: standardized using the training period only.
    # Missing met values, if any, are transformed and filled with 0.
    if met_idx:
        met_raw = data[:, :, met_idx].astype(np.float32)
        met_train = met_raw[:n_train]
        met_mean = np.nanmean(met_train, axis=(0, 1)).astype(np.float32)
        met_std_val = robust_std(met_train, axis=(0, 1)).astype(np.float32)
        met_std = (met_raw - met_mean.reshape(1, 1, -1)) / met_std_val.reshape(1, 1, -1)
        met_std = np.nan_to_num(met_std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    else:
        met_std = np.zeros((T, S, 0), dtype=np.float32)
        met_mean = np.zeros((0,), dtype=np.float32)
        met_std_val = np.ones((0,), dtype=np.float32)

    if USE_UPSTREAM_BRANCH or USE_DOWNSTREAM_BRANCH:
        adj = load_adjacency(ADJ_PATH, S)
        if UPSTREAM_EXCLUDE_SELF:
            np.fill_diagonal(adj, 0.0)
        upstream_indices = build_upstream_indices(adj, UPSTREAM_ADJ_IS_SOURCE_TO_TARGET, UPSTREAM_EXCLUDE_SELF) if USE_UPSTREAM_BRANCH else [np.array([], dtype=np.int64) for _ in range(S)]
        downstream_indices = build_downstream_indices(adj, UPSTREAM_ADJ_IS_SOURCE_TO_TARGET, UPSTREAM_EXCLUDE_SELF) if USE_DOWNSTREAM_BRANCH else [np.array([], dtype=np.int64) for _ in range(S)]
    else:
        adj = None
        upstream_indices = [np.array([], dtype=np.int64) for _ in range(S)]
        downstream_indices = [np.array([], dtype=np.int64) for _ in range(S)]

    up_counts = [len(x) for x in upstream_indices]
    down_counts = [len(x) for x in downstream_indices]
    print("[INFO] data shape:", data.shape, flush=True)
    print("[INFO] target observed ratio:", float(m_orig.mean()), flush=True)
    print("[INFO] met_dim:", met_std.shape[-1], flush=True)
    print("[INFO] upstream count summary: min/mean/max =", int(np.min(up_counts)), float(np.mean(up_counts)), int(np.max(up_counts)), flush=True)
    print("[INFO] downstream count summary: min/mean/max =", int(np.min(down_counts)), float(np.mean(down_counts)), int(np.max(down_counts)), flush=True)
    no_up = int(sum(1 for x in up_counts if x == 0))
    no_down = int(sum(1 for x in down_counts if x == 0))
    print(f"[INFO] stations without upstream: {no_up}/{S}", flush=True)
    print(f"[INFO] stations without downstream: {no_down}/{S}", flush=True)

    return PreparedArrays(
        target_true_std=target_true_std,
        m_orig=m_orig.astype(np.float32),
        met_std=met_std.astype(np.float32),
        target_mean=target_mean,
        target_std_val=target_std_val,
        met_mean=met_mean,
        met_std_val=met_std_val,
        feature_names=feature_names,
        upstream_indices=upstream_indices,
        downstream_indices=downstream_indices,
        adj=adj,
    )


# ============================================================
# 3. Dataset
# ============================================================

class WQWindowDataset(Dataset):
    def __init__(
        self,
        x_true: np.ndarray,
        m_orig: np.ndarray,
        met_std: np.ndarray,
        upstream_indices: List[np.ndarray],
        downstream_indices: List[np.ndarray],
        mode: str,
        block_lengths_override: Optional[Sequence[int]] = None,
        num_blocks_override: Optional[int] = None,
        base_seed_override: Optional[int] = None,
    ):
        super().__init__()
        assert mode in {"train", "val", "test"}
        self.x_true = x_true.astype(np.float32)
        self.m_orig = m_orig.astype(np.float32)
        self.met_std = met_std.astype(np.float32)
        self.upstream_indices = upstream_indices
        self.downstream_indices = downstream_indices
        self.mode = mode
        self.seq_len = int(SEQ_LEN)
        self.stride = int(WINDOW_STRIDE)
        self.epoch = 0

        if mode == "train":
            self.block_lengths = list(TRAIN_BLOCK_LENGTHS)
            self.num_blocks = int(TRAIN_NUM_BLOCKS_PER_SAMPLE)
            self.base_seed = int(TRAIN_BLOCK_SEED)
            self.dynamic = True
        elif mode == "val":
            self.block_lengths = list(VAL_BLOCK_LENGTHS)
            self.num_blocks = int(VAL_NUM_BLOCKS_PER_SAMPLE)
            self.base_seed = int(VAL_BLOCK_SEED)
            self.dynamic = False
        else:
            self.block_lengths = list(TEST_BLOCK_LENGTHS)
            self.num_blocks = int(TEST_NUM_BLOCKS_PER_SAMPLE)
            self.base_seed = int(TEST_BLOCK_SEED)
            self.dynamic = False

        if block_lengths_override is not None:
            self.block_lengths = [int(x) for x in block_lengths_override]
        if num_blocks_override is not None:
            self.num_blocks = int(num_blocks_override)
        if base_seed_override is not None:
            self.base_seed = int(base_seed_override)

        T, S, Fq = self.x_true.shape
        if T < self.seq_len:
            raise ValueError(f"{mode} split 长度 T={T} 小于 SEQ_LEN={self.seq_len}")
        self.T, self.S, self.Fq = T, S, Fq

        # IMPORTANT: indices are selected ONLY by target station availability,
        # never by upstream availability. This keeps sample counts aligned with pure SAITS.
        self.indices: List[Tuple[int, int]] = []
        for start in range(0, T - self.seq_len + 1, self.stride):
            end = start + self.seq_len
            for s in range(S):
                m_win = self.m_orig[start:end, s, :]
                if float(m_win.mean()) >= float(MIN_WINDOW_OBSERVED_RATIO):
                    self.indices.append((start, s))

        print(f"[INFO] {mode} dataset windows: {len(self.indices)} | T={T}, S={S}, stride={self.stride}", flush=True)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.indices)

    def _rng_for_index(self, idx: int) -> np.random.Generator:
        if self.dynamic:
            seed = self.base_seed + self.epoch * 1_000_003 + idx * 97
        else:
            seed = self.base_seed + idx * 97
        return np.random.default_rng(seed)

    def _select_variables(self, rng: np.random.Generator) -> np.ndarray:
        if MASK_MODE == "all_targets":
            return np.arange(self.Fq, dtype=np.int64)
        if MASK_MODE == "random_variable":
            return np.array([rng.integers(0, self.Fq)], dtype=np.int64)
        if MASK_MODE == "random_subset":
            k = int(rng.integers(1, self.Fq + 1))
            return np.sort(rng.choice(np.arange(self.Fq), size=k, replace=False)).astype(np.int64)
        raise ValueError(f"未知 MASK_MODE={MASK_MODE}")

    def _valid_starts_for_block(self, m_available: np.ndarray, block_len: int, var_idx: np.ndarray) -> List[int]:
        L = m_available.shape[0]
        min_ctx = MIN_CONTEXT_BY_LENGTH.get(int(block_len), 0)
        if block_len + 2 * min_ctx > L:
            return []
        valid = []
        max_start = L - block_len - min_ctx
        for st in range(min_ctx, max_start + 1):
            seg = m_available[st:st + block_len, :][:, var_idx]
            if np.all(seg > 0.5):
                valid.append(st)
        return valid

    def _make_artificial_mask(self, m_orig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        L, Fq = m_orig.shape
        m_art = np.zeros((L, Fq), dtype=np.float32)
        for _ in range(self.num_blocks):
            var_idx = self._select_variables(rng)
            desired = int(rng.choice(self.block_lengths))
            if ALLOW_FALLBACK_SHORTER:
                candidates = [desired] + [x for x in sorted(self.block_lengths, reverse=True) if int(x) != desired]
            else:
                candidates = [desired]
            placed = False
            for blen in candidates:
                m_available = m_orig * (1.0 - m_art)
                valid_starts = self._valid_starts_for_block(m_available, int(blen), var_idx)
                if valid_starts:
                    st = int(rng.choice(valid_starts))
                    m_art[st:st + int(blen), var_idx] = 1.0
                    placed = True
                    break
            if not placed:
                pass
        return m_art

    @staticmethod
    def _compute_gap_features(m_in: np.ndarray) -> np.ndarray:
        """Compute gap features from model input mask.

        m_in: [L,F], 1 observed and visible to the model, 0 missing.
        Return [L, F*3]: missing_flag, normalized gap length, relative position inside gap.
        These features are only passed to the source reliability gate in this version.
        """
        L, F = m_in.shape
        missing_flag = (m_in < 0.5).astype(np.float32)
        gap_len = np.zeros((L, F), dtype=np.float32)
        gap_pos = np.zeros((L, F), dtype=np.float32)
        for f in range(F):
            t = 0
            while t < L:
                if missing_flag[t, f] < 0.5:
                    t += 1
                    continue
                start = t
                while t < L and missing_flag[t, f] > 0.5:
                    t += 1
                end = t
                length = end - start
                if length > 0:
                    gap_len[start:end, f] = float(length) / float(max(L, 1))
                    gap_pos[start:end, f] = np.arange(1, length + 1, dtype=np.float32) / float(length)
        return np.concatenate([missing_flag, gap_len, gap_pos], axis=-1).astype(np.float32)

    def _make_neighbor_aggregate(self, start: int, station: int, neighbor_indices: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Return mask-weighted neighbor mean and indicator-level availability."""
        end = start + self.seq_len
        nbrs = neighbor_indices[station]
        Fq = self.Fq
        if len(nbrs) == 0:
            return np.zeros((self.seq_len, Fq), dtype=np.float32), np.zeros((self.seq_len, Fq), dtype=np.float32)

        nb_x = self.x_true[start:end, nbrs, :]      # [L,N,F]
        nb_m = self.m_orig[start:end, nbrs, :]      # [L,N,F]
        denom = np.sum(nb_m, axis=1)                # [L,F]
        numer = np.sum(nb_x * nb_m, axis=1)         # [L,F]
        mean = np.divide(numer, np.maximum(denom, 1.0), out=np.zeros_like(numer), where=denom > 0)
        avail = denom / float(len(nbrs))
        return mean.astype(np.float32), avail.astype(np.float32)

    def _make_upstream_aggregate(self, start: int, station: int) -> Tuple[np.ndarray, np.ndarray]:
        return self._make_neighbor_aggregate(start, station, self.upstream_indices)

    def _make_downstream_aggregate(self, start: int, station: int) -> Tuple[np.ndarray, np.ndarray]:
        return self._make_neighbor_aggregate(start, station, self.downstream_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start, station = self.indices[idx]
        end = start + self.seq_len
        rng = self._rng_for_index(idx)

        x_true = self.x_true[start:end, station, :]       # [L,F]
        m_orig = self.m_orig[start:end, station, :]       # [L,F]
        met = self.met_std[start:end, station, :]         # [L,Fm]
        m_art = self._make_artificial_mask(m_orig, rng)   # [L,F]
        m_in = m_orig * (1.0 - m_art)
        x_in = x_true * m_in
        gap = self._compute_gap_features(m_in)

        up_mean, up_avail = self._make_upstream_aggregate(start, station)
        down_mean, down_avail = self._make_downstream_aggregate(start, station)
        # Spatial encoder input: values + indicator-level availability.
        up_feat = np.concatenate([up_mean, up_avail], axis=-1).astype(np.float32)      # [L,2F]
        down_feat = np.concatenate([down_mean, down_avail], axis=-1).astype(np.float32)  # [L,2F]

        return {
            "x_in": torch.from_numpy(x_in).float(),
            "x_true": torch.from_numpy(x_true).float(),
            "m_in": torch.from_numpy(m_in).float(),
            "m_orig": torch.from_numpy(m_orig).float(),
            "m_art": torch.from_numpy(m_art).float(),
            "up_feat": torch.from_numpy(up_feat).float(),
            "up_avail": torch.from_numpy(up_avail).float(),
            "down_feat": torch.from_numpy(down_feat).float(),
            "down_avail": torch.from_numpy(down_avail).float(),
            "met": torch.from_numpy(met).float(),
            "gap": torch.from_numpy(gap).float(),
            "station_id": torch.tensor(station, dtype=torch.long),
        }


# ============================================================
# 4. Model
# ============================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class DiagonalMaskedEncoder(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float, n_layers: int, max_len: int):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        diag_mask = torch.eye(L, dtype=torch.bool, device=x.device)
        x = self.pos_encoder(x)
        return self.encoder(x, mask=diag_mask)


class PlainTemporalEncoder(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float, n_layers: int, max_len: int):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.pos_encoder(x))


class UpstreamEncoder(nn.Module):
    """Mask-aware aggregated upstream encoder.

    Input up_feat = concat(upstream_mask_weighted_mean, upstream_indicator_availability), shape [B,L,2F].
    It does not decide whether upstream should be trusted; trust is controlled by the residual gate
    and hard availability factor.
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, D_MODEL)
        self.norm = nn.LayerNorm(D_MODEL)
        self.dropout = nn.Dropout(UPSTREAM_DROPOUT)
        self.encoder = PlainTemporalEncoder(D_MODEL, UPSTREAM_N_HEAD, UPSTREAM_D_FF, UPSTREAM_DROPOUT, UPSTREAM_N_LAYERS, max_len=SEQ_LEN + 8)

    def forward(self, up_feat: torch.Tensor) -> torch.Tensor:
        z = self.input_proj(up_feat)
        z = self.dropout(self.norm(z))
        return self.encoder(z)


class TargetSpecificUpstreamResidualGate(nn.Module):
    def __init__(self, input_dim: int, up_avail_dim: int, alpha_init: float = UPSTREAM_RESIDUAL_ALPHA_INIT, zero_init: bool = UPSTREAM_RESIDUAL_ZERO_INIT, hard_avail_mode: str = UPSTREAM_HARD_AVAIL_MODE):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hard_avail_mode = str(hard_avail_mode)
        self.up_avail_proj = nn.Sequential(
            nn.Linear(up_avail_dim, D_MODEL),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, D_MODEL),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(D_MODEL * 2, D_MODEL),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, self.input_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(D_MODEL * 3, D_MODEL),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, self.input_dim),
            nn.Sigmoid(),
        )
        self.alpha_up_residual = nn.Parameter(torch.tensor(float(alpha_init)))

        if bool(zero_init):
            last_delta = self.delta_head[-1]
            if isinstance(last_delta, nn.Linear):
                nn.init.zeros_(last_delta.weight)
                nn.init.zeros_(last_delta.bias)

    def _hard_availability(self, up_avail: torch.Tensor) -> torch.Tensor:
        # up_avail: [B,L,F]
        if self.hard_avail_mode == "same_indicator":
            return up_avail.clamp(0.0, 1.0)
        if self.hard_avail_mode == "any_indicator":
            any_avail = up_avail.max(dim=-1, keepdim=True).values.clamp(0.0, 1.0)
            return any_avail.expand_as(up_avail)
        if self.hard_avail_mode == "mean_indicator":
            mean_avail = up_avail.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
            return mean_avail.expand_as(up_avail)
        raise ValueError(f"未知 hard_avail_mode={self.hard_avail_mode}")

    def forward(self, h_wq: torch.Tensor, h_up: Optional[torch.Tensor], up_avail: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h_up is None:
            B, L, _ = h_wq.shape
            zeros = h_wq.new_zeros(B, L, self.input_dim)
            return zeros, zeros, zeros
        pair = torch.cat([h_wq, h_up], dim=-1)
        delta_up = self.delta_head(pair)
        avail_h = self.up_avail_proj(up_avail)
        gate_up = self.gate_head(torch.cat([h_wq, h_up, avail_h], dim=-1))
        hard_avail = self._hard_availability(up_avail)
        correction = self.alpha_up_residual * hard_avail * gate_up * delta_up
        return correction, gate_up, hard_avail


class MeteorologicalEncoder(nn.Module):
    """Plain temporal encoder for meteorological dynamic features."""
    def __init__(self, met_dim: int):
        super().__init__()
        self.met_dim = int(met_dim)
        self.input_proj = nn.Linear(self.met_dim, D_MODEL)
        self.norm = nn.LayerNorm(D_MODEL)
        self.dropout = nn.Dropout(MET_DROPOUT)
        self.encoder = PlainTemporalEncoder(D_MODEL, MET_N_HEAD, MET_D_FF, MET_DROPOUT, MET_N_LAYERS, max_len=SEQ_LEN + 8)

    def forward(self, met: torch.Tensor) -> torch.Tensor:
        z = self.input_proj(met)
        z = self.dropout(self.norm(z))
        return self.encoder(z)


class TargetSpecificMeteorologicalResidualGate(nn.Module):
    """Indicator-level meteorological residual correction.

    It uses h_wq and h_met to predict a target-specific residual and a target-specific gate:
        correction_met = alpha_met * gate_met(t, f) * delta_met(t, f)
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.delta_head = nn.Sequential(
            nn.Linear(D_MODEL * 2, D_MODEL),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, self.input_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(D_MODEL * 2, D_MODEL),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, self.input_dim),
            nn.Sigmoid(),
        )
        self.alpha_met_residual = nn.Parameter(torch.tensor(float(MET_RESIDUAL_ALPHA_INIT)))
        if MET_RESIDUAL_ZERO_INIT:
            last_delta = self.delta_head[-1]
            if isinstance(last_delta, nn.Linear):
                nn.init.zeros_(last_delta.weight)
                nn.init.zeros_(last_delta.bias)

    def forward(self, h_wq: torch.Tensor, h_met: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if h_met is None:
            B, L, _ = h_wq.shape
            zeros = h_wq.new_zeros(B, L, self.input_dim)
            return zeros, zeros
        pair = torch.cat([h_wq, h_met], dim=-1)
        delta_met = self.delta_head(pair)
        gate_met = self.gate_head(pair)
        correction = self.alpha_met_residual * gate_met * delta_met
        return correction, gate_met


class SourceFusionGate(nn.Module):
    """Three-source fusion gate for upstream, downstream, and meteorological residuals.

    Output shapes:
        source_scale_up:   [B, L, F]
        source_scale_down: [B, L, F]
        source_scale_met:  [B, L, F]

    SOURCE_GATE_TYPE controls the multiplier:
    - sigmoid: multiplier = sigmoid(logits), range [0, 1]
    - scale:   multiplier = SOURCE_GATE_SCALE_MAX * sigmoid(logits), range [0, SOURCE_GATE_SCALE_MAX]

    With SOURCE_GATE_TYPE=scale, SOURCE_GATE_SCALE_MAX=2.0, and SOURCE_GATE_INIT_BIAS=0.0,
    the initial multiplier is 1.0, so the model starts from simple addition.
    """
    def __init__(self, input_dim: int, up_avail_dim: int, down_avail_dim: int, gap_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.gate_type = str(SOURCE_GATE_TYPE).lower()
        self.scale_max = float(SOURCE_GATE_SCALE_MAX)
        self.use_gap = bool(SOURCE_GATE_USE_GAP and gap_dim > 0)
        self.use_up_avail = bool(SOURCE_GATE_USE_UP_AVAIL and up_avail_dim > 0)
        self.use_down_avail = bool(SOURCE_GATE_USE_DOWN_AVAIL and down_avail_dim > 0)

        # h_wq, h_up, h_down, h_met. Missing sources are represented as zeros.
        base_dim = D_MODEL * 4
        extra_dim = 0

        if self.use_up_avail:
            self.up_avail_proj = nn.Sequential(
                nn.Linear(up_avail_dim, D_MODEL),
                nn.ReLU(),
                nn.Dropout(SOURCE_GATE_DROPOUT),
                nn.Linear(D_MODEL, D_MODEL),
            )
            extra_dim += D_MODEL
        else:
            self.up_avail_proj = None

        if self.use_down_avail:
            self.down_avail_proj = nn.Sequential(
                nn.Linear(down_avail_dim, D_MODEL),
                nn.ReLU(),
                nn.Dropout(SOURCE_GATE_DROPOUT),
                nn.Linear(D_MODEL, D_MODEL),
            )
            extra_dim += D_MODEL
        else:
            self.down_avail_proj = None

        if self.use_gap:
            self.gap_proj = nn.Sequential(
                nn.Linear(gap_dim, D_MODEL),
                nn.ReLU(),
                nn.Dropout(SOURCE_GATE_DROPOUT),
                nn.Linear(D_MODEL, D_MODEL),
            )
            extra_dim += D_MODEL
        else:
            self.gap_proj = None

        gate_in_dim = base_dim + extra_dim
        self.gate = nn.Sequential(
            nn.Linear(gate_in_dim, SOURCE_GATE_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(SOURCE_GATE_DROPOUT),
            nn.Linear(SOURCE_GATE_HIDDEN_DIM, input_dim * 3),
        )
        last = self.gate[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, float(SOURCE_GATE_INIT_BIAS))

    def forward(
        self,
        h_wq: torch.Tensor,
        h_up: Optional[torch.Tensor],
        h_down: Optional[torch.Tensor],
        h_met: Optional[torch.Tensor],
        up_avail: Optional[torch.Tensor],
        down_avail: Optional[torch.Tensor],
        gap: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = h_wq.shape
        if h_up is None:
            h_up = h_wq.new_zeros(B, L, D_MODEL)
        if h_down is None:
            h_down = h_wq.new_zeros(B, L, D_MODEL)
        if h_met is None:
            h_met = h_wq.new_zeros(B, L, D_MODEL)

        parts = [h_wq, h_up, h_down, h_met]

        if self.up_avail_proj is not None:
            if up_avail is None:
                up_avail = h_wq.new_zeros(B, L, self.input_dim)
            parts.append(self.up_avail_proj(up_avail))

        if self.down_avail_proj is not None:
            if down_avail is None:
                down_avail = h_wq.new_zeros(B, L, self.input_dim)
            parts.append(self.down_avail_proj(down_avail))

        if self.gap_proj is not None:
            if gap is None:
                gap = h_wq.new_zeros(B, L, self.input_dim * 3)
            parts.append(self.gap_proj(gap))

        logits = self.gate(torch.cat(parts, dim=-1))
        if self.gate_type == "sigmoid":
            multipliers = torch.sigmoid(logits)
        elif self.gate_type == "scale":
            multipliers = self.scale_max * torch.sigmoid(logits)
        else:
            multipliers = torch.ones_like(logits)

        scale_up, scale_down, scale_met = torch.chunk(multipliers, chunks=3, dim=-1)
        return scale_up, scale_down, scale_met


class ContextSAITS(nn.Module):
    """Pure SAITS backbone + target-specific upstream and meteorological residual corrections."""
    def __init__(self, input_dim: int, met_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.met_dim = int(met_dim)

        self.input_proj_1 = nn.Linear(input_dim * 2, D_MODEL)
        self.encoder_1 = DiagonalMaskedEncoder(D_MODEL, N_HEAD, D_FF, DROPOUT, N_LAYERS, max_len=SEQ_LEN + 8)
        self.output_proj_1 = nn.Linear(D_MODEL, input_dim)

        self.input_proj_2 = nn.Linear(input_dim * 2, D_MODEL)
        self.encoder_2 = DiagonalMaskedEncoder(D_MODEL, N_HEAD, D_FF, DROPOUT, N_LAYERS, max_len=SEQ_LEN + 8)
        self.output_proj_2 = nn.Linear(D_MODEL, input_dim)

        self.combine_gate = nn.Sequential(nn.Linear(input_dim * 2, input_dim), nn.Sigmoid())

        self.up_encoder = UpstreamEncoder(input_dim * 2) if USE_UPSTREAM_BRANCH else None
        self.up_residual = TargetSpecificUpstreamResidualGate(
            input_dim, up_avail_dim=input_dim,
            alpha_init=UPSTREAM_RESIDUAL_ALPHA_INIT,
            zero_init=UPSTREAM_RESIDUAL_ZERO_INIT,
            hard_avail_mode=UPSTREAM_HARD_AVAIL_MODE,
        ) if USE_UPSTREAM_BRANCH else None
        self.down_encoder = UpstreamEncoder(input_dim * 2) if USE_DOWNSTREAM_BRANCH else None
        self.down_residual = TargetSpecificUpstreamResidualGate(
            input_dim, up_avail_dim=input_dim,
            alpha_init=DOWNSTREAM_RESIDUAL_ALPHA_INIT,
            zero_init=DOWNSTREAM_RESIDUAL_ZERO_INIT,
            hard_avail_mode=DOWNSTREAM_HARD_AVAIL_MODE,
        ) if USE_DOWNSTREAM_BRANCH else None
        self.met_encoder = MeteorologicalEncoder(self.met_dim) if (USE_MET_BRANCH and self.met_dim > 0) else None
        self.met_residual = TargetSpecificMeteorologicalResidualGate(input_dim) if (USE_MET_BRANCH and self.met_dim > 0) else None
        self.source_gate = SourceFusionGate(input_dim, up_avail_dim=input_dim, down_avail_dim=input_dim, gap_dim=input_dim * 3) if USE_SOURCE_RELIABILITY_GATE else None

    def forward(self, x_in: torch.Tensor, m_in: torch.Tensor, up_feat: Optional[torch.Tensor] = None, up_avail: Optional[torch.Tensor] = None, down_feat: Optional[torch.Tensor] = None, down_avail: Optional[torch.Tensor] = None, met: Optional[torch.Tensor] = None, gap: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        h_up = None
        if self.up_encoder is not None:
            if up_feat is None or up_avail is None:
                raise ValueError("USE_UPSTREAM_BRANCH=True 但 up_feat/up_avail 缺失")
            h_up = self.up_encoder(up_feat)

        h_down = None
        if self.down_encoder is not None:
            if down_feat is None or down_avail is None:
                raise ValueError("USE_DOWNSTREAM_BRANCH=True 但 down_feat/down_avail 缺失")
            h_down = self.down_encoder(down_feat)

        h_met = None
        if self.met_encoder is not None:
            if met is None or met.shape[-1] != self.met_dim:
                raise ValueError(f"USE_MET_BRANCH=True 但 met 输入不正确，期望最后一维 {self.met_dim}")
            h_met = self.met_encoder(met)

        inp1 = torch.cat([x_in, m_in], dim=-1)
        base1 = self.input_proj_1(inp1)
        h1 = self.encoder_1(base1)
        x_tilde_1 = self.output_proj_1(h1)
        x_hat_1 = m_in * x_in + (1.0 - m_in) * x_tilde_1

        inp2 = torch.cat([x_hat_1, m_in], dim=-1)
        base2 = self.input_proj_2(inp2)
        h2 = self.encoder_2(base2)
        x_tilde_2 = self.output_proj_2(h2)
        x_hat_2 = m_in * x_in + (1.0 - m_in) * x_tilde_2

        gate = self.combine_gate(torch.cat([x_tilde_1, x_tilde_2], dim=-1))
        x_comb_saits = gate * x_tilde_1 + (1.0 - gate) * x_tilde_2

        if self.up_residual is not None:
            up_correction, up_target_gate, up_hard_avail = self.up_residual(h2, h_up, up_avail)
        else:
            up_correction = torch.zeros_like(x_comb_saits)
            up_target_gate = torch.zeros_like(x_comb_saits)
            up_hard_avail = torch.zeros_like(x_comb_saits)

        if self.down_residual is not None:
            down_correction, down_target_gate, down_hard_avail = self.down_residual(h2, h_down, down_avail)
        else:
            down_correction = torch.zeros_like(x_comb_saits)
            down_target_gate = torch.zeros_like(x_comb_saits)
            down_hard_avail = torch.zeros_like(x_comb_saits)

        if self.met_residual is not None:
            met_correction, met_target_gate = self.met_residual(h2, h_met)
        else:
            met_correction = torch.zeros_like(x_comb_saits)
            met_target_gate = torch.zeros_like(x_comb_saits)

        # Three-source fusion: upstream / downstream / meteorology.
        if self.source_gate is not None:
            source_scale_up, source_scale_down, source_scale_met = self.source_gate(
                h2, h_up, h_down, h_met, up_avail, down_avail, gap
            )
        else:
            source_scale_up = torch.ones_like(x_comb_saits)
            source_scale_down = torch.ones_like(x_comb_saits)
            source_scale_met = torch.ones_like(x_comb_saits)

        up_correction_gated = source_scale_up * up_correction
        down_correction_gated = source_scale_down * down_correction
        met_correction_gated = source_scale_met * met_correction
        x_comb = x_comb_saits + up_correction_gated + down_correction_gated + met_correction_gated
        x_final = m_in * x_in + (1.0 - m_in) * x_comb
        return {
            "imputation_1": x_hat_1,
            "imputation_2": x_hat_2,
            "imputation_final": x_final,
            "reconstruction_raw": x_comb,
            "reconstruction_saits_raw": x_comb_saits,
            "up_correction": up_correction,
            "up_correction_gated": up_correction_gated,
            "up_target_gate": up_target_gate,
            "up_hard_avail": up_hard_avail,
            "source_scale_up": source_scale_up,
            "down_correction": down_correction,
            "down_correction_gated": down_correction_gated,
            "down_target_gate": down_target_gate,
            "down_hard_avail": down_hard_avail,
            "source_scale_down": source_scale_down,
            "met_correction": met_correction,
            "met_correction_gated": met_correction_gated,
            "met_target_gate": met_target_gate,
            "source_scale_met": source_scale_met,
        }


def saits_loss(outputs: Dict[str, torch.Tensor], target_x: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    denom = target_mask.sum().clamp_min(1.0)
    l1 = (((outputs["imputation_1"] - target_x) ** 2) * target_mask).sum() / denom
    l2 = (((outputs["imputation_2"] - target_x) ** 2) * target_mask).sum() / denom
    lf = (((outputs["imputation_final"] - target_x) ** 2) * target_mask).sum() / denom
    return 0.5 * l1 + 0.5 * l2 + lf


# ============================================================
# 5. Train / evaluation
# ============================================================

def run_one_epoch(model: nn.Module, loader: DataLoader, optimizer: Optional[optim.Optimizer], obs_recon_weight: float = 0.0) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_abs = total_sq = total_y = total_y2 = 0.0
    total_count = 0
    total_art_count = 0
    total_optim_loss = 0.0

    for batch in loader:
        batch = move_batch(batch, device)
        outputs = model(x_in=batch["x_in"], m_in=batch["m_in"], up_feat=batch["up_feat"], up_avail=batch["up_avail"], down_feat=batch["down_feat"], down_avail=batch["down_avail"], met=batch["met"], gap=batch["gap"])
        x_true = batch["x_true"]
        m_art = batch["m_art"]
        m_in = batch["m_in"]

        loss = saits_loss(outputs, x_true, m_art)
        if is_train and obs_recon_weight > 0:
            loss = loss + obs_recon_weight * masked_mse_loss(outputs["reconstruction_raw"], x_true, m_in)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_optim_loss += float(loss.item())
        with torch.no_grad():
            pred = outputs["imputation_final"]
            count = int(m_art.sum().item())
            total_art_count += count
            if count > 0:
                err = (pred - x_true) * m_art
                y_masked = x_true * m_art
                total_abs += float(err.abs().sum().item())
                total_sq += float((err ** 2).sum().item())
                total_y += float(y_masked.sum().item())
                total_y2 += float(((x_true ** 2) * m_art).sum().item())
                total_count += count

    metrics = finalize_metric_sums(total_abs, total_sq, total_y, total_y2, total_count)
    metrics["optim_loss"] = total_optim_loss / max(len(loader), 1)
    metrics["artificial_count"] = float(total_art_count)
    return metrics


def make_loader(ds: Dataset, shuffle: bool, dynamic_train: bool = False) -> DataLoader:
    persistent = bool(PERSISTENT_WORKERS) and int(NUM_WORKERS) > 0
    if dynamic_train and persistent:
        print("[WARN] 训练集动态人工缺失与 persistent_workers=True 冲突，已自动关闭 persistent_workers。", flush=True)
        persistent = False
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=persistent,
        drop_last=False,
    )


def collect_predictions(model: nn.Module, loader: DataLoader, target_mean: Optional[np.ndarray] = None, target_std_val: Optional[np.ndarray] = None, inverse_transform: bool = False):
    model.eval()
    f_count = len(TARGET_NAMES)
    y_true_parts = [[] for _ in range(f_count)]
    y_pred_parts = [[] for _ in range(f_count)]

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            outputs = model(x_in=batch["x_in"], m_in=batch["m_in"], up_feat=batch["up_feat"], up_avail=batch["up_avail"], down_feat=batch["down_feat"], down_avail=batch["down_avail"], met=batch["met"], gap=batch["gap"])
            pred = outputs["imputation_final"].detach().cpu().numpy()
            true = batch["x_true"].detach().cpu().numpy()
            mask_np = batch["m_art"].detach().cpu().numpy() > 0.5
            for f in range(f_count):
                m = mask_np[:, :, f]
                if not np.any(m):
                    continue
                yt = true[:, :, f][m]
                yp = pred[:, :, f][m]
                if inverse_transform and target_mean is not None and target_std_val is not None:
                    yt = yt * float(target_std_val[f]) + float(target_mean[f])
                    yp = yp * float(target_std_val[f]) + float(target_mean[f])
                y_true_parts[f].append(yt.astype(np.float64))
                y_pred_parts[f].append(yp.astype(np.float64))

    y_true_by_target, y_pred_by_target = [], []
    for f in range(f_count):
        y_true_by_target.append(np.concatenate(y_true_parts[f], axis=0) if y_true_parts[f] else np.array([], dtype=np.float64))
        y_pred_by_target.append(np.concatenate(y_pred_parts[f], axis=0) if y_pred_parts[f] else np.array([], dtype=np.float64))

    all_true = np.concatenate([x for x in y_true_by_target if x.size > 0], axis=0) if any(x.size > 0 for x in y_true_by_target) else np.array([])
    all_pred = np.concatenate([x for x in y_pred_by_target if x.size > 0], axis=0) if any(x.size > 0 for x in y_pred_by_target) else np.array([])
    overall = compute_metrics_np(all_true, all_pred)
    per_target = []
    for name, yt, yp in zip(TARGET_NAMES, y_true_by_target, y_pred_by_target):
        row = compute_metrics_np(yt, yp)
        row["target"] = name
        per_target.append(row)
    return y_true_by_target, y_pred_by_target, overall, per_target


def save_metrics_csv(rows: List[Dict[str, float]], path: Path, fieldnames: Sequence[str]):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def plot_test_scatter_by_target(y_true_by_target: List[np.ndarray], y_pred_by_target: List[np.ndarray], output_dir: Path, prefix: str = "test_scatter", original_scale: bool = False):
    plot_dir = output_dir / "scatter_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 12345)
    scale_note = "original scale" if original_scale else "standardized scale"
    for name, yt, yp in zip(TARGET_NAMES, y_true_by_target, y_pred_by_target):
        if yt.size == 0:
            continue
        n = yt.size
        if n > MAX_SCATTER_POINTS_PER_TARGET:
            idx = rng.choice(np.arange(n), size=MAX_SCATTER_POINTS_PER_TARGET, replace=False)
            yt_plot, yp_plot = yt[idx], yp[idx]
        else:
            yt_plot, yp_plot = yt, yp
        metrics = compute_metrics_np(yt, yp)
        lo = float(np.nanmin([np.nanmin(yt_plot), np.nanmin(yp_plot)]))
        hi = float(np.nanmax([np.nanmax(yt_plot), np.nanmax(yp_plot)]))
        if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
            lo, hi = -1.0, 1.0
        pad = 0.05 * (hi - lo)
        lo -= pad
        hi += pad
        plt.figure(figsize=(6, 6))
        plt.scatter(yp_plot, yt_plot, s=8, alpha=0.35)
        plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        plt.xlim(lo, hi)
        plt.ylim(lo, hi)
        plt.xlabel(f"Predicted ({scale_note})")
        plt.ylabel(f"Observed / True ({scale_note})")
        plt.title(f"{name}\nRMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, R2={metrics['r2']:.4f}, NSE={metrics['nse']:.4f}, n={metrics['count']}")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{prefix}_{safe_filename(name)}.png", dpi=200)
        plt.close()


def evaluate_test_by_block_lengths(model: nn.Module, x_test: np.ndarray, m_test: np.ndarray, met_test: np.ndarray, upstream_indices: List[np.ndarray], downstream_indices: List[np.ndarray], output_dir: Path, arrays: PreparedArrays) -> List[Dict[str, float]]:
    rows = []
    for length in TEST_EVAL_BLOCK_LENGTHS:
        try:
            ds = WQWindowDataset(
                x_test,
                m_test,
                met_test,
                upstream_indices,
                downstream_indices,
                mode="test",
                block_lengths_override=[int(length)],
                num_blocks_override=TEST_NUM_BLOCKS_PER_SAMPLE,
                base_seed_override=TEST_EVAL_BLOCK_SEED + int(length) * 1009,
            )
            if len(ds) == 0:
                raise RuntimeError("没有可用窗口")
            loader = make_loader(ds, shuffle=False, dynamic_train=False)
            _, _, overall, per_target = collect_predictions(
                model,
                loader,
                target_mean=arrays.target_mean,
                target_std_val=arrays.target_std_val,
                inverse_transform=EVAL_IN_ORIGINAL_SCALE,
            )
            row = {"block_length": int(length), **overall}
            rows.append(row)
            print(f"[TEST-L{length}] loss {overall['loss']:.6f} | mae {overall['mae']:.6f} | rmse {overall['rmse']:.6f} | r2 {overall['r2']:.6f} | nse {overall['nse']:.6f} | count {int(overall['count'])}", flush=True)

            per_rows = [{"block_length": int(length), **r} for r in per_target]
            save_metrics_csv(per_rows, output_dir / f"test_metrics_by_target_L{length}.csv", fieldnames=["block_length", "target", "loss", "mae", "rmse", "r2", "nse", "count"])
        except Exception as exc:
            print(f"[WARN] 测试缺失长度 {length} 评估失败：{exc}", flush=True)
            rows.append({"block_length": int(length), "loss": float("nan"), "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "nse": float("nan"), "count": 0})

    save_metrics_csv(rows, output_dir / "test_metrics_by_block_length.csv", fieldnames=["block_length", "loss", "mae", "rmse", "r2", "nse", "count"])
    with open(output_dir / "test_metrics_by_block_length.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows


def main():
    arrays = prepare_arrays()

    x_train, x_val, x_test = split_by_time(arrays.target_true_std)
    m_train, m_val, m_test = split_by_time(arrays.m_orig)
    met_train, met_val, met_test = split_by_time(arrays.met_std)

    train_ds = WQWindowDataset(x_train, m_train, met_train, arrays.upstream_indices, arrays.downstream_indices, mode="train")
    val_ds = WQWindowDataset(x_val, m_val, met_val, arrays.upstream_indices, arrays.downstream_indices, mode="val")
    if len(train_ds) == 0:
        raise RuntimeError("训练集没有可用窗口。")
    if len(val_ds) == 0:
        raise RuntimeError("验证集没有可用窗口。")

    train_loader = make_loader(train_ds, shuffle=True, dynamic_train=True)
    val_loader = make_loader(val_ds, shuffle=False, dynamic_train=False)

    test_loader = None
    try:
        test_ds = WQWindowDataset(x_test, m_test, met_test, arrays.upstream_indices, arrays.downstream_indices, mode="test")
        if len(test_ds) > 0:
            test_loader = make_loader(test_ds, shuffle=False, dynamic_train=False)
    except Exception as exc:
        print(f"[WARN] 测试集暂不评估：{exc}", flush=True)

    model = ContextSAITS(input_dim=len(TARGET_NAMES), met_dim=arrays.met_std.shape[-1]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFIG_PATH, output_dir / "used_config.yaml")

    stats = {
        "target_names": TARGET_NAMES,
        "target_mean": arrays.target_mean.tolist(),
        "target_std": arrays.target_std_val.tolist(),
        "meteorological_feature_names": METEOROLOGICAL_FEATURE_NAMES,
        "met_mean": arrays.met_mean.tolist(),
        "met_std": arrays.met_std_val.tolist(),
        "note": "Pure SAITS backbone + indicator-level upstream residual correction + indicator-level downstream residual correction. No meteorology. Sample selection is target-station only.",
    }
    with open(output_dir / "normalization_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # Save spatial index summaries for inspection.
    up_summary = []
    for s, ups in enumerate(arrays.upstream_indices):
        up_summary.append({"station_id": int(s), "n_upstream": int(len(ups)), "upstream_indices": [int(x) for x in ups.tolist()]})
    with open(output_dir / "upstream_indices.json", "w", encoding="utf-8") as f:
        json.dump(up_summary, f, ensure_ascii=False, indent=2)

    down_summary = []
    for s, downs in enumerate(arrays.downstream_indices):
        down_summary.append({"station_id": int(s), "n_downstream": int(len(downs)), "downstream_indices": [int(x) for x in downs.tolist()]})
    with open(output_dir / "downstream_indices.json", "w", encoding="utf-8") as f:
        json.dump(down_summary, f, ensure_ascii=False, indent=2)

    best_rmse = float("inf")
    best_epoch = -1
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_ds.set_epoch(epoch)
        train_metrics = run_one_epoch(model, train_loader, optimizer, obs_recon_weight=OBS_RECON_LOSS_WEIGHT)
        val_metrics = run_one_epoch(model, val_loader, optimizer=None, obs_recon_weight=0.0)
        scheduler.step(val_metrics["rmse"])

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "train_nse": train_metrics["nse"],
            "train_artificial_count": train_metrics["artificial_count"],
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
            "val_nse": val_metrics["nse"],
            "val_artificial_count": val_metrics["artificial_count"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {row['train_loss']:.6f} rmse {row['train_rmse']:.6f} r2 {row['train_r2']:.6f} nse {row['train_nse']:.6f} | "
            f"val loss {row['val_loss']:.6f} rmse {row['val_rmse']:.6f} r2 {row['val_r2']:.6f} nse {row['val_nse']:.6f} | "
            f"art_count train/val {int(row['train_artificial_count'])}/{int(row['val_artificial_count'])} | lr {row['lr']:.2e}",
            flush=True,
        )

        with open(output_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            best_epoch = epoch
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_rmse": best_rmse,
                "config": cfg,
                "stats": stats,
            }
            torch.save(ckpt, output_dir / "best_model.pt")
            print(f"[INFO] saved best_model.pt at epoch {epoch}, val_rmse={best_rmse:.6f}", flush=True)

        if epoch - best_epoch >= PATIENCE:
            print(f"[INFO] early stopping at epoch {epoch}. best_epoch={best_epoch}, best_rmse={best_rmse:.6f}", flush=True)
            break

    if test_loader is not None and (output_dir / "best_model.pt").exists():
        ckpt = torch.load(output_dir / "best_model.pt", map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

        test_metrics = run_one_epoch(model, test_loader, optimizer=None, obs_recon_weight=0.0)
        print(f"[TEST] loss {test_metrics['loss']:.6f} | mae {test_metrics['mae']:.6f} | rmse {test_metrics['rmse']:.6f} | r2 {test_metrics['r2']:.6f} | nse {test_metrics['nse']:.6f} | art_count {int(test_metrics['artificial_count'])}", flush=True)
        with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, ensure_ascii=False, indent=2)

        y_true_by_target, y_pred_by_target, overall, per_target = collect_predictions(
            model,
            test_loader,
            target_mean=arrays.target_mean,
            target_std_val=arrays.target_std_val,
            inverse_transform=EVAL_IN_ORIGINAL_SCALE,
        )
        with open(output_dir / "test_metrics_overall_from_predictions.json", "w", encoding="utf-8") as f:
            json.dump(overall, f, ensure_ascii=False, indent=2)
        save_metrics_csv(per_target, output_dir / "test_metrics_by_target.csv", fieldnames=["target", "loss", "mae", "rmse", "r2", "nse", "count"])
        plot_test_scatter_by_target(y_true_by_target, y_pred_by_target, output_dir=output_dir, prefix="test_scatter_mixed", original_scale=EVAL_IN_ORIGINAL_SCALE)

        evaluate_test_by_block_lengths(model, x_test, m_test, met_test, arrays.upstream_indices, arrays.downstream_indices, output_dir, arrays)

    print("[DONE] best_epoch:", best_epoch, "best_val_rmse:", best_rmse, flush=True)
    print("[DONE] output_dir:", OUTPUT_DIR, flush=True)


if __name__ == "__main__":
    main()
