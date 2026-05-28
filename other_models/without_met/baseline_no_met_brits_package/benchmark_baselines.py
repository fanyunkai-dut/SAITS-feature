#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified baseline benchmark for FYK water-quality long-block imputation.

The script is intentionally self-contained so each baseline shares exactly the
same loading, time split, target scaling, station-wise sliding-window sampling,
artificial continuous block masking, metric calculation, and output format.

Supported models:
  mice, random_forest, rnn, lstm, gain, transformer, grin, brits

Input data format expected:
  data: np.ndarray with shape [T, S, F]
  feature_names.pkl: list[str] with feature names of F dimension

Authoring note:
  This is a benchmark package, not the proposed model. It deliberately keeps the
  model-specific part replaceable while preserving evaluation fairness.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import pandas as pd
except Exception as exc:  # pragma: no cover
    raise RuntimeError("pandas is required for CSV outputs") from exc

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
except Exception as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required for deep baselines") from exc


# =============================================================================
# Utilities
# =============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg_all = yaml.safe_load(f)
    if "BENCHMARK_BASELINE_training" in cfg_all:
        return cfg_all["BENCHMARK_BASELINE_training"]
    return cfg_all


def save_yaml(obj: Dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def load_feature_names(path: str | Path) -> List[str]:
    with open(path, "rb") as f:
        names = pickle.load(f)
    if isinstance(names, np.ndarray):
        names = names.tolist()
    return list(names)


def index_many(feature_names: Sequence[str], names: Sequence[str], *, required: bool = True) -> List[int]:
    out: List[int] = []
    missing: List[str] = []
    for name in names:
        if name in feature_names:
            out.append(feature_names.index(name))
        else:
            missing.append(name)
    if missing and required:
        raise ValueError(f"Missing features in feature_names: {missing}")
    return out


def safe_nan_to_num(x: np.ndarray, fill: float = 0.0) -> np.ndarray:
    return np.where(np.isfinite(x), x, fill)


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "nse": np.nan, "count": 0}
    yt = y_true[ok]
    yp = y_pred[ok]
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum((yt - np.mean(yt)) ** 2))
    sse = float(np.sum(err ** 2))
    r2 = float(1.0 - sse / denom) if denom > 0 else np.nan
    return {"mae": mae, "rmse": rmse, "r2": r2, "nse": r2, "count": int(ok.sum())}


def calc_metrics_by_target(y_true: np.ndarray, y_pred: np.ndarray, target_names: Sequence[str]) -> pd.DataFrame:
    rows = []
    for j, name in enumerate(target_names):
        m = calc_metrics(y_true[..., j], y_pred[..., j])
        m["target"] = name
        rows.append(m)
    return pd.DataFrame(rows)


def make_scatter_plot(true: np.ndarray, pred: np.ndarray, title: str, path: Path, max_points: int, seed: int) -> None:
    true = true.reshape(-1)
    pred = pred.reshape(-1)
    ok = np.isfinite(true) & np.isfinite(pred)
    true = true[ok]
    pred = pred[ok]
    if len(true) == 0:
        return
    if len(true) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(true), size=max_points, replace=False)
        true = true[idx]
        pred = pred[idx]
    plt.figure(figsize=(5, 5), dpi=160)
    plt.scatter(pred, true, s=4, alpha=0.35)
    mn = float(min(np.min(true), np.min(pred)))
    mx = float(max(np.max(true), np.max(pred)))
    plt.plot([mn, mx], [mn, mx], linestyle="--", linewidth=1)
    plt.xlabel("Prediction")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# =============================================================================
# Data bundle
# =============================================================================


@dataclass
class DataBundle:
    cfg: Dict[str, Any]
    feature_names: List[str]
    target_names: List[str]
    target_units: Dict[str, str]
    target_idx: List[int]
    mask_idx: List[int]
    met_idx: List[int]
    time_idx: List[int]
    data_raw: np.ndarray
    x_raw: np.ndarray          # [T,S,D]
    m_orig: np.ndarray         # [T,S,D], 1 observed, 0 missing
    x_std: np.ndarray          # [T,S,D]
    met_std: Optional[np.ndarray]  # [T,S,M] or None
    time_raw: Optional[np.ndarray] # [T,S,K] or None
    train_slice: slice
    val_slice: slice
    test_slice: slice
    target_mean: np.ndarray
    target_std: np.ndarray
    met_mean: Optional[np.ndarray]
    met_stdv: Optional[np.ndarray]
    adj: Optional[np.ndarray]


def load_data_bundle(cfg: Dict[str, Any]) -> DataBundle:
    feature_names = load_feature_names(cfg["FEATURE_NAMES_PATH"])
    data_raw = np.load(cfg["DATA_PATH"]).astype(np.float32)
    if data_raw.ndim != 3:
        raise ValueError(f"DATA_PATH must contain [T,S,F], got shape={data_raw.shape}")

    target_names = list(cfg.get("target_names", ["总氮", "总磷", "水温", "pH", "溶解氧"]))
    target_units = dict(cfg.get("target_units", {"总氮": "mg/L", "总磷": "mg/L", "水温": "℃", "pH": "", "溶解氧": "mg/L"}))
    mask_suffix = cfg.get("MASK_SUFFIX", "_mask")

    target_idx = index_many(feature_names, target_names)
    mask_names = [f"{n}{mask_suffix}" for n in target_names]
    mask_idx = index_many(feature_names, mask_names, required=False)

    x_raw = data_raw[:, :, target_idx].astype(np.float32)
    if len(mask_idx) == len(target_names):
        m_orig = data_raw[:, :, mask_idx].astype(np.float32)
        m_orig = (m_orig > 0.5).astype(np.float32)
    else:
        m_orig = np.isfinite(x_raw).astype(np.float32)

    T = data_raw.shape[0]
    tr = int(T * float(cfg.get("TRAIN_RATIO", 0.7)))
    va = tr + int(T * float(cfg.get("VAL_RATIO", 0.15)))
    train_slice = slice(0, tr)
    val_slice = slice(tr, va)
    test_slice = slice(va, T)

    # Target scaling from train original observed values only.
    x_train = x_raw[train_slice]
    m_train = m_orig[train_slice]
    D = len(target_names)
    target_mean = np.zeros(D, dtype=np.float32)
    target_std = np.ones(D, dtype=np.float32)
    for j in range(D):
        vals = x_train[..., j][(m_train[..., j] > 0.5) & np.isfinite(x_train[..., j])]
        if vals.size > 0:
            target_mean[j] = float(np.mean(vals))
            target_std[j] = float(np.std(vals) + 1e-6)
    x_std = (x_raw - target_mean.reshape(1, 1, D)) / target_std.reshape(1, 1, D)
    x_std = safe_nan_to_num(x_std, 0.0).astype(np.float32)

    met_names = list(cfg.get("meteorological_feature_names", []))
    met_idx = index_many(feature_names, met_names, required=False) if met_names else []
    met_std_arr: Optional[np.ndarray] = None
    met_mean: Optional[np.ndarray] = None
    met_stdv: Optional[np.ndarray] = None
    if met_idx:
        met_raw = data_raw[:, :, met_idx].astype(np.float32)
        met_train = met_raw[train_slice]
        met_mean = np.nanmean(met_train.reshape(-1, len(met_idx)), axis=0).astype(np.float32)
        met_stdv = (np.nanstd(met_train.reshape(-1, len(met_idx)), axis=0) + 1e-6).astype(np.float32)
        met_std_arr = (met_raw - met_mean.reshape(1, 1, -1)) / met_stdv.reshape(1, 1, -1)
        met_std_arr = safe_nan_to_num(met_std_arr, 0.0).astype(np.float32)

    time_names = list(cfg.get("time_feature_names", []))
    time_idx = index_many(feature_names, time_names, required=False) if time_names else []
    time_raw: Optional[np.ndarray] = None
    if time_idx:
        time_raw = data_raw[:, :, time_idx].astype(np.float32)
        time_raw = safe_nan_to_num(time_raw, 0.0).astype(np.float32)

    adj = None
    adj_path = cfg.get("ADJ_PATH", None)
    if adj_path and os.path.exists(adj_path):
        try:
            adj = np.loadtxt(adj_path, delimiter=",", dtype=np.float32)
        except Exception:
            adj = pd.read_csv(adj_path, header=None).values.astype(np.float32)
        if adj.shape[0] != data_raw.shape[1] or adj.shape[1] != data_raw.shape[1]:
            warnings.warn(f"ADJ_PATH shape {adj.shape} does not match S={data_raw.shape[1]}; ignoring adjacency.")
            adj = None

    print("========== Benchmark data ==========")
    print(f"DATA_PATH: {cfg['DATA_PATH']}")
    print(f"FEATURE_NAMES_PATH: {cfg['FEATURE_NAMES_PATH']}")
    print(f"data shape: {data_raw.shape}")
    print(f"targets: {target_names}")
    print(f"target observed ratio: {float(np.mean(m_orig)):.6f}")
    print(f"met features: {met_names}")
    print(f"split T: train={tr}, val={va-tr}, test={T-va}")
    print("====================================")

    return DataBundle(
        cfg=cfg,
        feature_names=feature_names,
        target_names=target_names,
        target_units=target_units,
        target_idx=target_idx,
        mask_idx=mask_idx,
        met_idx=met_idx,
        time_idx=time_idx,
        data_raw=data_raw,
        x_raw=x_raw,
        m_orig=m_orig,
        x_std=x_std,
        met_std=met_std_arr,
        time_raw=time_raw,
        train_slice=train_slice,
        val_slice=val_slice,
        test_slice=test_slice,
        target_mean=target_mean,
        target_std=target_std,
        met_mean=met_mean,
        met_stdv=met_stdv,
        adj=adj,
    )


# =============================================================================
# Window sampling and artificial block masks
# =============================================================================


def split_bounds(sl: slice) -> Tuple[int, int]:
    return int(sl.start or 0), int(sl.stop)


@dataclass
class WindowIndex:
    split: str
    abs_start: int
    station: int


def enumerate_windows(bundle: DataBundle, split_name: str) -> List[WindowIndex]:
    cfg = bundle.cfg
    seq_len = int(cfg.get("SEQ_LEN", 512))
    stride = int(cfg.get("WINDOW_STRIDE", 12))
    min_obs = float(cfg.get("block_masking", {}).get("min_window_observed_ratio", 0.80))
    sl = {"train": bundle.train_slice, "val": bundle.val_slice, "test": bundle.test_slice}[split_name]
    a, b = split_bounds(sl)
    S = bundle.x_std.shape[1]
    out: List[WindowIndex] = []
    for rel_start in range(0, max(0, (b - a) - seq_len) + 1, stride):
        abs_start = a + rel_start
        abs_end = abs_start + seq_len
        for s in range(S):
            m = bundle.m_orig[abs_start:abs_end, s, :]
            if float(np.mean(m)) >= min_obs:
                out.append(WindowIndex(split_name, abs_start, s))
    print(f"[INFO] {split_name} dataset windows: {len(out)} | T={b-a}, S={S}, stride={stride}")
    return out


def get_block_cfg(cfg: Dict[str, Any], split: str) -> Tuple[List[int], int, int]:
    bc = cfg.get("block_masking", {})
    lengths = list(map(int, bc.get(f"{split}_block_lengths", cfg.get("TEST_EVAL_BLOCK_LENGTHS", [6, 18, 42, 84, 126, 168, 210, 252]))))
    n_blocks = int(bc.get(f"{split}_num_blocks_per_sample", 1))
    seed = int(bc.get(f"{split}_block_seed", {"train": 42, "val": 202, "test": 303}.get(split, 303)))
    return lengths, n_blocks, seed


def choose_block_start(m_window: np.ndarray, length: int, min_context: int, rng: np.random.Generator, allow_fallback: bool) -> Optional[int]:
    """Choose a block start where all target values in the block are originally observed."""
    L, D = m_window.shape
    valid_starts: List[int] = []
    left = int(min_context)
    right_excl = L - length - int(min_context) + 1
    for st in range(left, max(left, right_excl)):
        block = m_window[st:st + length]
        if block.shape[0] == length and bool(np.all(block > 0.5)):
            valid_starts.append(st)
    if valid_starts:
        return int(rng.choice(valid_starts))
    if not allow_fallback:
        return None
    # fallback: any place with maximal observed count inside the block
    candidates = []
    scores = []
    for st in range(0, max(0, L - length) + 1):
        block = m_window[st:st + length]
        if block.shape[0] == length:
            candidates.append(st)
            scores.append(float(np.mean(block)))
    if not candidates:
        return None
    best = np.flatnonzero(np.asarray(scores) == np.max(scores))
    return int(candidates[int(rng.choice(best))])


def make_artificial_mask(
    m_window: np.ndarray,
    length: int,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    """Return M_art [L,D], 1 artificial missing."""
    bc = cfg.get("block_masking", {})
    min_context_by_length = {int(k): int(v) for k, v in bc.get("min_context_by_length", {}).items()}
    min_context = int(min_context_by_length.get(int(length), 72 if int(length) >= 84 else 24))
    allow = bool(bc.get("allow_fallback_shorter", False))
    mask_mode = str(bc.get("mask_mode", "all_targets"))
    D = m_window.shape[1]
    st = choose_block_start(m_window, int(length), min_context, rng, allow)
    if st is None:
        return None
    m_art = np.zeros_like(m_window, dtype=np.float32)
    if mask_mode == "all_targets":
        target_cols = list(range(D))
    elif mask_mode == "random_variable":
        target_cols = [int(rng.integers(0, D))]
    elif mask_mode == "random_subset":
        k = int(rng.integers(1, D + 1))
        target_cols = list(map(int, rng.choice(D, size=k, replace=False)))
    else:
        raise ValueError(f"Unsupported mask_mode={mask_mode}")
    m_art[st:st + int(length), target_cols] = 1.0
    m_art *= (m_window > 0.5).astype(np.float32)
    if np.sum(m_art) <= 0:
        return None
    return m_art


class WindowDataset(Dataset):
    def __init__(
        self,
        bundle: DataBundle,
        split: str,
        block_length: Optional[int] = None,
        deterministic_seed: int = 303,
        dynamic_train_mask: bool = False,
        model_name: str = "rnn",
    ) -> None:
        self.bundle = bundle
        self.cfg = bundle.cfg
        self.split = split
        self.seq_len = int(self.cfg.get("SEQ_LEN", 512))
        self.windows = enumerate_windows(bundle, split)
        self.block_length = block_length
        self.dynamic_train_mask = dynamic_train_mask
        self.model_name = model_name
        self.lengths, _, self.seed = get_block_cfg(self.cfg, split)
        self.seed = deterministic_seed if block_length is not None else self.seed

    def __len__(self) -> int:
        return len(self.windows)

    def _spatial_aggregate(self, abs_start: int, station: int, m_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Neighbor mean and availability [L,D] for GRIN-style baseline."""
        L = self.seq_len
        D = len(self.bundle.target_names)
        if self.bundle.adj is None:
            return np.zeros((L, D), np.float32), np.zeros((L, D), np.float32)
        adj = self.bundle.adj.copy()
        np.fill_diagonal(adj, 0.0)
        # Use both upstream and downstream neighbors for graph baseline.
        neigh = ((adj[station, :] > 0.5) | (adj[:, station] > 0.5))
        if not np.any(neigh):
            return np.zeros((L, D), np.float32), np.zeros((L, D), np.float32)
        x_nei = self.bundle.x_std[abs_start:abs_start + L, neigh, :]       # [L,N,D]
        m_nei = self.bundle.m_orig[abs_start:abs_start + L, neigh, :]      # [L,N,D]
        denom = np.maximum(np.sum(m_nei, axis=1), 1.0)
        agg = np.sum(x_nei * m_nei, axis=1) / denom
        avail = (np.sum(m_nei, axis=1) > 0.0).astype(np.float32)
        return agg.astype(np.float32), avail.astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        wi = self.windows[idx]
        a = wi.abs_start
        b = a + self.seq_len
        s = wi.station
        x = self.bundle.x_std[a:b, s, :].astype(np.float32)
        m_orig = self.bundle.m_orig[a:b, s, :].astype(np.float32)
        if self.dynamic_train_mask:
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
            length = int(rng.choice(self.lengths))
        else:
            length = int(self.block_length if self.block_length is not None else self.lengths[0])
            rng = np.random.default_rng(self.seed + idx * 9973 + length * 31)
        m_art = make_artificial_mask(m_orig, length, self.cfg, rng)
        if m_art is None:
            m_art = np.zeros_like(m_orig, dtype=np.float32)
        m_in = m_orig * (1.0 - m_art)
        x_in = x * m_in
        if self.bundle.met_std is not None:
            met = self.bundle.met_std[a:b, s, :].astype(np.float32)
        else:
            met = np.zeros((self.seq_len, 0), dtype=np.float32)
        if self.bundle.time_raw is not None:
            time = self.bundle.time_raw[a:b, s, :].astype(np.float32)
        else:
            time = np.zeros((self.seq_len, 0), dtype=np.float32)
        spatial, spatial_mask = self._spatial_aggregate(a, s, m_in)
        return {
            "x": torch.from_numpy(x),
            "m_orig": torch.from_numpy(m_orig),
            "x_in": torch.from_numpy(x_in),
            "m_in": torch.from_numpy(m_in),
            "m_art": torch.from_numpy(m_art),
            "met": torch.from_numpy(met),
            "time": torch.from_numpy(time),
            "spatial": torch.from_numpy(spatial),
            "spatial_mask": torch.from_numpy(spatial_mask),
            "station": torch.tensor(s, dtype=torch.long),
            "abs_start": torch.tensor(a, dtype=torch.long),
        }


def collate_skip_empty(batch: List[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
    # Keep all samples; some may have zero artificial mask if no valid block.
    keys = batch[0].keys()
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}


# =============================================================================
# Deep models
# =============================================================================


class RNNImputer(nn.Module):
    def __init__(self, input_dim: int, target_dim: int, hidden_dim: int, n_layers: int, dropout: float, cell: str = "gru"):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(input_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, target_dim))
        self.cell = cell

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(feats)
        return self.out(h)


class TransformerImputer(nn.Module):
    def __init__(self, input_dim: int, target_dim: int, d_model: int, n_head: int, n_layers: int, d_ff: int, dropout: float, max_len: int):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_head, dim_feedforward=d_ff, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, target_dim))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        z = self.in_proj(feats) + self.pos[:, :feats.shape[1], :]
        return self.out(self.encoder(z))


class GAINWindowImputer(nn.Module):
    """Window-level GAIN-style generator/discriminator."""
    def __init__(self, seq_len: int, input_dim: int, target_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.seq_len = seq_len
        self.target_dim = target_dim
        flat_in = seq_len * input_dim
        flat_out = seq_len * target_dim
        self.generator = nn.Sequential(
            nn.Linear(flat_in, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, flat_out),
        )
        self.discriminator = nn.Sequential(
            nn.Linear(seq_len * target_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, seq_len * target_dim), nn.Sigmoid(),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        B = feats.shape[0]
        out = self.generator(feats.reshape(B, -1)).reshape(B, self.seq_len, self.target_dim)
        return out

    def discriminate(self, x_hat: torch.Tensor, m_in: torch.Tensor) -> torch.Tensor:
        B = x_hat.shape[0]
        z = torch.cat([x_hat, m_in], dim=-1).reshape(B, -1)
        return self.discriminator(z).reshape(B, self.seq_len, self.target_dim)


def compute_deltas_from_mask(m_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute simple forward/backward time gaps from a mask [B,L,D].

    The output is normalized by sequence length. It is a lightweight approximation
    of the time-gap signal used in BRITS-style recurrent imputation.
    """
    B, L, D = m_in.shape
    df = torch.zeros_like(m_in)
    db = torch.zeros_like(m_in)
    for t in range(1, L):
        df[:, t, :] = (df[:, t - 1, :] + 1.0) * (1.0 - m_in[:, t - 1, :])
    mr = torch.flip(m_in, dims=[1])
    dbr = torch.zeros_like(m_in)
    for t in range(1, L):
        dbr[:, t, :] = (dbr[:, t - 1, :] + 1.0) * (1.0 - mr[:, t - 1, :])
    db = torch.flip(dbr, dims=[1])
    return df / max(float(L), 1.0), db / max(float(L), 1.0)


class BRITSImputer(nn.Module):
    """Lightweight BRITS-style bidirectional recurrent imputer.

    This baseline uses the same masked target sequence as other baselines and adds
    forward/backward time-gap features derived from the input mask. It is intended
    as a reproducible BRITS-style benchmark under the same window/mask protocol,
    not as an exact reimplementation of every component of the original paper.
    """
    def __init__(self, input_dim: int, target_dim: int, hidden_dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.fwd = nn.GRU(input_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.bwd = nn.GRU(input_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.out_f = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, target_dim))
        self.out_b = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, target_dim))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        hf, _ = self.fwd(feats)
        pf = self.out_f(hf)
        rev_feats = torch.flip(feats, dims=[1])
        hb, _ = self.bwd(rev_feats)
        pb_rev = self.out_b(hb)
        pb = torch.flip(pb_rev, dims=[1])
        return 0.5 * (pf + pb)


# =============================================================================
# Feature construction for deep models
# =============================================================================


def build_deep_features(batch: Dict[str, torch.Tensor], cfg: Dict[str, Any], model_name: str, device: torch.device) -> torch.Tensor:
    x_in = batch["x_in"].to(device).float()
    m_in = batch["m_in"].to(device).float()
    feats = [x_in, m_in]
    if bool(cfg.get("USE_MET_FEATURES", True)) and batch["met"].shape[-1] > 0:
        feats.append(batch["met"].to(device).float())
    if bool(cfg.get("USE_TIME_FEATURES", False)) and batch["time"].shape[-1] > 0:
        # numeric time features; keep simple for baselines
        t = batch["time"].to(device).float()
        # roughly normalize categorical time ids if present
        feats.append(t / torch.clamp(torch.nanmax(torch.abs(t)) if hasattr(torch, "nanmax") else torch.max(torch.abs(t)), min=1.0))
    if model_name == "grin":
        feats.append(batch["spatial"].to(device).float())
        feats.append(batch["spatial_mask"].to(device).float())
    if model_name == "brits":
        df, db = compute_deltas_from_mask(m_in)
        feats.append(df)
        feats.append(db)
    return torch.cat(feats, dim=-1)


def infer_input_dim(bundle: DataBundle, cfg: Dict[str, Any], model_name: str) -> int:
    D = len(bundle.target_names)
    dim = D * 2
    if bool(cfg.get("USE_MET_FEATURES", True)) and bundle.met_std is not None:
        dim += bundle.met_std.shape[-1]
    if bool(cfg.get("USE_TIME_FEATURES", False)) and bundle.time_raw is not None:
        dim += bundle.time_raw.shape[-1]
    if model_name == "grin":
        dim += D * 2
    if model_name == "brits":
        dim += D * 2
    return dim


def make_deep_model(model_name: str, bundle: DataBundle, cfg: Dict[str, Any]) -> nn.Module:
    D = len(bundle.target_names)
    input_dim = infer_input_dim(bundle, cfg, model_name)
    hidden = int(cfg.get("HIDDEN_DIM", cfg.get("D_MODEL", 128)))
    n_layers = int(cfg.get("N_LAYERS", 2))
    dropout = float(cfg.get("DROPOUT", 0.1))
    if model_name == "rnn":
        return RNNImputer(input_dim, D, hidden, n_layers, dropout, cell="gru")
    if model_name == "lstm":
        return RNNImputer(input_dim, D, hidden, n_layers, dropout, cell="lstm")
    if model_name == "grin":
        # Lightweight graph-recurrent baseline: graph neighbor aggregate + GRU.
        return RNNImputer(input_dim, D, hidden, n_layers, dropout, cell="gru")
    if model_name == "brits":
        return BRITSImputer(input_dim, D, hidden, n_layers, dropout)
    if model_name == "transformer":
        return TransformerImputer(input_dim, D, int(cfg.get("D_MODEL", 128)), int(cfg.get("N_HEAD", 4)), n_layers, int(cfg.get("D_FF", 256)), dropout, int(cfg.get("SEQ_LEN", 512)))
    if model_name == "gain":
        return GAINWindowImputer(int(cfg.get("SEQ_LEN", 512)), input_dim, D, int(cfg.get("GAIN_HIDDEN_DIM", 512)), dropout)
    raise ValueError(f"Unsupported deep model: {model_name}")


# =============================================================================
# Training/evaluation for deep models
# =============================================================================


def masked_loss(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = torch.clamp(mask.sum(), min=1.0)
    return (((pred - true) ** 2) * mask).sum() / denom


def train_deep_model(bundle: DataBundle, cfg: Dict[str, Any], model_name: str, out_dir: Path) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_deep_model(model_name, bundle, cfg).to(device)
    lr = float(cfg.get("LEARNING_RATE", 1e-3))
    wd = float(cfg.get("WEIGHT_DECAY", 1e-4))
    max_epochs = int(cfg.get("MAX_EPOCHS", 100))
    patience = int(cfg.get("PATIENCE", 10))
    batch_size = int(cfg.get("BATCH_SIZE", 4))
    num_workers = int(cfg.get("NUM_WORKERS", 0))

    train_ds = WindowDataset(bundle, "train", dynamic_train_mask=True, model_name=model_name)
    val_length = int(cfg.get("TEST_EVAL_BLOCK_LENGTHS", [6])[0])
    val_ds = WindowDataset(bundle, "val", block_length=val_length, deterministic_seed=int(cfg.get("TEST_EVAL_BLOCK_SEED", 5051)), model_name=model_name)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_skip_empty, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_skip_empty, drop_last=False)

    opt_g = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    opt_d = None
    if model_name == "gain" and isinstance(model, GAINWindowImputer):
        opt_d = optim.AdamW(model.discriminator.parameters(), lr=lr, weight_decay=wd)
    best = float("inf")
    bad = 0
    ckpt = out_dir / "best_model.pt"

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            if batch is None:
                continue
            feats = build_deep_features(batch, cfg, model_name, device)
            true = batch["x"].to(device).float()
            m_art = batch["m_art"].to(device).float()
            m_in = batch["m_in"].to(device).float()

            if model_name == "gain" and isinstance(model, GAINWindowImputer):
                # Train discriminator on observed/input vs generated positions.
                pred = model(feats)
                x_hat = m_in * true + (1.0 - m_in) * pred
                if opt_d is not None:
                    opt_d.zero_grad(set_to_none=True)
                    d_prob = model.discriminate(x_hat.detach(), m_in)
                    d_loss = -torch.mean(m_in * torch.log(d_prob + 1e-8) + (1.0 - m_in) * torch.log(1.0 - d_prob + 1e-8))
                    d_loss.backward()
                    opt_d.step()
                opt_g.zero_grad(set_to_none=True)
                pred = model(feats)
                x_hat = m_in * true + (1.0 - m_in) * pred
                d_prob = model.discriminate(x_hat, m_in)
                adv = -torch.mean((1.0 - m_in) * torch.log(d_prob + 1e-8))
                sup = masked_loss(pred, true, m_art)
                loss = sup + float(cfg.get("GAIN_ADV_WEIGHT", 0.1)) * adv
                loss.backward()
                opt_g.step()
            else:
                opt_g.zero_grad(set_to_none=True)
                pred = model(feats)
                loss = masked_loss(pred, true, m_art)
                loss.backward()
                clip = float(cfg.get("GRAD_CLIP", 1.0))
                if clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt_g.step()
            train_losses.append(float(loss.detach().cpu()))

        val_rmse = evaluate_deep_one_length(bundle, cfg, model, model_name, val_length, out_dir=None, collect=False)["rmse"]
        train_loss = float(np.mean(train_losses)) if train_losses else np.nan
        print(f"Epoch {epoch:03d} | train loss {train_loss:.6f} | val rmse {val_rmse:.6f}")
        if np.isfinite(val_rmse) and val_rmse < best:
            best = val_rmse
            bad = 0
            torch.save({"model_state_dict": model.state_dict(), "model_name": model_name, "cfg": cfg}, ckpt)
            print(f"[INFO] saved best_model.pt at epoch {epoch}, val_rmse={val_rmse:.6f}")
        else:
            bad += 1
        if bad >= patience:
            print(f"[EARLY STOP] epoch={epoch}, best_val_rmse={best:.6f}")
            break
    return ckpt


def load_deep_model(bundle: DataBundle, cfg: Dict[str, Any], model_name: str, ckpt: Path) -> nn.Module:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_deep_model(model_name, bundle, cfg).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state)
    model.eval()
    return model


def evaluate_deep_one_length(
    bundle: DataBundle,
    cfg: Dict[str, Any],
    model: nn.Module,
    model_name: str,
    block_length: int,
    out_dir: Optional[Path],
    collect: bool = True,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(cfg.get("BATCH_SIZE", 4))
    ds = WindowDataset(bundle, "test", block_length=block_length, deterministic_seed=int(cfg.get("TEST_EVAL_BLOCK_SEED", 5051)), model_name=model_name)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=int(cfg.get("NUM_WORKERS", 0)), collate_fn=collate_skip_empty)
    y_true_list, y_pred_list = [], []
    D = len(bundle.target_names)
    per_target_true = [[] for _ in range(D)]
    per_target_pred = [[] for _ in range(D)]
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            feats = build_deep_features(batch, cfg, model_name, device)
            pred = model(feats).detach().cpu().numpy()
            true = batch["x"].numpy()
            m_art = batch["m_art"].numpy()
            idx = m_art > 0.5
            if np.sum(idx) == 0:
                continue
            pred_orig = pred * bundle.target_std.reshape(1, 1, -1) + bundle.target_mean.reshape(1, 1, -1) if bool(cfg.get("EVAL_IN_ORIGINAL_SCALE", False)) else pred
            true_orig = true * bundle.target_std.reshape(1, 1, -1) + bundle.target_mean.reshape(1, 1, -1) if bool(cfg.get("EVAL_IN_ORIGINAL_SCALE", False)) else true
            y_true_list.append(true_orig[idx].reshape(-1))
            y_pred_list.append(pred_orig[idx].reshape(-1))
            if collect and out_dir is not None:
                for j in range(D):
                    idxj = idx[..., j]
                    if np.sum(idxj) > 0:
                        per_target_true[j].append(true_orig[..., j][idxj])
                        per_target_pred[j].append(pred_orig[..., j][idxj])
    if not y_true_list:
        return {"block_length": block_length, "loss": np.nan, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "nse": np.nan, "count": 0}
    if collect and out_dir is not None:
        pt_rows = []
        for j, name in enumerate(bundle.target_names):
            if per_target_true[j]:
                mt = calc_metrics(np.concatenate(per_target_true[j]), np.concatenate(per_target_pred[j]))
            else:
                mt = {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "nse": np.nan, "count": 0}
            mt.update({"block_length": int(block_length), "target": name})
            pt_rows.append(mt)
        pd.DataFrame(pt_rows).to_csv(out_dir / f"per_target_metrics_L{block_length}.csv", index=False, encoding="utf-8-sig")
    yt = np.concatenate(y_true_list)
    yp = np.concatenate(y_pred_list)
    m = calc_metrics(yt, yp)
    m["block_length"] = int(block_length)
    m["loss"] = float(m["rmse"] ** 2) if np.isfinite(m["rmse"]) else np.nan
    return m


def evaluate_deep_all(bundle: DataBundle, cfg: Dict[str, Any], model_name: str, ckpt: Path, out_dir: Path) -> pd.DataFrame:
    model = load_deep_model(bundle, cfg, model_name, ckpt)
    rows = []
    for L in list(map(int, cfg.get("TEST_EVAL_BLOCK_LENGTHS", [6, 18, 42, 84, 126, 168, 210, 252]))):
        print(f"[TEST-{model_name}-L{L}]")
        row = evaluate_deep_one_length(bundle, cfg, model, model_name, L, out_dir, collect=True)
        rows.append(row)
        print(" | ".join(f"{k} {v:.6f}" if isinstance(v, float) and np.isfinite(v) else f"{k} {v}" for k, v in row.items()))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "test_metrics_by_length.csv", index=False, encoding="utf-8-sig")
    return df


# =============================================================================
# Traditional baselines
# =============================================================================


def flatten_train_rows(bundle: DataBundle, cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return train feature matrix with target columns + optional met, plus train target raw/std masks."""
    a, b = split_bounds(bundle.train_slice)
    x = bundle.x_std[a:b].reshape(-1, len(bundle.target_names))
    m = bundle.m_orig[a:b].reshape(-1, len(bundle.target_names))
    cols = [np.where(m > 0.5, x, np.nan)]
    if bool(cfg.get("USE_MET_FEATURES", True)) and bundle.met_std is not None:
        cols.append(bundle.met_std[a:b].reshape(-1, bundle.met_std.shape[-1]))
    X = np.concatenate(cols, axis=1).astype(np.float32)
    return X, x, m


def prepare_eval_matrix(batch: Dict[str, torch.Tensor], cfg: Dict[str, Any], bundle: DataBundle) -> np.ndarray:
    x_in = batch["x_in"].numpy()  # [B,L,D]
    m_in = batch["m_in"].numpy()
    B, L, D = x_in.shape
    target_part = np.where(m_in > 0.5, x_in, np.nan).reshape(B * L, D)
    cols = [target_part]
    if bool(cfg.get("USE_MET_FEATURES", True)) and bundle.met_std is not None:
        cols.append(batch["met"].numpy().reshape(B * L, -1))
    return np.concatenate(cols, axis=1).astype(np.float32)


def evaluate_sklearn_imputer(bundle: DataBundle, cfg: Dict[str, Any], model_name: str, out_dir: Path) -> pd.DataFrame:
    from sklearn.impute import KNNImputer
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

    X_train, x_train_flat, m_train_flat = flatten_train_rows(bundle, cfg)
    D = len(bundle.target_names)

    if model_name == "knn":
        imputer = KNNImputer(n_neighbors=int(cfg.get("KNN_N_NEIGHBORS", 5)), weights=str(cfg.get("KNN_WEIGHTS", "distance")))
        imputer.fit(X_train)
        pred_fn = lambda X: imputer.transform(X)[:, :D]
    elif model_name == "mice":
        imputer = IterativeImputer(max_iter=int(cfg.get("MICE_MAX_ITER", 10)), random_state=int(cfg.get("SEED", 42)), sample_posterior=False)
        imputer.fit(X_train)
        pred_fn = lambda X: imputer.transform(X)[:, :D]
    elif model_name == "random_forest":
        # one regressor per target, features = remaining targets imputed by train mean + met
        target_means = np.nanmean(X_train[:, :D], axis=0)
        feat_train = X_train.copy()
        for j in range(D):
            feat_train[:, j] = np.where(np.isfinite(feat_train[:, j]), feat_train[:, j], target_means[j])
        regs = []
        for j in range(D):
            ok = np.isfinite(X_train[:, j])
            y = X_train[ok, j]
            Xf = np.delete(feat_train[ok, :], j, axis=1)
            reg = RandomForestRegressor(
                n_estimators=int(cfg.get("RF_N_ESTIMATORS", 200)),
                max_depth=cfg.get("RF_MAX_DEPTH", None),
                min_samples_leaf=int(cfg.get("RF_MIN_SAMPLES_LEAF", 2)),
                random_state=int(cfg.get("SEED", 42)) + j,
                n_jobs=int(cfg.get("RF_N_JOBS", -1)),
            )
            reg.fit(Xf, y)
            regs.append(reg)

        def pred_fn(X: np.ndarray) -> np.ndarray:
            Xwork = X.copy()
            for j in range(D):
                Xwork[:, j] = np.where(np.isfinite(Xwork[:, j]), Xwork[:, j], target_means[j])
            out = Xwork[:, :D].copy()
            # Predict all targets; use predictions at missing positions and keep observed elsewhere.
            for j, reg in enumerate(regs):
                Xf = np.delete(Xwork, j, axis=1)
                out[:, j] = reg.predict(Xf)
            return out
    else:
        raise ValueError(model_name)

    rows = []
    for L in list(map(int, cfg.get("TEST_EVAL_BLOCK_LENGTHS", [6, 18, 42, 84, 126, 168, 210, 252]))):
        ds = WindowDataset(bundle, "test", block_length=L, deterministic_seed=int(cfg.get("TEST_EVAL_BLOCK_SEED", 5051)), model_name=model_name)
        loader = DataLoader(ds, batch_size=int(cfg.get("BATCH_SIZE", 4)), shuffle=False, num_workers=0, collate_fn=collate_skip_empty)
        yt_all, yp_all = [], []
        per_target_true = [[] for _ in range(D)]
        per_target_pred = [[] for _ in range(D)]
        for batch in loader:
            X_eval = prepare_eval_matrix(batch, cfg, bundle)
            pred_rows = pred_fn(X_eval).reshape(batch["x"].shape[0], batch["x"].shape[1], D)
            true = batch["x"].numpy()
            m_art = batch["m_art"].numpy()
            if bool(cfg.get("EVAL_IN_ORIGINAL_SCALE", False)):
                pred_rows = pred_rows * bundle.target_std.reshape(1, 1, -1) + bundle.target_mean.reshape(1, 1, -1)
                true = true * bundle.target_std.reshape(1, 1, -1) + bundle.target_mean.reshape(1, 1, -1)
            idx = m_art > 0.5
            if np.sum(idx) == 0:
                continue
            yt_all.append(true[idx])
            yp_all.append(pred_rows[idx])
            for j in range(D):
                idxj = idx[..., j]
                if np.sum(idxj) > 0:
                    per_target_true[j].append(true[..., j][idxj])
                    per_target_pred[j].append(pred_rows[..., j][idxj])
        if yt_all:
            yt = np.concatenate(yt_all)
            yp = np.concatenate(yp_all)
            m = calc_metrics(yt, yp)
        else:
            m = {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "nse": np.nan, "count": 0}
        m["block_length"] = int(L)
        m["loss"] = float(m["rmse"] ** 2) if np.isfinite(m["rmse"]) else np.nan
        rows.append(m)
        # per target
        pt_rows = []
        for j, name in enumerate(bundle.target_names):
            if per_target_true[j]:
                mt = calc_metrics(np.concatenate(per_target_true[j]), np.concatenate(per_target_pred[j]))
            else:
                mt = {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "nse": np.nan, "count": 0}
            mt.update({"block_length": int(L), "target": name})
            pt_rows.append(mt)
        pd.DataFrame(pt_rows).to_csv(out_dir / f"per_target_metrics_L{L}.csv", index=False, encoding="utf-8-sig")
        print(f"[TEST-{model_name}-L{L}] rmse={m['rmse']:.6f} mae={m['mae']:.6f} r2={m['r2']:.6f} count={m['count']}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "test_metrics_by_length.csv", index=False, encoding="utf-8-sig")
    return df


def evaluate_sarimax(bundle: DataBundle, cfg: Dict[str, Any], out_dir: Path) -> pd.DataFrame:
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except Exception as exc:
        raise RuntimeError("statsmodels is required for SARIMAX baseline. Install statsmodels or skip sarimax.") from exc

    D = len(bundle.target_names)
    S = bundle.x_std.shape[1]
    T = bundle.x_std.shape[0]
    train_a, train_b = split_bounds(bundle.train_slice)
    test_a, test_b = split_bounds(bundle.test_slice)
    order = tuple(cfg.get("SARIMAX_ORDER", [1, 0, 1]))
    max_series = int(cfg.get("SARIMAX_MAX_SERIES", 0))  # 0 = all
    pred_test = np.zeros((test_b - test_a, S, D), dtype=np.float32)

    series_count = 0
    for s in range(S):
        for j in range(D):
            if max_series > 0 and series_count >= max_series:
                # fallback to train mean for remaining series
                pred_test[:, s, j] = float(np.nanmean(bundle.x_std[train_a:train_b, s, j][bundle.m_orig[train_a:train_b, s, j] > 0.5]))
                continue
            y_train = bundle.x_std[train_a:train_b, s, j].copy()
            m_train = bundle.m_orig[train_a:train_b, s, j] > 0.5
            mean_j = float(np.nanmean(y_train[m_train])) if np.any(m_train) else 0.0
            y_train = np.where(m_train, y_train, mean_j)
            try:
                model = SARIMAX(y_train, order=order, enforce_stationarity=False, enforce_invertibility=False)
                res = model.fit(disp=False, maxiter=int(cfg.get("SARIMAX_MAXITER", 50)))
                pred = res.forecast(steps=test_b - test_a)
                pred_test[:, s, j] = np.asarray(pred, dtype=np.float32)
            except Exception as exc:
                warnings.warn(f"SARIMAX failed for station={s}, target={bundle.target_names[j]}: {exc}; fallback mean.")
                pred_test[:, s, j] = mean_j
            series_count += 1

    rows = []
    for L in list(map(int, cfg.get("TEST_EVAL_BLOCK_LENGTHS", [6, 18, 42, 84, 126, 168, 210, 252]))):
        ds = WindowDataset(bundle, "test", block_length=L, deterministic_seed=int(cfg.get("TEST_EVAL_BLOCK_SEED", 5051)), model_name="sarimax")
        yt_all, yp_all = [], []
        for idx in range(len(ds)):
            item = ds[idx]
            abs_start = int(item["abs_start"].item())
            station = int(item["station"].item())
            rel = abs_start - test_a
            pred = pred_test[rel:rel + int(cfg.get("SEQ_LEN", 512)), station, :]
            true = item["x"].numpy()
            m_art = item["m_art"].numpy()
            if pred.shape[0] != true.shape[0]:
                continue
            if bool(cfg.get("EVAL_IN_ORIGINAL_SCALE", False)):
                pred = pred * bundle.target_std.reshape(1, -1) + bundle.target_mean.reshape(1, -1)
                true = true * bundle.target_std.reshape(1, -1) + bundle.target_mean.reshape(1, -1)
            idxm = m_art > 0.5
            if np.sum(idxm) > 0:
                yt_all.append(true[idxm])
                yp_all.append(pred[idxm])
        if yt_all:
            m = calc_metrics(np.concatenate(yt_all), np.concatenate(yp_all))
        else:
            m = {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "nse": np.nan, "count": 0}
        m.update({"block_length": int(L), "loss": float(m["rmse"] ** 2) if np.isfinite(m["rmse"]) else np.nan})
        rows.append(m)
        print(f"[TEST-sarimax-L{L}] rmse={m['rmse']:.6f} mae={m['mae']:.6f} r2={m['r2']:.6f} count={m['count']}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "test_metrics_by_length.csv", index=False, encoding="utf-8-sig")
    return df


# =============================================================================
# Main entry
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--model", default=None, help="Override MODEL_NAME in config")
    parser.add_argument("--eval_only", action="store_true", help="Only evaluate existing best_model.pt for deep baselines")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.model:
        cfg["MODEL_NAME"] = args.model
    model_name = str(cfg.get("MODEL_NAME", "rnn")).lower()
    set_seed(int(cfg.get("SEED", 42)))

    out_dir = ensure_dir(cfg.get("OUTPUT_DIR", f"./results_{model_name}"))
    shutil.copyfile(args.config, out_dir / "used_config.yaml")
    save_yaml(cfg, out_dir / "resolved_config.yaml")

    bundle = load_data_bundle(cfg)
    print(f"[MODEL] {model_name}")
    print(f"[OUTPUT_DIR] {out_dir}")

    deep_models = {"rnn", "lstm", "grin", "gain", "transformer", "brits"}
    sklearn_models = {"mice", "knn", "random_forest"}

    if model_name in deep_models:
        ckpt = out_dir / "best_model.pt"
        if not args.eval_only or not ckpt.exists():
            ckpt = train_deep_model(bundle, cfg, model_name, out_dir)
        evaluate_deep_all(bundle, cfg, model_name, ckpt, out_dir)
    elif model_name in sklearn_models:
        evaluate_sklearn_imputer(bundle, cfg, model_name, out_dir)
    elif model_name == "sarimax":
        evaluate_sarimax(bundle, cfg, out_dir)
    else:
        raise ValueError(f"Unknown MODEL_NAME={model_name}")

    print("[DONE]")


if __name__ == "__main__":
    main()
