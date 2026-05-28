#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatial-module interpretability analysis for 4.4.2.

This script reloads the final source-scale-gate SAITS model from each seed's config + best_model.pt,
reruns test evaluation under specified missing block lengths, and analyzes the upstream/spatial module
in three steps:

Step 1. Station-group heterogeneity
    Compare stations without upstream neighbors vs stations with upstream neighbors.
    Metrics: RMSE of SAITS backbone, RMSE of final model, RMSE improvement, mean |effective_up|,
    mean source_scale_up, mean up_avail.

Step 2. Upstream-availability bins
    Bin artificial missing points by indicator-level upstream availability:
        up_avail = 0
        0 < up_avail <= 0.25
        0.25 < up_avail <= 0.50
        0.50 < up_avail <= 0.75
        0.75 < up_avail <= 1.00
    Metrics: mean source_scale_up, mean |effective_up|, RMSE improvement.

Step 3. Upstream availability × missing length heatmaps
    Heatmaps for RMSE improvement, mean |effective_up|, and mean source_scale_up.

Important:
- All statistics are computed on the test set only.
- All statistics are computed only at artificial missing positions: m_art = 1.
- RMSE improvement is computed relative to the SAITS backbone inside the final model:
      improvement = (RMSE_saits_backbone - RMSE_final) / RMSE_saits_backbone * 100%
  This does not require loading a separate pure-SAITS checkpoint.
"""

import argparse
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch


DEFAULT_LENGTHS = [6, 18, 42, 84, 126, 168, 210, 252]
DEFAULT_TARGETS = ["总氮", "总磷", "水温", "pH", "溶解氧"]
DEFAULT_TARGET_SHORT = {
    "总氮": "TN",
    "总磷": "TP",
    "水温": "WT",
    "pH": "pH",
    "溶解氧": "DO",
}

UP_AVAIL_BINS = [
    ("0", -1e-12, 1e-12),
    ("(0,0.25]", 1e-12, 0.25),
    ("(0.25,0.50]", 0.25, 0.50),
    ("(0.50,0.75]", 0.50, 0.75),
    ("(0.75,1.00]", 0.75, 1.0000001),
]


# -----------------------------
# Config / import utilities
# -----------------------------


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_template(template: str, root: str, seed: int) -> str:
    return template.format(root=root, seed=seed)


def find_first_existing(candidates: Sequence[str], root: str, seed: int, label: str) -> Path:
    tried = []
    for c in candidates:
        path = Path(format_template(c, root=root, seed=seed)).expanduser()
        tried.append(str(path))
        if path.exists():
            return path
    msg = "\n".join(tried)
    raise FileNotFoundError(f"Cannot find {label} for seed={seed}. Tried:\n{msg}")


def maybe_find_train_script(root: str, configured: Optional[str]) -> Path:
    if configured:
        p = Path(configured).expanduser()
        if p.exists():
            return p
    candidates = [
        "train_wq_upstream_met_residual_scale_gate_saits_clean.py",
        "train_wq_upstream_met_residual_gate_saits_clean.py",
        "train_wq_upstream_met_residual_saits_clean.py",
    ]
    for name in candidates:
        p = Path(root) / name
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find train script. Please set main_model.train_script in spatial_config.yaml.")


def import_train_module(script_path: Path, config_path: Path, seed: int, analysis_num_workers: int, batch_size_override: Optional[int] = None):
    os.environ["CONFIG_PATH"] = str(config_path)
    module_name = f"saits_spatial_module_seed_{seed}_{abs(hash(str(script_path))) % 10_000_000}"
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if hasattr(module, "NUM_WORKERS"):
        module.NUM_WORKERS = int(analysis_num_workers)
    if hasattr(module, "PERSISTENT_WORKERS"):
        module.PERSISTENT_WORKERS = False
    if batch_size_override is not None and hasattr(module, "BATCH_SIZE"):
        module.BATCH_SIZE = int(batch_size_override)
    return module


# -----------------------------
# Tensor utilities
# -----------------------------


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def get_effective_up(outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    if "up_correction_gated" in outputs:
        return outputs["up_correction_gated"]
    if "source_scale_up" in outputs and "up_correction" in outputs:
        return outputs["source_scale_up"] * outputs["up_correction"]
    if "source_gate_up" in outputs and "up_correction" in outputs:
        return outputs["source_gate_up"] * outputs["up_correction"]
    if "up_correction" in outputs:
        return outputs["up_correction"]
    raise KeyError("Cannot find upstream correction in model outputs.")


def get_source_scale_up(outputs: Dict[str, torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    if "source_scale_up" in outputs:
        return outputs["source_scale_up"]
    if "source_gate_up" in outputs:
        return outputs["source_gate_up"]
    return torch.ones_like(like)


def build_model_from_module(module, arrays, checkpoint_path: Path):
    ckpt = torch.load(str(checkpoint_path), map_location=module.device)
    state = ckpt.get("model_state_dict", ckpt)
    try:
        model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES), met_dim=arrays.met_std.shape[-1]).to(module.device)
    except TypeError:
        model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES)).to(module.device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def get_station_has_upstream(arrays) -> np.ndarray:
    """Return boolean array [S]: True if station has at least one upstream neighbor.

    IMPORTANT for the uploaded GAT支流接邻矩阵.csv:
    The station-group analysis should define a station as "without upstream" when its
    corresponding ROW is all zeros after removing the diagonal. In other words, for
    this analysis we use:

        has_upstream[i] = any(adj[i, j] == 1 for j != i)

    This differs from using arrays.upstream_indices when the training code interprets
    the matrix as source(row)->target(column). The row-based rule matches the user's
    adjacency-matrix convention for identifying headwater/no-upstream stations.
    """
    adj = getattr(arrays, "adj", None)
    if adj is not None:
        A = np.asarray(adj).copy()
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"arrays.adj must be a square matrix, got shape={A.shape}")
        np.fill_diagonal(A, 0)
        row_sums = A.sum(axis=1)
        col_sums = A.sum(axis=0)
        has_upstream = row_sums > 0
        print(
            "[INFO] station-group rule: ROW nonzero after removing diagonal => has upstream",
            flush=True,
        )
        print(
            f"[INFO] row-zero stations/no-upstream: {int((row_sums == 0).sum())}/{A.shape[0]} | "
            f"indices={np.where(row_sums == 0)[0].tolist()}",
            flush=True,
        )
        print(
            f"[INFO] column-zero stations, for reference only: {int((col_sums == 0).sum())}/{A.shape[0]} | "
            f"indices={np.where(col_sums == 0)[0].tolist()}",
            flush=True,
        )
        return np.asarray(has_upstream, dtype=bool)

    # Fallback only if arrays.adj is unavailable. This uses whatever direction the
    # training script used to construct upstream_indices.
    up_indices = getattr(arrays, "upstream_indices", None)
    if up_indices is None:
        raise ValueError("Neither arrays.adj nor arrays.upstream_indices was found.")
    print("[WARN] arrays.adj not found; falling back to arrays.upstream_indices.", flush=True)
    return np.array([len(x) > 0 for x in up_indices], dtype=bool)


# -----------------------------
# Aggregator
# -----------------------------


class GroupStats:
    def __init__(self):
        self.count = 0.0
        self.sse_saits = 0.0
        self.sse_final = 0.0
        self.abs_eff_up = 0.0
        self.scale_up = 0.0
        self.up_avail = 0.0
        self.positive_sse_reduction = 0.0

    def update(
        self,
        mask: np.ndarray,
        err_saits_sq: np.ndarray,
        err_final_sq: np.ndarray,
        eff_up: np.ndarray,
        scale_up: np.ndarray,
        up_avail: np.ndarray,
    ):
        mask = mask.astype(np.float64)
        n = float(mask.sum())
        if n <= 0:
            return
        self.count += n
        self.sse_saits += float(np.sum(err_saits_sq * mask))
        self.sse_final += float(np.sum(err_final_sq * mask))
        self.abs_eff_up += float(np.sum(np.abs(eff_up) * mask))
        self.scale_up += float(np.sum(scale_up * mask))
        self.up_avail += float(np.sum(up_avail * mask))
        self.positive_sse_reduction += float(np.sum(((err_saits_sq - err_final_sq) > 0).astype(np.float64) * mask))

    def row(self) -> Dict[str, Any]:
        denom = max(self.count, 1.0)
        rmse_saits = float(np.sqrt(self.sse_saits / denom)) if self.count > 0 else np.nan
        rmse_final = float(np.sqrt(self.sse_final / denom)) if self.count > 0 else np.nan
        imp = float((rmse_saits - rmse_final) / max(rmse_saits, 1e-12) * 100.0) if self.count > 0 else np.nan
        return {
            "count": int(round(self.count)),
            "rmse_saits_backbone": rmse_saits,
            "rmse_final": rmse_final,
            "rmse_improvement_pct": imp,
            "mean_abs_effective_up": self.abs_eff_up / denom,
            "mean_source_scale_up": self.scale_up / denom,
            "mean_up_avail": self.up_avail / denom,
            "positive_sse_reduction_ratio": self.positive_sse_reduction / denom,
        }


class SpatialAggregators:
    def __init__(self):
        self.station_group: Dict[str, GroupStats] = {
            "without_upstream": GroupStats(),
            "with_upstream": GroupStats(),
        }
        self.up_avail_bin: Dict[str, GroupStats] = {label: GroupStats() for label, _, _ in UP_AVAIL_BINS}

    def update_batch(
        self,
        m_art: np.ndarray,                 # [B,L,F]
        station_id: np.ndarray,            # [B]
        station_has_up: np.ndarray,         # [S]
        err_saits_sq: np.ndarray,           # [B,L,F]
        err_final_sq: np.ndarray,
        eff_up: np.ndarray,
        scale_up: np.ndarray,
        up_avail: np.ndarray,
    ):
        B, L, F = m_art.shape
        sample_has_up = station_has_up[station_id.astype(int)]  # [B]
        sample_has_up_mask = sample_has_up[:, None, None].astype(np.float64)
        sample_no_up_mask = (~sample_has_up)[:, None, None].astype(np.float64)

        base_mask = m_art.astype(np.float64)
        self.station_group["with_upstream"].update(
            base_mask * sample_has_up_mask, err_saits_sq, err_final_sq, eff_up, scale_up, up_avail
        )
        self.station_group["without_upstream"].update(
            base_mask * sample_no_up_mask, err_saits_sq, err_final_sq, eff_up, scale_up, up_avail
        )

        for label, lo, hi in UP_AVAIL_BINS:
            if label == "0":
                bin_mask = (up_avail <= hi).astype(np.float64)
            else:
                bin_mask = ((up_avail > lo) & (up_avail <= hi)).astype(np.float64)
            self.up_avail_bin[label].update(
                base_mask * bin_mask, err_saits_sq, err_final_sq, eff_up, scale_up, up_avail
            )

    def station_group_rows(self, seed: int, length: int) -> List[Dict[str, Any]]:
        rows = []
        for group, stats in self.station_group.items():
            row = stats.row()
            row.update({"seed": int(seed), "block_length": int(length), "station_group": group})
            rows.append(row)
        return rows

    def up_avail_bin_rows(self, seed: int, length: int) -> List[Dict[str, Any]]:
        rows = []
        for i, (label, lo, hi) in enumerate(UP_AVAIL_BINS):
            row = self.up_avail_bin[label].row()
            row.update({
                "seed": int(seed),
                "block_length": int(length),
                "up_avail_bin": label,
                "up_avail_bin_order": int(i),
                "up_avail_bin_low": float(lo),
                "up_avail_bin_high": float(hi),
            })
            rows.append(row)
        return rows


# -----------------------------
# Evaluation
# -----------------------------


def evaluate_one_seed(
    seed: int,
    config_path: Path,
    checkpoint_path: Path,
    train_script: Path,
    lengths: Sequence[int],
    analysis_num_workers: int,
    batch_size_override: Optional[int],
    output_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("=" * 88, flush=True)
    print(f"[SEED] {seed}", flush=True)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[CKPT]   {checkpoint_path}", flush=True)
    print(f"[SCRIPT] {train_script}", flush=True)

    module = import_train_module(train_script, config_path, seed, analysis_num_workers, batch_size_override)
    arrays = module.prepare_arrays()
    x_train, x_val, x_test = module.split_by_time(arrays.target_true_std)
    m_train, m_val, m_test = module.split_by_time(arrays.m_orig)
    met_train, met_val, met_test = module.split_by_time(arrays.met_std)
    station_has_up = get_station_has_upstream(arrays)
    print(f"[INFO] stations with upstream: {int(station_has_up.sum())}/{len(station_has_up)}", flush=True)
    print(f"[INFO] stations without upstream: {int((~station_has_up).sum())}/{len(station_has_up)}", flush=True)

    model = build_model_from_module(module, arrays, checkpoint_path)

    station_group_rows: List[Dict[str, Any]] = []
    up_avail_bin_rows: List[Dict[str, Any]] = []

    for length in lengths:
        print(f"[EVAL] seed={seed}, L={length}", flush=True)
        ds = module.WQWindowDataset(
            x_test,
            m_test,
            met_test,
            arrays.upstream_indices,
            mode="test",
            block_lengths_override=[int(length)],
            num_blocks_override=getattr(module, "TEST_NUM_BLOCKS_PER_SAMPLE", 1),
            base_seed_override=int(getattr(module, "TEST_EVAL_BLOCK_SEED", 5051)) + int(length) * 1009,
        )
        loader = module.make_loader(ds, shuffle=False, dynamic_train=False)
        aggs = SpatialAggregators()

        with torch.no_grad():
            for batch in loader:
                batch = module.move_batch(batch, module.device)
                outputs = model(
                    x_in=batch["x_in"],
                    m_in=batch["m_in"],
                    up_feat=batch.get("up_feat"),
                    up_avail=batch.get("up_avail"),
                    met=batch.get("met"),
                    gap=batch.get("gap"),
                )

                m_art = to_numpy(batch["m_art"]).astype(np.float64)
                y_true = to_numpy(batch["x_true"]).astype(np.float64)
                station_id = to_numpy(batch["station_id"]).astype(int)

                eff_up_t = get_effective_up(outputs)
                eff_up = to_numpy(eff_up_t).astype(np.float64)
                scale_up = to_numpy(get_source_scale_up(outputs, eff_up_t)).astype(np.float64)

                if "up_avail" in batch:
                    up_avail = to_numpy(batch["up_avail"]).astype(np.float64)
                elif "up_hard_avail" in outputs:
                    up_avail = to_numpy(outputs["up_hard_avail"]).astype(np.float64)
                else:
                    up_avail = np.zeros_like(eff_up, dtype=np.float64)

                if "reconstruction_saits_raw" in outputs:
                    saits_raw = to_numpy(outputs["reconstruction_saits_raw"]).astype(np.float64)
                elif "imputation_2" in outputs:
                    saits_raw = to_numpy(outputs["imputation_2"]).astype(np.float64)
                else:
                    raise KeyError("Cannot find SAITS backbone output: need reconstruction_saits_raw or imputation_2.")
                final = to_numpy(outputs["imputation_final"]).astype(np.float64)

                err_saits_sq = (saits_raw - y_true) ** 2
                err_final_sq = (final - y_true) ** 2

                aggs.update_batch(
                    m_art=m_art,
                    station_id=station_id,
                    station_has_up=station_has_up,
                    err_saits_sq=err_saits_sq,
                    err_final_sq=err_final_sq,
                    eff_up=eff_up,
                    scale_up=scale_up,
                    up_avail=up_avail,
                )

        rows1 = aggs.station_group_rows(seed, length)
        rows2 = aggs.up_avail_bin_rows(seed, length)
        station_group_rows.extend(rows1)
        up_avail_bin_rows.extend(rows2)

        # concise log
        with_up = [r for r in rows1 if r["station_group"] == "with_upstream"][0]
        no_up = [r for r in rows1 if r["station_group"] == "without_upstream"][0]
        print(
            f"[L{length}] with_up imp={with_up['rmse_improvement_pct']:.3f}%, "
            f"abs_up={with_up['mean_abs_effective_up']:.5f}; "
            f"without_up imp={no_up['rmse_improvement_pct']:.3f}%, "
            f"abs_up={no_up['mean_abs_effective_up']:.5f}",
            flush=True,
        )

    df_group = pd.DataFrame(station_group_rows)
    df_bin = pd.DataFrame(up_avail_bin_rows)

    seed_out = output_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    df_group.to_csv(seed_out / "station_group_spatial_stats.csv", index=False, encoding="utf-8-sig")
    df_bin.to_csv(seed_out / "up_avail_bin_spatial_stats.csv", index=False, encoding="utf-8-sig")
    return df_group, df_bin


# -----------------------------
# Aggregation and plotting
# -----------------------------


def aggregate_mean_std(df: pd.DataFrame, key_cols: Sequence[str], metric_cols: Sequence[str]) -> pd.DataFrame:
    """Group by key columns and compute mean/std for numeric metric columns safely.

    Do not aggregate any key column as a metric. Otherwise duplicated columns such as
    up_avail_bin_order can be produced if it is both a group key and a metric column.
    """
    key_cols = list(key_cols)

    # 关键修正：metric_cols 里不能包含 key_cols
    metric_cols = [c for c in list(metric_cols) if c not in key_cols]

    # 防止重复 metric 名
    metric_cols = list(dict.fromkeys(metric_cols))

    if not metric_cols:
        return df[key_cols].drop_duplicates().reset_index(drop=True)

    out = df.groupby(key_cols, as_index=False)[metric_cols].agg(["mean", "std"]).reset_index()

    cols = []
    for c in out.columns:
        if isinstance(c, tuple):
            base, stat = c
            if stat == "" or base in key_cols:
                cols.append(base)
            else:
                cols.append(f"{base}_{stat}")
        else:
            cols.append(c)

    out.columns = cols

    # 去掉 pandas 某些版本生成的 index 列
    out = out.loc[:, [c for c in out.columns if not str(c).startswith("index")]]

    # 最后一层保险：如果仍有重复列，只保留第一个
    out = out.loc[:, ~out.columns.duplicated()]

    return out


def plot_station_group(summary: pd.DataFrame, output_dir: Path):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    lengths = sorted(summary["block_length"].unique())
    x = np.arange(len(lengths))
    labels = [f"L{int(v)}" for v in lengths]

    group_labels = {
        "without_upstream": "Stations without upstream",
        "with_upstream": "Stations with upstream",
    }

    # RMSE improvement lines
    plt.figure(figsize=(8, 5))
    for g in ["without_upstream", "with_upstream"]:
        sub = summary[summary["station_group"] == g].sort_values("block_length")
        if sub.empty:
            continue
        plt.plot(x, sub["rmse_improvement_pct_mean"], marker="o", label=group_labels.get(g, g))
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xticks(x, labels)
    plt.xlabel("Missing block length")
    plt.ylabel("RMSE improvement relative to SAITS backbone (%)")
    plt.title("Spatial heterogeneity: stations with vs without upstream neighbors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "station_group_rmse_improvement.png", dpi=300)
    plt.savefig(plot_dir / "station_group_rmse_improvement.pdf")
    plt.close()

    # effective up correction lines
    plt.figure(figsize=(8, 5))
    for g in ["without_upstream", "with_upstream"]:
        sub = summary[summary["station_group"] == g].sort_values("block_length")
        if sub.empty:
            continue
        plt.plot(x, sub["mean_abs_effective_up_mean"], marker="o", label=group_labels.get(g, g))
    plt.xticks(x, labels)
    plt.xlabel("Missing block length")
    plt.ylabel("Mean |effective upstream correction|")
    plt.title("Effective upstream correction by station group")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "station_group_effective_up.png", dpi=300)
    plt.savefig(plot_dir / "station_group_effective_up.pdf")
    plt.close()


def plot_avail_bin_lines(bin_summary_all_lengths: pd.DataFrame, output_dir: Path):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    sub = bin_summary_all_lengths.sort_values("up_avail_bin_order")
    labels = sub["up_avail_bin"].tolist()
    x = np.arange(len(labels))

    metrics = [
        ("mean_source_scale_up_mean", "Mean source_scale_up", "up_avail_bin_source_scale_up"),
        ("mean_abs_effective_up_mean", "Mean |effective upstream correction|", "up_avail_bin_effective_up"),
        ("rmse_improvement_pct_mean", "RMSE improvement relative to SAITS backbone (%)", "up_avail_bin_rmse_improvement"),
    ]
    for col, ylabel, fname in metrics:
        if col not in sub.columns:
            continue
        plt.figure(figsize=(7.5, 5))
        plt.plot(x, sub[col], marker="o")
        if "improvement" in col:
            plt.axhline(0, linestyle="--", linewidth=1)
        if "source_scale" in col:
            plt.axhline(1, linestyle="--", linewidth=1)
        plt.xticks(x, labels)
        plt.xlabel("Indicator-level upstream availability bin")
        plt.ylabel(ylabel)
        plt.title(ylabel + " by upstream availability")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{fname}.png", dpi=300)
        plt.savefig(plot_dir / f"{fname}.pdf")
        plt.close()


def plot_avail_length_heatmaps(bin_summary: pd.DataFrame, output_dir: Path):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("rmse_improvement_pct_mean", "RMSE improvement relative to SAITS backbone (%)", "heatmap_up_avail_x_length_rmse_improvement"),
        ("mean_abs_effective_up_mean", "Mean |effective upstream correction|", "heatmap_up_avail_x_length_effective_up"),
        ("mean_source_scale_up_mean", "Mean source_scale_up", "heatmap_up_avail_x_length_source_scale_up"),
        ("count_mean", "Count", "heatmap_up_avail_x_length_count"),
    ]

    ordered_bins = [b[0] for b in UP_AVAIL_BINS]
    for metric, title, fname in metrics:
        if metric not in bin_summary.columns:
            continue
        pivot = bin_summary.pivot(index="up_avail_bin", columns="block_length", values=metric)
        pivot = pivot.reindex(index=ordered_bins)
        arr = pivot.values.astype(float)
        row_labels = list(pivot.index)
        col_labels = [f"L{int(c)}" for c in pivot.columns]

        plt.figure(figsize=(9, 4.8))
        cmap = "RdYlGn" if "improvement" in metric else "YlGn"
        im = plt.imshow(arr, aspect="auto", cmap=cmap)
        plt.colorbar(im, label=title)
        plt.xticks(np.arange(len(col_labels)), col_labels)
        plt.yticks(np.arange(len(row_labels)), row_labels)
        plt.xlabel("Missing block length")
        plt.ylabel("Upstream availability bin")
        plt.title(title)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                if np.isfinite(v):
                    if "count" in metric:
                        text = f"{int(round(v))}"
                    elif "improvement" in metric:
                        text = f"{v:.1f}"
                    else:
                        text = f"{v:.3f}"
                    plt.text(j, i, text, ha="center", va="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(plot_dir / f"{fname}.png", dpi=300)
        plt.savefig(plot_dir / f"{fname}.pdf")
        plt.close()


# -----------------------------
# Main
# -----------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="空间模块分析_configs.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_cfg = cfg["main_model"]
    root = str(model_cfg["root"])
    seeds = [int(x) for x in model_cfg.get("seeds", [42, 2024, 3407, 5051])]
    lengths = [int(x) for x in cfg.get("block_lengths", DEFAULT_LENGTHS)]
    output_dir = Path(cfg.get("output_dir", "spatial_module_outputs")).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_script = maybe_find_train_script(root, model_cfg.get("train_script"))
    config_candidates = model_cfg.get("config_candidates", [
        "{root}/seed_configs/saits_upstream_met_scale_gate_seed{seed}.yaml",
        "{root}/seed_configs/saits_upstream_met_gate_seed{seed}.yaml",
        "{root}/seed{seed}/results/used_config.yaml",
        "{root}/seed{seed}/results/config.yaml",
    ])
    checkpoint_candidates = model_cfg.get("checkpoint_candidates", [
        "{root}/seed{seed}/results/best_model.pt",
        "{root}/seed{seed}/best_model.pt",
    ])

    analysis_num_workers = int(cfg.get("analysis_num_workers", 0))
    batch_size_override = cfg.get("batch_size_override", None)
    batch_size_override = int(batch_size_override) if batch_size_override is not None else None

    all_group = []
    all_bin = []
    for seed in seeds:
        config_path = find_first_existing(config_candidates, root=root, seed=seed, label="config")
        ckpt_path = find_first_existing(checkpoint_candidates, root=root, seed=seed, label="best_model.pt")
        df_group, df_bin = evaluate_one_seed(
            seed=seed,
            config_path=config_path,
            checkpoint_path=ckpt_path,
            train_script=train_script,
            lengths=lengths,
            analysis_num_workers=analysis_num_workers,
            batch_size_override=batch_size_override,
            output_dir=output_dir,
        )
        all_group.append(df_group)
        all_bin.append(df_bin)

    group_all = pd.concat(all_group, ignore_index=True)
    bin_all = pd.concat(all_bin, ignore_index=True)
    group_all.to_csv(output_dir / "station_group_spatial_stats_all_seeds.csv", index=False, encoding="utf-8-sig")
    bin_all.to_csv(output_dir / "up_avail_bin_spatial_stats_all_seeds.csv", index=False, encoding="utf-8-sig")

    group_metric_cols = [c for c in group_all.columns if c not in ["seed", "block_length", "station_group"]]
    group_metric_cols = [c for c in group_metric_cols if pd.api.types.is_numeric_dtype(group_all[c])]
    group_summary = aggregate_mean_std(group_all, key_cols=["block_length", "station_group"], metric_cols=group_metric_cols)
    group_summary.to_csv(output_dir / "station_group_spatial_stats_mean_std.csv", index=False, encoding="utf-8-sig")

    bin_metric_cols = [
    c for c in bin_all.columns
    if c not in ["seed", "block_length", "up_avail_bin", "up_avail_bin_order"]]
    bin_metric_cols = [c for c in bin_metric_cols if pd.api.types.is_numeric_dtype(bin_all[c])]
    bin_summary = aggregate_mean_std(bin_all, key_cols=["block_length", "up_avail_bin", "up_avail_bin_order"], metric_cols=bin_metric_cols)
    bin_summary = bin_summary.sort_values(["block_length", "up_avail_bin_order"])
    bin_summary.to_csv(output_dir / "up_avail_bin_spatial_stats_mean_std.csv", index=False, encoding="utf-8-sig")

    # Bin summary pooled across lengths, useful for step 2 line plots.
    bin_all_lengths = aggregate_mean_std(bin_all, key_cols=["up_avail_bin", "up_avail_bin_order"], metric_cols=bin_metric_cols)
    bin_all_lengths = bin_all_lengths.sort_values("up_avail_bin_order")
    bin_all_lengths.to_csv(output_dir / "up_avail_bin_spatial_stats_pooled_lengths_mean_std.csv", index=False, encoding="utf-8-sig")

    plot_station_group(group_summary, output_dir)
    plot_avail_bin_lines(bin_all_lengths, output_dir)
    plot_avail_length_heatmaps(bin_summary, output_dir)

    print("=" * 88)
    print("[DONE] Spatial module analysis finished.")
    print(f"[OUTPUT] {output_dir}")
    print("Main files:")
    print(f"  {output_dir / 'station_group_spatial_stats_mean_std.csv'}")
    print(f"  {output_dir / 'up_avail_bin_spatial_stats_mean_std.csv'}")
    print(f"  {output_dir / 'plots'}")
    print("=" * 88)


if __name__ == "__main__":
    main()
