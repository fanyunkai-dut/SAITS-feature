#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Effective correction analysis for the final source-scale-gate SAITS model.

This script reloads each seed's best_model.pt and config, reruns test evaluation under
specified missing block lengths, and extracts:

- Effective upstream correction:
    effective_up = source_scale_up * up_correction
  If the model output already contains up_correction_gated, that value is used directly.

- Effective meteorological correction:
    effective_met = source_scale_met * met_correction
  If the model output already contains met_correction_gated, that value is used directly.

All statistics are computed only on artificial missing positions: m_art = 1.

Outputs:
- CSV summaries by length and by length × target
- line plots for mean absolute effective corrections
- line plots for upstream/met contribution share
- SSE reduction summaries relative to the SAITS backbone
"""

import argparse
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch


# -----------------------------
# Configuration utilities
# -----------------------------

DEFAULT_LENGTHS = [6, 18, 42, 84, 126, 168, 210, 252]
DEFAULT_TARGETS = ["总氮", "总磷", "水温", "pH", "溶解氧"]
DEFAULT_TARGET_SHORT = {
    "总氮": "TN",
    "总磷": "TP",
    "水温": "WT",
    "pH": "pH",
    "溶解氧": "DO",
}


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
    raise FileNotFoundError(
        "Cannot find train script. Please set main_model.train_script in correction_config.yaml."
    )


def import_train_module(script_path: Path, config_path: Path, seed: int, analysis_num_workers: int, batch_size_override: Optional[int] = None):
    """Import a train/eval script as a module after setting CONFIG_PATH."""
    os.environ["CONFIG_PATH"] = str(config_path)
    module_name = f"saits_train_module_seed_{seed}_{abs(hash(str(script_path))) % 10_000_000}"
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # Make analysis deterministic and less likely to hit DataLoader multiprocessing issues.
    if hasattr(module, "NUM_WORKERS"):
        module.NUM_WORKERS = int(analysis_num_workers)
    if hasattr(module, "PERSISTENT_WORKERS"):
        module.PERSISTENT_WORKERS = False
    if batch_size_override is not None and hasattr(module, "BATCH_SIZE"):
        module.BATCH_SIZE = int(batch_size_override)
    return module


# -----------------------------
# Tensor/stat utilities
# -----------------------------


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def masked_sum_np(arr: np.ndarray, mask: np.ndarray, axis=None) -> np.ndarray:
    return np.sum(arr * mask, axis=axis)


def safe_div(numer: np.ndarray, denom: np.ndarray) -> np.ndarray:
    return np.divide(numer, np.maximum(denom, 1e-12))


def get_effective_corrections(outputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return effective upstream and meteorological corrections from model outputs."""
    if "up_correction_gated" in outputs:
        eff_up = outputs["up_correction_gated"]
    elif "source_scale_up" in outputs and "up_correction" in outputs:
        eff_up = outputs["source_scale_up"] * outputs["up_correction"]
    elif "source_gate_up" in outputs and "up_correction" in outputs:
        eff_up = outputs["source_gate_up"] * outputs["up_correction"]
    elif "up_correction" in outputs:
        eff_up = outputs["up_correction"]
    else:
        raise KeyError("Cannot find upstream correction in model outputs.")

    if "met_correction_gated" in outputs:
        eff_met = outputs["met_correction_gated"]
    elif "source_scale_met" in outputs and "met_correction" in outputs:
        eff_met = outputs["source_scale_met"] * outputs["met_correction"]
    elif "source_gate_met" in outputs and "met_correction" in outputs:
        eff_met = outputs["source_gate_met"] * outputs["met_correction"]
    elif "met_correction" in outputs:
        eff_met = outputs["met_correction"]
    else:
        raise KeyError("Cannot find meteorological correction in model outputs.")

    return eff_up, eff_met


def get_source_scales(outputs: Dict[str, torch.Tensor], like: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if "source_scale_up" in outputs:
        scale_up = outputs["source_scale_up"]
    elif "source_gate_up" in outputs:
        scale_up = outputs["source_gate_up"]
    else:
        scale_up = torch.ones_like(like)

    if "source_scale_met" in outputs:
        scale_met = outputs["source_scale_met"]
    elif "source_gate_met" in outputs:
        scale_met = outputs["source_gate_met"]
    else:
        scale_met = torch.ones_like(like)
    return scale_up, scale_met


class RunningSums:
    def __init__(self, n_targets: int):
        self.n_targets = int(n_targets)
        self.reset()

    def reset(self):
        F = self.n_targets
        # Overall scalar sums
        self.count_all = 0.0
        self.abs_eff_up_all = 0.0
        self.abs_eff_met_all = 0.0
        self.raw_abs_up_all = 0.0
        self.raw_abs_met_all = 0.0
        self.scale_up_all = 0.0
        self.scale_met_all = 0.0
        self.up_avail_all = 0.0
        self.sse_reduction_all = 0.0
        self.sse_reduction_positive_all = 0.0
        self.err_saits_sq_all = 0.0
        self.err_final_sq_all = 0.0

        # Per target sums
        self.count_t = np.zeros(F, dtype=np.float64)
        self.abs_eff_up_t = np.zeros(F, dtype=np.float64)
        self.abs_eff_met_t = np.zeros(F, dtype=np.float64)
        self.raw_abs_up_t = np.zeros(F, dtype=np.float64)
        self.raw_abs_met_t = np.zeros(F, dtype=np.float64)
        self.scale_up_t = np.zeros(F, dtype=np.float64)
        self.scale_met_t = np.zeros(F, dtype=np.float64)
        self.up_avail_t = np.zeros(F, dtype=np.float64)
        self.sse_reduction_t = np.zeros(F, dtype=np.float64)
        self.sse_reduction_positive_t = np.zeros(F, dtype=np.float64)
        self.err_saits_sq_t = np.zeros(F, dtype=np.float64)
        self.err_final_sq_t = np.zeros(F, dtype=np.float64)

    def update(
        self,
        mask: np.ndarray,                 # [B,L,F]
        eff_up: np.ndarray,               # [B,L,F]
        eff_met: np.ndarray,
        raw_up: np.ndarray,
        raw_met: np.ndarray,
        scale_up: np.ndarray,
        scale_met: np.ndarray,
        up_avail: np.ndarray,
        sse_reduction: np.ndarray,
        err_saits_sq: np.ndarray,
        err_final_sq: np.ndarray,
    ):
        mask = mask.astype(np.float64)
        mt = mask.sum(axis=(0, 1)).astype(np.float64)  # [F]
        mall = float(mask.sum())
        self.count_all += mall
        self.count_t += mt

        self.abs_eff_up_all += float(np.sum(np.abs(eff_up) * mask))
        self.abs_eff_met_all += float(np.sum(np.abs(eff_met) * mask))
        self.raw_abs_up_all += float(np.sum(np.abs(raw_up) * mask))
        self.raw_abs_met_all += float(np.sum(np.abs(raw_met) * mask))
        self.scale_up_all += float(np.sum(scale_up * mask))
        self.scale_met_all += float(np.sum(scale_met * mask))
        self.up_avail_all += float(np.sum(up_avail * mask))
        self.sse_reduction_all += float(np.sum(sse_reduction * mask))
        self.sse_reduction_positive_all += float(np.sum((sse_reduction > 0).astype(np.float64) * mask))
        self.err_saits_sq_all += float(np.sum(err_saits_sq * mask))
        self.err_final_sq_all += float(np.sum(err_final_sq * mask))

        self.abs_eff_up_t += np.sum(np.abs(eff_up) * mask, axis=(0, 1))
        self.abs_eff_met_t += np.sum(np.abs(eff_met) * mask, axis=(0, 1))
        self.raw_abs_up_t += np.sum(np.abs(raw_up) * mask, axis=(0, 1))
        self.raw_abs_met_t += np.sum(np.abs(raw_met) * mask, axis=(0, 1))
        self.scale_up_t += np.sum(scale_up * mask, axis=(0, 1))
        self.scale_met_t += np.sum(scale_met * mask, axis=(0, 1))
        self.up_avail_t += np.sum(up_avail * mask, axis=(0, 1))
        self.sse_reduction_t += np.sum(sse_reduction * mask, axis=(0, 1))
        self.sse_reduction_positive_t += np.sum((sse_reduction > 0).astype(np.float64) * mask, axis=(0, 1))
        self.err_saits_sq_t += np.sum(err_saits_sq * mask, axis=(0, 1))
        self.err_final_sq_t += np.sum(err_final_sq * mask, axis=(0, 1))

    def overall_row(self) -> Dict[str, float]:
        denom = max(self.count_all, 1.0)
        abs_up = self.abs_eff_up_all / denom
        abs_met = self.abs_eff_met_all / denom
        total_abs = abs_up + abs_met
        return {
            "count": int(round(self.count_all)),
            "mean_abs_effective_up": abs_up,
            "mean_abs_effective_met": abs_met,
            "up_effective_share": float(abs_up / max(total_abs, 1e-12)),
            "met_effective_share": float(abs_met / max(total_abs, 1e-12)),
            "mean_abs_raw_up_correction": self.raw_abs_up_all / denom,
            "mean_abs_raw_met_correction": self.raw_abs_met_all / denom,
            "mean_source_scale_up": self.scale_up_all / denom,
            "mean_source_scale_met": self.scale_met_all / denom,
            "mean_up_avail": self.up_avail_all / denom,
            "mean_sse_reduction": self.sse_reduction_all / denom,
            "positive_sse_reduction_ratio": self.sse_reduction_positive_all / denom,
            "mean_err_saits_sq": self.err_saits_sq_all / denom,
            "mean_err_final_sq": self.err_final_sq_all / denom,
        }

    def target_rows(self, target_names: Sequence[str]) -> List[Dict[str, float]]:
        rows = []
        for i, name in enumerate(target_names):
            denom = max(self.count_t[i], 1.0)
            abs_up = self.abs_eff_up_t[i] / denom
            abs_met = self.abs_eff_met_t[i] / denom
            total_abs = abs_up + abs_met
            rows.append({
                "target": name,
                "count": int(round(self.count_t[i])),
                "mean_abs_effective_up": abs_up,
                "mean_abs_effective_met": abs_met,
                "up_effective_share": float(abs_up / max(total_abs, 1e-12)),
                "met_effective_share": float(abs_met / max(total_abs, 1e-12)),
                "mean_abs_raw_up_correction": self.raw_abs_up_t[i] / denom,
                "mean_abs_raw_met_correction": self.raw_abs_met_t[i] / denom,
                "mean_source_scale_up": self.scale_up_t[i] / denom,
                "mean_source_scale_met": self.scale_met_t[i] / denom,
                "mean_up_avail": self.up_avail_t[i] / denom,
                "mean_sse_reduction": self.sse_reduction_t[i] / denom,
                "positive_sse_reduction_ratio": self.sse_reduction_positive_t[i] / denom,
                "mean_err_saits_sq": self.err_saits_sq_t[i] / denom,
                "mean_err_final_sq": self.err_final_sq_t[i] / denom,
            })
        return rows


# -----------------------------
# Evaluation core
# -----------------------------


def build_model_from_module(module, arrays, checkpoint_path: Path):
    ckpt = torch.load(str(checkpoint_path), map_location=module.device)
    state = ckpt.get("model_state_dict", ckpt)

    # The final main model expects ContextSAITS(input_dim, met_dim).
    try:
        model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES), met_dim=arrays.met_std.shape[-1]).to(module.device)
    except TypeError:
        # Fallback for older code signatures.
        model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES)).to(module.device)

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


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
    print(f"=" * 88, flush=True)
    print(f"[SEED] {seed}", flush=True)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[CKPT]   {checkpoint_path}", flush=True)
    print(f"[SCRIPT] {train_script}", flush=True)

    module = import_train_module(train_script, config_path, seed, analysis_num_workers, batch_size_override)
    arrays = module.prepare_arrays()
    x_train, x_val, x_test = module.split_by_time(arrays.target_true_std)
    m_train, m_val, m_test = module.split_by_time(arrays.m_orig)
    met_train, met_val, met_test = module.split_by_time(arrays.met_std)

    model = build_model_from_module(module, arrays, checkpoint_path)
    target_names = list(getattr(module, "TARGET_NAMES", DEFAULT_TARGETS))
    n_targets = len(target_names)

    length_rows: List[Dict[str, Any]] = []
    target_rows: List[Dict[str, Any]] = []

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
        sums = RunningSums(n_targets=n_targets)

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

                m_art = to_numpy(batch["m_art"]).astype(np.float64)  # [B,L,F]
                y_true = to_numpy(batch["x_true"]).astype(np.float64)

                eff_up_t, eff_met_t = get_effective_corrections(outputs)
                eff_up = to_numpy(eff_up_t).astype(np.float64)
                eff_met = to_numpy(eff_met_t).astype(np.float64)

                raw_up = to_numpy(outputs.get("up_correction", eff_up_t)).astype(np.float64)
                raw_met = to_numpy(outputs.get("met_correction", eff_met_t)).astype(np.float64)

                scale_up_t, scale_met_t = get_source_scales(outputs, eff_up_t)
                scale_up = to_numpy(scale_up_t).astype(np.float64)
                scale_met = to_numpy(scale_met_t).astype(np.float64)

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
                sse_reduction = err_saits_sq - err_final_sq

                sums.update(
                    mask=m_art,
                    eff_up=eff_up,
                    eff_met=eff_met,
                    raw_up=raw_up,
                    raw_met=raw_met,
                    scale_up=scale_up,
                    scale_met=scale_met,
                    up_avail=up_avail,
                    sse_reduction=sse_reduction,
                    err_saits_sq=err_saits_sq,
                    err_final_sq=err_final_sq,
                )

        row = sums.overall_row()
        row.update({"seed": seed, "block_length": int(length)})
        length_rows.append(row)
        print(
            f"[L{length}] abs_eff_up={row['mean_abs_effective_up']:.6f}, "
            f"abs_eff_met={row['mean_abs_effective_met']:.6f}, "
            f"up_share={row['up_effective_share']:.3f}, "
            f"sse_reduction={row['mean_sse_reduction']:.6f}, "
            f"count={row['count']}",
            flush=True,
        )

        for tr in sums.target_rows(target_names):
            tr.update({"seed": seed, "block_length": int(length)})
            target_rows.append(tr)

    seed_length_df = pd.DataFrame(length_rows)
    seed_target_df = pd.DataFrame(target_rows)

    seed_out = output_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    seed_length_df.to_csv(seed_out / "effective_correction_by_length.csv", index=False, encoding="utf-8-sig")
    seed_target_df.to_csv(seed_out / "effective_correction_by_length_target.csv", index=False, encoding="utf-8-sig")

    return seed_length_df, seed_target_df


# -----------------------------
# Aggregation and plotting
# -----------------------------


def aggregate_mean_std(df: pd.DataFrame, key_cols: Sequence[str], metric_cols: Sequence[str]) -> pd.DataFrame:
    out = df.groupby(list(key_cols), as_index=False)[list(metric_cols)].agg(["mean", "std"]).reset_index()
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
    out = out.loc[:, [c for c in out.columns if not str(c).startswith("index")]]
    return out


def plot_effective_lines(summary: pd.DataFrame, output_dir: Path):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    x = summary["block_length"].astype(str).tolist()
    xpos = np.arange(len(x))

    # 1. absolute effective corrections
    plt.figure(figsize=(8, 5))
    plt.plot(xpos, summary["mean_abs_effective_up_mean"], marker="o", label="Effective upstream correction")
    plt.plot(xpos, summary["mean_abs_effective_met_mean"], marker="o", label="Effective meteorological correction")
    if "mean_abs_effective_up_std" in summary.columns:
        plt.fill_between(
            xpos,
            summary["mean_abs_effective_up_mean"] - summary["mean_abs_effective_up_std"],
            summary["mean_abs_effective_up_mean"] + summary["mean_abs_effective_up_std"],
            alpha=0.15,
        )
    if "mean_abs_effective_met_std" in summary.columns:
        plt.fill_between(
            xpos,
            summary["mean_abs_effective_met_mean"] - summary["mean_abs_effective_met_std"],
            summary["mean_abs_effective_met_mean"] + summary["mean_abs_effective_met_std"],
            alpha=0.15,
        )
    plt.xticks(xpos, [f"L{v}" for v in x])
    plt.xlabel("Missing block length")
    plt.ylabel("Mean absolute effective correction")
    plt.title("Effective upstream vs meteorological corrections")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "effective_correction_by_length.png", dpi=300)
    plt.savefig(plot_dir / "effective_correction_by_length.pdf")
    plt.close()

    # 2. effective share
    plt.figure(figsize=(8, 5))
    plt.plot(xpos, summary["up_effective_share_mean"] * 100, marker="o", label="Upstream share")
    plt.plot(xpos, summary["met_effective_share_mean"] * 100, marker="o", label="Meteorological share")
    plt.xticks(xpos, [f"L{v}" for v in x])
    plt.xlabel("Missing block length")
    plt.ylabel("Effective correction share (%)")
    plt.title("Relative contribution of upstream and meteorological corrections")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "effective_correction_share_by_length.png", dpi=300)
    plt.savefig(plot_dir / "effective_correction_share_by_length.pdf")
    plt.close()

    # 3. source scales
    plt.figure(figsize=(8, 5))
    plt.plot(xpos, summary["mean_source_scale_up_mean"], marker="o", label="source_scale_up")
    plt.plot(xpos, summary["mean_source_scale_met_mean"], marker="o", label="source_scale_met")
    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.xticks(xpos, [f"L{v}" for v in x])
    plt.xlabel("Missing block length")
    plt.ylabel("Mean source scale")
    plt.title("Source scale by missing length")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "source_scale_by_length.png", dpi=300)
    plt.savefig(plot_dir / "source_scale_by_length.pdf")
    plt.close()

    # 4. SSE reduction and positive ratio
    plt.figure(figsize=(8, 5))
    plt.plot(xpos, summary["mean_sse_reduction_mean"], marker="o")
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.xticks(xpos, [f"L{v}" for v in x])
    plt.xlabel("Missing block length")
    plt.ylabel("Mean SSE reduction relative to SAITS backbone")
    plt.title("Error reduction from exogenous residual fusion")
    plt.tight_layout()
    plt.savefig(plot_dir / "sse_reduction_by_length.png", dpi=300)
    plt.savefig(plot_dir / "sse_reduction_by_length.pdf")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(xpos, summary["positive_sse_reduction_ratio_mean"] * 100, marker="o")
    plt.xticks(xpos, [f"L{v}" for v in x])
    plt.xlabel("Missing block length")
    plt.ylabel("Positive SSE reduction ratio (%)")
    plt.title("Proportion of points improved by exogenous residual fusion")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(plot_dir / "positive_sse_reduction_ratio_by_length.png", dpi=300)
    plt.savefig(plot_dir / "positive_sse_reduction_ratio_by_length.pdf")
    plt.close()


def plot_target_heatmaps(target_summary: pd.DataFrame, output_dir: Path, target_order: Sequence[str], target_short: Dict[str, str]):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("mean_abs_effective_up_mean", "Mean |effective upstream correction|"),
        ("mean_abs_effective_met_mean", "Mean |effective meteorological correction|"),
        ("up_effective_share_mean", "Upstream effective share"),
        ("mean_source_scale_up_mean", "Mean source_scale_up"),
        ("mean_source_scale_met_mean", "Mean source_scale_met"),
        ("mean_sse_reduction_mean", "Mean SSE reduction"),
        ("positive_sse_reduction_ratio_mean", "Positive SSE reduction ratio"),
    ]

    for metric, title in metrics:
        if metric not in target_summary.columns:
            continue
        pivot = target_summary.pivot(index="target", columns="block_length", values=metric)
        # Reorder targets and convert names.
        present_targets = [t for t in target_order if t in pivot.index]
        if present_targets:
            pivot = pivot.loc[present_targets]
        row_labels = [target_short.get(t, t) for t in pivot.index]
        col_labels = [f"L{int(c)}" for c in pivot.columns]
        arr = pivot.values.astype(float)

        plt.figure(figsize=(9, 4.8))
        im = plt.imshow(arr, aspect="auto", cmap="RdYlGn")
        plt.colorbar(im, label=title)
        plt.xticks(np.arange(len(col_labels)), col_labels)
        plt.yticks(np.arange(len(row_labels)), row_labels)
        plt.xlabel("Missing block length")
        plt.ylabel("Water-quality indicator")
        plt.title(title)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = arr[i, j]
                if np.isfinite(val):
                    if "share" in metric or "ratio" in metric:
                        text = f"{val*100:.1f}"
                    else:
                        text = f"{val:.3f}"
                    plt.text(j, i, text, ha="center", va="center", fontsize=8)
        plt.tight_layout()
        fname = metric.replace("_mean", "")
        plt.savefig(plot_dir / f"heatmap_{fname}.png", dpi=300)
        plt.savefig(plot_dir / f"heatmap_{fname}.pdf")
        plt.close()


# -----------------------------
# Main
# -----------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="有效校正分析_configs.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_cfg = cfg["main_model"]
    root = str(model_cfg["root"])
    seeds = [int(x) for x in model_cfg.get("seeds", [42, 2024, 3407, 5051])]
    lengths = [int(x) for x in cfg.get("block_lengths", DEFAULT_LENGTHS)]
    output_dir = Path(cfg.get("output_dir", "effective_correction_outputs")).expanduser()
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

    all_length_dfs = []
    all_target_dfs = []

    for seed in seeds:
        config_path = find_first_existing(config_candidates, root=root, seed=seed, label="config")
        ckpt_path = find_first_existing(checkpoint_candidates, root=root, seed=seed, label="best_model.pt")
        length_df, target_df = evaluate_one_seed(
            seed=seed,
            config_path=config_path,
            checkpoint_path=ckpt_path,
            train_script=train_script,
            lengths=lengths,
            analysis_num_workers=analysis_num_workers,
            batch_size_override=batch_size_override,
            output_dir=output_dir,
        )
        all_length_dfs.append(length_df)
        all_target_dfs.append(target_df)

    all_length = pd.concat(all_length_dfs, ignore_index=True)
    all_target = pd.concat(all_target_dfs, ignore_index=True)

    all_length.to_csv(output_dir / "effective_correction_by_length_all_seeds.csv", index=False, encoding="utf-8-sig")
    all_target.to_csv(output_dir / "effective_correction_by_length_target_all_seeds.csv", index=False, encoding="utf-8-sig")

    metric_cols = [c for c in all_length.columns if c not in ["seed", "block_length"]]
    metric_cols = [c for c in metric_cols if pd.api.types.is_numeric_dtype(all_length[c])]
    length_summary = aggregate_mean_std(all_length, key_cols=["block_length"], metric_cols=metric_cols)
    length_summary.to_csv(output_dir / "effective_correction_by_length_mean_std.csv", index=False, encoding="utf-8-sig")

    target_metric_cols = [c for c in all_target.columns if c not in ["seed", "block_length", "target"]]
    target_metric_cols = [c for c in target_metric_cols if pd.api.types.is_numeric_dtype(all_target[c])]
    target_summary = aggregate_mean_std(all_target, key_cols=["block_length", "target"], metric_cols=target_metric_cols)
    target_summary.to_csv(output_dir / "effective_correction_by_length_target_mean_std.csv", index=False, encoding="utf-8-sig")

    target_names = cfg.get("target_names", DEFAULT_TARGETS)
    target_short = copy.deepcopy(DEFAULT_TARGET_SHORT)
    target_short.update(cfg.get("target_short_names", {}))

    plot_effective_lines(length_summary, output_dir)
    plot_target_heatmaps(target_summary, output_dir, target_order=target_names, target_short=target_short)

    print("=" * 88)
    print("[DONE] Effective correction analysis finished.")
    print(f"[OUTPUT] {output_dir}")
    print("Main files:")
    print(f"  {output_dir / 'effective_correction_by_length_mean_std.csv'}")
    print(f"  {output_dir / 'effective_correction_by_length_target_mean_std.csv'}")
    print(f"  {output_dir / 'plots'}")
    print("=" * 88)


if __name__ == "__main__":
    main()
