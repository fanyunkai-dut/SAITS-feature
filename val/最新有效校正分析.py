#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Effective correction analysis for the current main model:
    SAITS + bidirectional spatial residuals + meteorological residual + sigmoid source gate.

This script reloads each seed's best_model.pt and its config, reruns test evaluation under
specified missing block lengths, and extracts three effective residual corrections:

    effective_up   = source_multiplier_up   * up_correction
    effective_down = source_multiplier_down * down_correction
    effective_met  = source_multiplier_met  * met_correction

If the model output already contains *_correction_gated, that value is used directly.
For the current sigmoid-gate model, the output keys are still named source_scale_* in the
training script, but their values are sigmoid multipliers in [0, 1].

All statistics are computed only on artificial missing positions: m_art = 1.

Outputs:
- CSV summaries by length and by length × target
- line plots for mean absolute effective corrections
- line plots for relative source contributions
- source multiplier / availability plots
- SSE reduction summaries relative to the SAITS backbone
"""

import argparse
import copy
import importlib.util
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


# ============================================================
# Config / import utilities
# ============================================================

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
        "train_wq_up_down_met_sigmoid_gate_saits_clean.py",
        "train_wq_up_down_met_source_scale_gate_saits_clean.py",
        "train_wq_up_down_met_simple_add_saits_clean.py",
        "train_wq_upstream_met_residual_scale_gate_saits_clean.py",
    ]
    for name in candidates:
        p = Path(root) / name
        if p.exists():
            return p
    raise FileNotFoundError(
        "Cannot find train script. Please set main_model.train_script in effective_config_new_main.yaml."
    )


def import_train_module(
    script_path: Path,
    config_path: Path,
    seed: int,
    analysis_num_workers: int,
    batch_size_override: Optional[int] = None,
):
    """Import a train/eval script as a module after setting CONFIG_PATH."""
    os.environ["CONFIG_PATH"] = str(config_path)
    module_name = f"saits_train_module_seed_{seed}_{abs(hash(str(script_path))) % 10_000_000}"
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # Make analysis deterministic and avoid multiprocessing issues.
    if hasattr(module, "NUM_WORKERS"):
        module.NUM_WORKERS = int(analysis_num_workers)
    if hasattr(module, "PERSISTENT_WORKERS"):
        module.PERSISTENT_WORKERS = False
    if batch_size_override is not None and hasattr(module, "BATCH_SIZE"):
        module.BATCH_SIZE = int(batch_size_override)
    return module


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


# ============================================================
# Model output extraction
# ============================================================

def _effective_from_outputs(outputs: Dict[str, torch.Tensor], source: str) -> torch.Tensor:
    """Extract effective correction for one source: up/down/met."""
    gated_key = f"{source}_correction_gated"
    corr_key = f"{source}_correction"
    scale_key = f"source_scale_{source}"
    gate_key = f"source_gate_{source}"

    if gated_key in outputs:
        return outputs[gated_key]
    if scale_key in outputs and corr_key in outputs:
        return outputs[scale_key] * outputs[corr_key]
    if gate_key in outputs and corr_key in outputs:
        return outputs[gate_key] * outputs[corr_key]
    if corr_key in outputs:
        return outputs[corr_key]
    raise KeyError(f"Cannot find effective correction for source={source}. Need {gated_key} or {corr_key}.")


def get_effective_corrections(outputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _effective_from_outputs(outputs, "up"),
        _effective_from_outputs(outputs, "down"),
        _effective_from_outputs(outputs, "met"),
    )


def _source_multiplier(outputs: Dict[str, torch.Tensor], source: str, like: torch.Tensor) -> torch.Tensor:
    scale_key = f"source_scale_{source}"
    gate_key = f"source_gate_{source}"
    if scale_key in outputs:
        return outputs[scale_key]
    if gate_key in outputs:
        return outputs[gate_key]
    return torch.ones_like(like)


def get_source_multipliers(outputs: Dict[str, torch.Tensor], like: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _source_multiplier(outputs, "up", like),
        _source_multiplier(outputs, "down", like),
        _source_multiplier(outputs, "met", like),
    )


# ============================================================
# Running sums
# ============================================================

class RunningSums:
    def __init__(self, n_targets: int):
        self.n_targets = int(n_targets)
        self.reset()

    def reset(self):
        F = self.n_targets
        # Overall sums
        self.count_all = 0.0
        for name in [
            "abs_eff_up", "abs_eff_down", "abs_eff_met",
            "raw_abs_up", "raw_abs_down", "raw_abs_met",
            "scale_up", "scale_down", "scale_met",
            "up_avail", "down_avail",
            "sse_reduction", "sse_reduction_positive",
            "err_saits_sq", "err_final_sq",
        ]:
            setattr(self, f"{name}_all", 0.0)

        # Per-target sums
        self.count_t = np.zeros(F, dtype=np.float64)
        for name in [
            "abs_eff_up", "abs_eff_down", "abs_eff_met",
            "raw_abs_up", "raw_abs_down", "raw_abs_met",
            "scale_up", "scale_down", "scale_met",
            "up_avail", "down_avail",
            "sse_reduction", "sse_reduction_positive",
            "err_saits_sq", "err_final_sq",
        ]:
            setattr(self, f"{name}_t", np.zeros(F, dtype=np.float64))

    def _add_all_and_target(self, name: str, arr: np.ndarray, mask: np.ndarray):
        setattr(self, f"{name}_all", getattr(self, f"{name}_all") + float(np.sum(arr * mask)))
        setattr(self, f"{name}_t", getattr(self, f"{name}_t") + np.sum(arr * mask, axis=(0, 1)))

    def update(
        self,
        mask: np.ndarray,                 # [B,L,F]
        eff_up: np.ndarray,
        eff_down: np.ndarray,
        eff_met: np.ndarray,
        raw_up: np.ndarray,
        raw_down: np.ndarray,
        raw_met: np.ndarray,
        scale_up: np.ndarray,
        scale_down: np.ndarray,
        scale_met: np.ndarray,
        up_avail: np.ndarray,
        down_avail: np.ndarray,
        sse_reduction: np.ndarray,
        err_saits_sq: np.ndarray,
        err_final_sq: np.ndarray,
    ):
        mask = mask.astype(np.float64)
        self.count_all += float(mask.sum())
        self.count_t += mask.sum(axis=(0, 1)).astype(np.float64)

        self._add_all_and_target("abs_eff_up", np.abs(eff_up), mask)
        self._add_all_and_target("abs_eff_down", np.abs(eff_down), mask)
        self._add_all_and_target("abs_eff_met", np.abs(eff_met), mask)
        self._add_all_and_target("raw_abs_up", np.abs(raw_up), mask)
        self._add_all_and_target("raw_abs_down", np.abs(raw_down), mask)
        self._add_all_and_target("raw_abs_met", np.abs(raw_met), mask)
        self._add_all_and_target("scale_up", scale_up, mask)
        self._add_all_and_target("scale_down", scale_down, mask)
        self._add_all_and_target("scale_met", scale_met, mask)
        self._add_all_and_target("up_avail", up_avail, mask)
        self._add_all_and_target("down_avail", down_avail, mask)
        self._add_all_and_target("sse_reduction", sse_reduction, mask)
        self._add_all_and_target("sse_reduction_positive", (sse_reduction > 0).astype(np.float64), mask)
        self._add_all_and_target("err_saits_sq", err_saits_sq, mask)
        self._add_all_and_target("err_final_sq", err_final_sq, mask)

    @staticmethod
    def _safe_ratio(num: float, den: float) -> float:
        return float(num / max(den, 1e-12))

    def overall_row(self) -> Dict[str, float]:
        denom = max(self.count_all, 1.0)
        abs_up = self.abs_eff_up_all / denom
        abs_down = self.abs_eff_down_all / denom
        abs_met = self.abs_eff_met_all / denom
        total_abs = abs_up + abs_down + abs_met
        spatial_abs = abs_up + abs_down
        return {
            "count": int(round(self.count_all)),
            "mean_abs_effective_up": abs_up,
            "mean_abs_effective_down": abs_down,
            "mean_abs_effective_met": abs_met,
            "up_effective_share": self._safe_ratio(abs_up, total_abs),
            "down_effective_share": self._safe_ratio(abs_down, total_abs),
            "met_effective_share": self._safe_ratio(abs_met, total_abs),
            "spatial_effective_share": self._safe_ratio(spatial_abs, total_abs),
            "mean_abs_raw_up_correction": self.raw_abs_up_all / denom,
            "mean_abs_raw_down_correction": self.raw_abs_down_all / denom,
            "mean_abs_raw_met_correction": self.raw_abs_met_all / denom,
            "mean_source_multiplier_up": self.scale_up_all / denom,
            "mean_source_multiplier_down": self.scale_down_all / denom,
            "mean_source_multiplier_met": self.scale_met_all / denom,
            "mean_up_avail": self.up_avail_all / denom,
            "mean_down_avail": self.down_avail_all / denom,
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
            abs_down = self.abs_eff_down_t[i] / denom
            abs_met = self.abs_eff_met_t[i] / denom
            total_abs = abs_up + abs_down + abs_met
            spatial_abs = abs_up + abs_down
            rows.append({
                "target": name,
                "count": int(round(self.count_t[i])),
                "mean_abs_effective_up": abs_up,
                "mean_abs_effective_down": abs_down,
                "mean_abs_effective_met": abs_met,
                "up_effective_share": self._safe_ratio(abs_up, total_abs),
                "down_effective_share": self._safe_ratio(abs_down, total_abs),
                "met_effective_share": self._safe_ratio(abs_met, total_abs),
                "spatial_effective_share": self._safe_ratio(spatial_abs, total_abs),
                "mean_abs_raw_up_correction": self.raw_abs_up_t[i] / denom,
                "mean_abs_raw_down_correction": self.raw_abs_down_t[i] / denom,
                "mean_abs_raw_met_correction": self.raw_abs_met_t[i] / denom,
                "mean_source_multiplier_up": self.scale_up_t[i] / denom,
                "mean_source_multiplier_down": self.scale_down_t[i] / denom,
                "mean_source_multiplier_met": self.scale_met_t[i] / denom,
                "mean_up_avail": self.up_avail_t[i] / denom,
                "mean_down_avail": self.down_avail_t[i] / denom,
                "mean_sse_reduction": self.sse_reduction_t[i] / denom,
                "positive_sse_reduction_ratio": self.sse_reduction_positive_t[i] / denom,
                "mean_err_saits_sq": self.err_saits_sq_t[i] / denom,
                "mean_err_final_sq": self.err_final_sq_t[i] / denom,
            })
        return rows


# ============================================================
# Evaluation core
# ============================================================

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


def make_test_dataset(module, x_test, m_test, met_test, arrays, length: int):
    """Construct test dataset. Current main model expects upstream and downstream indices."""
    try:
        return module.WQWindowDataset(
            x_test,
            m_test,
            met_test,
            arrays.upstream_indices,
            arrays.downstream_indices,
            mode="test",
            block_lengths_override=[int(length)],
            num_blocks_override=getattr(module, "TEST_NUM_BLOCKS_PER_SAMPLE", 1),
            base_seed_override=int(getattr(module, "TEST_EVAL_BLOCK_SEED", 5051)) + int(length) * 1009,
        )
    except TypeError:
        # Fallback for older two-source code, kept only for compatibility.
        return module.WQWindowDataset(
            x_test,
            m_test,
            met_test,
            arrays.upstream_indices,
            mode="test",
            block_lengths_override=[int(length)],
            num_blocks_override=getattr(module, "TEST_NUM_BLOCKS_PER_SAMPLE", 1),
            base_seed_override=int(getattr(module, "TEST_EVAL_BLOCK_SEED", 5051)) + int(length) * 1009,
        )


def forward_model(module, model, batch):
    """Forward call supporting the current three-source model and older variants."""
    kwargs = {
        "x_in": batch["x_in"],
        "m_in": batch["m_in"],
        "up_feat": batch.get("up_feat"),
        "up_avail": batch.get("up_avail"),
        "met": batch.get("met"),
        "gap": batch.get("gap"),
    }
    if "down_feat" in batch:
        kwargs["down_feat"] = batch.get("down_feat")
    if "down_avail" in batch:
        kwargs["down_avail"] = batch.get("down_avail")
    try:
        return model(**kwargs)
    except TypeError:
        # Fallback for older forward signature.
        kwargs.pop("down_feat", None)
        kwargs.pop("down_avail", None)
        return model(**kwargs)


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

    model = build_model_from_module(module, arrays, checkpoint_path)
    target_names = list(getattr(module, "TARGET_NAMES", DEFAULT_TARGETS))
    n_targets = len(target_names)

    length_rows: List[Dict[str, Any]] = []
    target_rows: List[Dict[str, Any]] = []

    for length in lengths:
        print(f"[EVAL] seed={seed}, L={length}", flush=True)
        ds = make_test_dataset(module, x_test, m_test, met_test, arrays, int(length))
        loader = module.make_loader(ds, shuffle=False, dynamic_train=False)
        sums = RunningSums(n_targets=n_targets)

        with torch.no_grad():
            for batch in loader:
                batch = module.move_batch(batch, module.device)
                outputs = forward_model(module, model, batch)

                m_art = to_numpy(batch["m_art"]).astype(np.float64)  # [B,L,F]
                y_true = to_numpy(batch["x_true"]).astype(np.float64)

                eff_up_t, eff_down_t, eff_met_t = get_effective_corrections(outputs)
                eff_up = to_numpy(eff_up_t).astype(np.float64)
                eff_down = to_numpy(eff_down_t).astype(np.float64)
                eff_met = to_numpy(eff_met_t).astype(np.float64)

                raw_up = to_numpy(outputs.get("up_correction", eff_up_t)).astype(np.float64)
                raw_down = to_numpy(outputs.get("down_correction", eff_down_t)).astype(np.float64)
                raw_met = to_numpy(outputs.get("met_correction", eff_met_t)).astype(np.float64)

                mult_up_t, mult_down_t, mult_met_t = get_source_multipliers(outputs, eff_up_t)
                mult_up = to_numpy(mult_up_t).astype(np.float64)
                mult_down = to_numpy(mult_down_t).astype(np.float64)
                mult_met = to_numpy(mult_met_t).astype(np.float64)

                if "up_avail" in batch:
                    up_avail = to_numpy(batch["up_avail"]).astype(np.float64)
                elif "up_hard_avail" in outputs:
                    up_avail = to_numpy(outputs["up_hard_avail"]).astype(np.float64)
                else:
                    up_avail = np.zeros_like(eff_up, dtype=np.float64)

                if "down_avail" in batch:
                    down_avail = to_numpy(batch["down_avail"]).astype(np.float64)
                elif "down_hard_avail" in outputs:
                    down_avail = to_numpy(outputs["down_hard_avail"]).astype(np.float64)
                else:
                    down_avail = np.zeros_like(eff_down, dtype=np.float64)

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
                    eff_down=eff_down,
                    eff_met=eff_met,
                    raw_up=raw_up,
                    raw_down=raw_down,
                    raw_met=raw_met,
                    scale_up=mult_up,
                    scale_down=mult_down,
                    scale_met=mult_met,
                    up_avail=up_avail,
                    down_avail=down_avail,
                    sse_reduction=sse_reduction,
                    err_saits_sq=err_saits_sq,
                    err_final_sq=err_final_sq,
                )

        row = sums.overall_row()
        row.update({"seed": seed, "block_length": int(length)})
        length_rows.append(row)
        print(
            f"[L{length}] abs_eff_up={row['mean_abs_effective_up']:.6f}, "
            f"abs_eff_down={row['mean_abs_effective_down']:.6f}, "
            f"abs_eff_met={row['mean_abs_effective_met']:.6f}, "
            f"shares(up/down/met)={row['up_effective_share']:.3f}/"
            f"{row['down_effective_share']:.3f}/{row['met_effective_share']:.3f}, "
            f"sse_reduction={row['mean_sse_reduction']:.6f}, count={row['count']}",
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


# ============================================================
# Aggregation and plotting
# ============================================================

def aggregate_mean_std(df: pd.DataFrame, key_cols: Sequence[str], metric_cols: Sequence[str]) -> pd.DataFrame:
    key_cols = list(key_cols)
    metric_cols = [c for c in list(metric_cols) if c not in key_cols]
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
    out = out.loc[:, [c for c in out.columns if not str(c).startswith("index")]]
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def _line_with_std(ax, xpos, mean, std=None, label=None, marker="o"):
    ax.plot(xpos, mean, marker=marker, label=label)
    if std is not None:
        ax.fill_between(xpos, mean - std, mean + std, alpha=0.12)


def plot_effective_lines(summary: pd.DataFrame, output_dir: Path):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    x = summary["block_length"].astype(str).tolist()
    xpos = np.arange(len(x))

    # 1. absolute effective corrections
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    _line_with_std(ax, xpos, summary["mean_abs_effective_up_mean"].to_numpy(), summary.get("mean_abs_effective_up_std", None), "Upstream")
    _line_with_std(ax, xpos, summary["mean_abs_effective_down_mean"].to_numpy(), summary.get("mean_abs_effective_down_std", None), "Downstream")
    _line_with_std(ax, xpos, summary["mean_abs_effective_met_mean"].to_numpy(), summary.get("mean_abs_effective_met_std", None), "Meteorological")
    ax.set_xticks(xpos, [f"L{v}" for v in x])
    ax.set_xlabel("Missing block length")
    ax.set_ylabel("Mean absolute effective correction")
    ax.set_title("Effective upstream, downstream and meteorological corrections")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "effective_correction_by_length.png", dpi=300)
    fig.savefig(plot_dir / "effective_correction_by_length.pdf")
    plt.close(fig)

    # 2. source share
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(xpos, summary["up_effective_share_mean"] * 100, marker="o", label="Upstream share")
    ax.plot(xpos, summary["down_effective_share_mean"] * 100, marker="o", label="Downstream share")
    ax.plot(xpos, summary["met_effective_share_mean"] * 100, marker="o", label="Meteorological share")
    if "spatial_effective_share_mean" in summary.columns:
        ax.plot(xpos, summary["spatial_effective_share_mean"] * 100, marker="s", linestyle="--", label="Spatial share (up+down)")
    ax.set_xticks(xpos, [f"L{v}" for v in x])
    ax.set_xlabel("Missing block length")
    ax.set_ylabel("Effective correction share (%)")
    ax.set_title("Relative contribution of three exogenous residual sources")
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "effective_correction_share_by_length.png", dpi=300)
    fig.savefig(plot_dir / "effective_correction_share_by_length.pdf")
    plt.close(fig)

    # 3. source multipliers
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(xpos, summary["mean_source_multiplier_up_mean"], marker="o", label="source_multiplier_up")
    ax.plot(xpos, summary["mean_source_multiplier_down_mean"], marker="o", label="source_multiplier_down")
    ax.plot(xpos, summary["mean_source_multiplier_met_mean"], marker="o", label="source_multiplier_met")
    ax.axhline(1.0, linestyle="--", linewidth=1)
    ax.set_xticks(xpos, [f"L{v}" for v in x])
    ax.set_xlabel("Missing block length")
    ax.set_ylabel("Mean source multiplier")
    ax.set_title("Source multipliers by missing length")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "source_multiplier_by_length.png", dpi=300)
    fig.savefig(plot_dir / "source_multiplier_by_length.pdf")
    plt.close(fig)

    # 4. availability
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(xpos, summary["mean_up_avail_mean"], marker="o", label="Upstream availability")
    ax.plot(xpos, summary["mean_down_avail_mean"], marker="o", label="Downstream availability")
    ax.set_xticks(xpos, [f"L{v}" for v in x])
    ax.set_xlabel("Missing block length")
    ax.set_ylabel("Mean indicator-level availability")
    ax.set_title("Spatial source availability by missing length")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "spatial_availability_by_length.png", dpi=300)
    fig.savefig(plot_dir / "spatial_availability_by_length.pdf")
    plt.close(fig)

    # 5. SSE reduction
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(xpos, summary["mean_sse_reduction_mean"], marker="o")
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_xticks(xpos, [f"L{v}" for v in x])
    ax.set_xlabel("Missing block length")
    ax.set_ylabel("Mean SSE reduction relative to SAITS backbone")
    ax.set_title("Error reduction from three-source residual fusion")
    fig.tight_layout()
    fig.savefig(plot_dir / "sse_reduction_by_length.png", dpi=300)
    fig.savefig(plot_dir / "sse_reduction_by_length.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(xpos, summary["positive_sse_reduction_ratio_mean"] * 100, marker="o")
    ax.set_xticks(xpos, [f"L{v}" for v in x])
    ax.set_xlabel("Missing block length")
    ax.set_ylabel("Positive SSE reduction ratio (%)")
    ax.set_title("Proportion of points improved by three-source residual fusion")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(plot_dir / "positive_sse_reduction_ratio_by_length.png", dpi=300)
    fig.savefig(plot_dir / "positive_sse_reduction_ratio_by_length.pdf")
    plt.close(fig)


def plot_target_heatmaps(target_summary: pd.DataFrame, output_dir: Path, target_order: Sequence[str], target_short: Dict[str, str]):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("mean_abs_effective_up_mean", "Mean |effective upstream correction|", "heatmap_mean_abs_effective_up"),
        ("mean_abs_effective_down_mean", "Mean |effective downstream correction|", "heatmap_mean_abs_effective_down"),
        ("mean_abs_effective_met_mean", "Mean |effective meteorological correction|", "heatmap_mean_abs_effective_met"),
        ("up_effective_share_mean", "Upstream effective share", "heatmap_up_effective_share"),
        ("down_effective_share_mean", "Downstream effective share", "heatmap_down_effective_share"),
        ("met_effective_share_mean", "Meteorological effective share", "heatmap_met_effective_share"),
        ("spatial_effective_share_mean", "Spatial effective share (up+down)", "heatmap_spatial_effective_share"),
        ("mean_source_multiplier_up_mean", "Mean source_multiplier_up", "heatmap_mean_source_multiplier_up"),
        ("mean_source_multiplier_down_mean", "Mean source_multiplier_down", "heatmap_mean_source_multiplier_down"),
        ("mean_source_multiplier_met_mean", "Mean source_multiplier_met", "heatmap_mean_source_multiplier_met"),
        ("mean_up_avail_mean", "Mean upstream availability", "heatmap_mean_up_avail"),
        ("mean_down_avail_mean", "Mean downstream availability", "heatmap_mean_down_avail"),
        ("mean_sse_reduction_mean", "Mean SSE reduction", "heatmap_mean_sse_reduction"),
        ("positive_sse_reduction_ratio_mean", "Positive SSE reduction ratio", "heatmap_positive_sse_reduction_ratio"),
    ]

    for metric, title, fname in metrics:
        if metric not in target_summary.columns:
            continue
        pivot = target_summary.pivot(index="target", columns="block_length", values=metric)
        present_targets = [t for t in target_order if t in pivot.index]
        if present_targets:
            pivot = pivot.loc[present_targets]
        row_labels = [target_short.get(t, t) for t in pivot.index]
        col_labels = [f"L{int(c)}" for c in pivot.columns]
        arr = pivot.values.astype(float)

        fig, ax = plt.subplots(figsize=(9.2, 4.9))
        im = ax.imshow(arr, aspect="auto", cmap="RdYlGn")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(title)
        ax.set_xticks(np.arange(len(col_labels)), col_labels)
        ax.set_yticks(np.arange(len(row_labels)), row_labels)
        ax.set_xlabel("Missing block length")
        ax.set_ylabel("Water-quality indicator")
        ax.set_title(title)

        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = arr[i, j]
                if np.isfinite(val):
                    if "share" in metric or "ratio" in metric:
                        text = f"{val*100:.1f}"
                    else:
                        text = f"{val:.3f}"
                    ax.text(j, i, text, ha="center", va="center", fontsize=8, color="black")

        fig.tight_layout()
        fig.savefig(plot_dir / f"{fname}.png", dpi=300)
        fig.savefig(plot_dir / f"{fname}.pdf")
        plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="最新有效校正分析_configs.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_cfg = cfg["main_model"]
    root = str(model_cfg["root"])
    seeds = [int(x) for x in model_cfg.get("seeds", [42, 2024, 3407, 5051])]
    lengths = [int(x) for x in cfg.get("block_lengths", DEFAULT_LENGTHS)]
    output_dir = Path(cfg.get("output_dir", "effective_correction_outputs_new_main")).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_script = maybe_find_train_script(root, model_cfg.get("train_script"))
    config_candidates = model_cfg.get("config_candidates", [
        "{root}/seed_configs/saits_up_down_met_sigmoid_gate_seed{seed}.yaml",
        "{root}/seed_configs/saits_up_down_met_source_scale_gate_seed{seed}.yaml",
        "{root}/seed_configs/saits_up_down_met_simple_add_seed{seed}.yaml",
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
    print("[DONE] Three-source effective correction analysis finished.")
    print(f"[OUTPUT] {output_dir}")
    print("Main files:")
    print(f"  {output_dir / 'effective_correction_by_length_mean_std.csv'}")
    print(f"  {output_dir / 'effective_correction_by_length_target_mean_std.csv'}")
    print(f"  {output_dir / 'plots'}")
    print("=" * 88)


if __name__ == "__main__":
    main()
