#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatial-module interpretability analysis for the latest main model:
    SAITS + upstream residual + downstream residual + meteorological residual + sigmoid source gate
    (BiSpatial + Met sigmoid gate)

Purpose for paper section 4.4.2:
1) Compare stations with/without upstream neighbors. This is meaningful because the uploaded
   adjacency matrix convention is A[target, upstream] = 1, so row-zero stations are headwater/no-upstream.
2) Avoid over-interpreting the downstream no-neighbor group, because usually only one outlet station
   has no downstream neighbor. Instead, analyze downstream information mainly by:
      - downstream availability bins;
      - downstream degree groups;
      - downstream effective correction and partial down-only error reduction.
3) Analyze upstream/downstream availability bins and availability × missing-length heatmaps.
4) Analyze partial residual effects:
      SAITS backbone
      SAITS + upstream only
      SAITS + downstream only
      SAITS + spatial only (up + down)
      final model (up + down + met)

All statistics are computed on the test set only, only at artificial missing positions m_art = 1.

Expected model output keys, with flexible fallbacks:
    up_correction_gated / source_scale_up * up_correction / source_gate_up * up_correction
    down_correction_gated / source_scale_down * down_correction / source_gate_down * down_correction
    met_correction_gated / source_scale_met * met_correction / source_gate_met * met_correction

For the sigmoid model, source_scale_* may actually be sigmoid multipliers in [0,1]. The script
reports them as source multipliers.
"""

import argparse
import importlib.util
import inspect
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

DEFAULT_AVAIL_BINS = [
    ("0", -1e-12, 1e-12),
    ("(0,0.25]", 1e-12, 0.25),
    ("(0.25,0.50]", 0.25, 0.50),
    ("(0.50,0.75]", 0.50, 0.75),
    ("(0.75,1.00]", 0.75, 1.0000001),
]


# ---------------------------------------------------------------------
# Config and import utilities
# ---------------------------------------------------------------------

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
    raise FileNotFoundError(f"Cannot find {label} for seed={seed}. Tried:\n" + "\n".join(tried))


def maybe_find_train_script(root: str, configured: Optional[str]) -> Path:
    if configured:
        p = Path(configured).expanduser()
        if p.exists():
            return p
    candidates = [
        "train_wq_up_down_met_sigmoid_gate_saits_clean.py",
        "train_wq_up_down_met_source_scale_gate_saits_clean.py",
        "train_wq_up_down_met_simple_add_saits_clean.py",
        "train_wq_up_down_indicator_residual_saits_clean.py",
        "train_wq_upstream_met_residual_scale_gate_saits_clean.py",
    ]
    for name in candidates:
        p = Path(root) / name
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find train script. Please set main_model.train_script in spatial_config_new_main.yaml.")


def import_train_module(script_path: Path, config_path: Path, seed: int, analysis_num_workers: int, batch_size_override: Optional[int] = None):
    os.environ["CONFIG_PATH"] = str(config_path)
    module_name = f"saits_spatial_new_main_seed_{seed}_{abs(hash(str(script_path))) % 10_000_000}"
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


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


# ---------------------------------------------------------------------
# Model / dataset helpers
# ---------------------------------------------------------------------

def build_model_from_module(module, arrays, checkpoint_path: Path):
    ckpt = torch.load(str(checkpoint_path), map_location=module.device)
    state = ckpt.get("model_state_dict", ckpt)

    # Most generated variants use ContextSAITS(input_dim, met_dim).
    try:
        model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES), met_dim=arrays.met_std.shape[-1]).to(module.device)
    except TypeError:
        try:
            model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES)).to(module.device)
        except TypeError:
            model = module.ContextSAITS(len(module.TARGET_NAMES), arrays.met_std.shape[-1]).to(module.device)

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def instantiate_test_dataset(module, x_test, m_test, met_test, arrays, length: int):
    """Instantiate WQWindowDataset with flexible upstream/downstream signatures."""
    kwargs = dict(
        mode="test",
        block_lengths_override=[int(length)],
        num_blocks_override=getattr(module, "TEST_NUM_BLOCKS_PER_SAMPLE", 1),
        base_seed_override=int(getattr(module, "TEST_EVAL_BLOCK_SEED", 5051)) + int(length) * 1009,
    )
    up_idx = getattr(arrays, "upstream_indices", None)
    down_idx = getattr(arrays, "downstream_indices", None)

    attempts = []
    if up_idx is not None and down_idx is not None:
        attempts.append((x_test, m_test, met_test, up_idx, down_idx))
    if up_idx is not None:
        attempts.append((x_test, m_test, met_test, up_idx))
    attempts.append((x_test, m_test, met_test))

    last_err = None
    for args in attempts:
        try:
            return module.WQWindowDataset(*args, **kwargs)
        except TypeError as e:
            last_err = e
            continue
    raise TypeError(f"Cannot instantiate WQWindowDataset with known signatures. Last error: {last_err}")


def forward_model(model, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Call model.forward with keys supported by the current model signature."""
    sig = inspect.signature(model.forward)
    params = set(sig.parameters.keys())

    kwargs = {}
    for k in ["x_in", "m_in", "up_feat", "up_avail", "down_feat", "down_avail", "met", "gap"]:
        if k in params and k in batch:
            kwargs[k] = batch[k]

    # If signature is generic or old script uses fixed keyword call, fallback safely.
    if "x_in" not in kwargs and "x_in" in batch:
        kwargs["x_in"] = batch["x_in"]
    if "m_in" not in kwargs and "m_in" in batch:
        kwargs["m_in"] = batch["m_in"]

    try:
        return model(**kwargs)
    except TypeError:
        return model(
            x_in=batch["x_in"],
            m_in=batch["m_in"],
            up_feat=batch.get("up_feat"),
            up_avail=batch.get("up_avail"),
            down_feat=batch.get("down_feat"),
            down_avail=batch.get("down_avail"),
            met=batch.get("met"),
            gap=batch.get("gap"),
        )


# ---------------------------------------------------------------------
# Output extraction helpers
# ---------------------------------------------------------------------

def _correction_gated(outputs: Dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    # Direct gated output first.
    for k in [f"{prefix}_correction_gated", f"effective_{prefix}"]:
        if k in outputs:
            return outputs[k]

    raw_key = f"{prefix}_correction"
    if raw_key not in outputs:
        raise KeyError(f"Cannot find {prefix} correction in model outputs.")
    raw = outputs[raw_key]

    for scale_key in [f"source_scale_{prefix}", f"source_gate_{prefix}", f"source_multiplier_{prefix}"]:
        if scale_key in outputs:
            return outputs[scale_key] * raw
    return raw


def _source_multiplier(outputs: Dict[str, torch.Tensor], prefix: str, like: torch.Tensor) -> torch.Tensor:
    for k in [f"source_scale_{prefix}", f"source_gate_{prefix}", f"source_multiplier_{prefix}"]:
        if k in outputs:
            return outputs[k]
    return torch.ones_like(like)


def get_effective_corrections(outputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eff_up = _correction_gated(outputs, "up")
    eff_down = _correction_gated(outputs, "down")
    eff_met = _correction_gated(outputs, "met")
    return eff_up, eff_down, eff_met


def get_source_multipliers(outputs: Dict[str, torch.Tensor], eff_up: torch.Tensor, eff_down: torch.Tensor, eff_met: torch.Tensor):
    mult_up = _source_multiplier(outputs, "up", eff_up)
    mult_down = _source_multiplier(outputs, "down", eff_down)
    mult_met = _source_multiplier(outputs, "met", eff_met)
    return mult_up, mult_down, mult_met


def get_availability(batch: Dict[str, torch.Tensor], outputs: Dict[str, torch.Tensor], prefix: str, like: torch.Tensor) -> torch.Tensor:
    for k in [f"{prefix}_avail", f"{prefix}_hard_avail"]:
        if k in batch:
            return batch[k]
        if k in outputs:
            return outputs[k]
    return torch.zeros_like(like)


def get_saits_raw(outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    for k in ["reconstruction_saits_raw", "imputation_2", "x_saits_raw", "saits_raw"]:
        if k in outputs:
            return outputs[k]
    raise KeyError("Cannot find SAITS backbone output: need reconstruction_saits_raw / imputation_2 / x_saits_raw.")


# ---------------------------------------------------------------------
# Adjacency and grouping
# ---------------------------------------------------------------------

def get_adjacency_from_arrays_or_path(arrays, cfg: Dict[str, Any]) -> np.ndarray:
    adj = getattr(arrays, "adj", None)
    if adj is not None:
        A = np.asarray(adj).copy()
    else:
        adj_path = cfg.get("adj_path") or cfg.get("ADJ_PATH")
        if not adj_path:
            raise ValueError("arrays.adj not found and adj_path not configured.")
        A = pd.read_csv(Path(adj_path).expanduser(), header=None).values
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Adjacency must be square, got shape={A.shape}")
    A = A.astype(float)
    np.fill_diagonal(A, 0)
    return A


def get_station_spatial_info(arrays, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """For confirmed convention A[target, upstream] = 1:
       upstream_count[i] = row sum i
       downstream_count[i] = column sum i
    """
    A = get_adjacency_from_arrays_or_path(arrays, cfg)
    upstream_count = A.sum(axis=1).astype(int)
    downstream_count = A.sum(axis=0).astype(int)
    info = {
        "upstream_count": upstream_count,
        "downstream_count": downstream_count,
        "has_upstream": upstream_count > 0,
        "has_downstream": downstream_count > 0,
    }
    print("[INFO] adjacency convention for analysis: A[target, upstream] = 1", flush=True)
    print(f"[INFO] stations without upstream(row zero): {int((upstream_count == 0).sum())}/{len(upstream_count)} | indices={np.where(upstream_count == 0)[0].tolist()}", flush=True)
    print(f"[INFO] stations without downstream(col zero): {int((downstream_count == 0).sum())}/{len(downstream_count)} | indices={np.where(downstream_count == 0)[0].tolist()}", flush=True)
    print(f"[INFO] upstream_count min/mean/max: {upstream_count.min()}/{upstream_count.mean():.2f}/{upstream_count.max()}", flush=True)
    print(f"[INFO] downstream_count min/mean/max: {downstream_count.min()}/{downstream_count.mean():.2f}/{downstream_count.max()}", flush=True)
    return info


def make_degree_groups(counts: np.ndarray, prefix: str) -> np.ndarray:
    """Degree groups robust for small river networks:
       no_<prefix> for count=0, <prefix>_1 for count=1, <prefix>_2plus for count>=2.
    """
    labels = np.empty(len(counts), dtype=object)
    labels[counts == 0] = f"no_{prefix}"
    labels[counts == 1] = f"{prefix}_1"
    labels[counts >= 2] = f"{prefix}_2plus"
    return labels


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

class GroupStats:
    def __init__(self):
        self.count = 0.0
        self.sse_saits = 0.0
        self.sse_up_only = 0.0
        self.sse_down_only = 0.0
        self.sse_spatial_only = 0.0
        self.sse_final = 0.0
        self.abs_eff_up = 0.0
        self.abs_eff_down = 0.0
        self.abs_eff_met = 0.0
        self.mult_up = 0.0
        self.mult_down = 0.0
        self.mult_met = 0.0
        self.up_avail = 0.0
        self.down_avail = 0.0
        self.positive_sse_reduction_final = 0.0
        self.positive_sse_reduction_spatial = 0.0

    def update(
        self,
        mask: np.ndarray,
        err_saits_sq: np.ndarray,
        err_up_only_sq: np.ndarray,
        err_down_only_sq: np.ndarray,
        err_spatial_only_sq: np.ndarray,
        err_final_sq: np.ndarray,
        eff_up: np.ndarray,
        eff_down: np.ndarray,
        eff_met: np.ndarray,
        mult_up: np.ndarray,
        mult_down: np.ndarray,
        mult_met: np.ndarray,
        up_avail: np.ndarray,
        down_avail: np.ndarray,
    ):
        mask = mask.astype(np.float64)
        n = float(mask.sum())
        if n <= 0:
            return
        self.count += n
        self.sse_saits += float(np.sum(err_saits_sq * mask))
        self.sse_up_only += float(np.sum(err_up_only_sq * mask))
        self.sse_down_only += float(np.sum(err_down_only_sq * mask))
        self.sse_spatial_only += float(np.sum(err_spatial_only_sq * mask))
        self.sse_final += float(np.sum(err_final_sq * mask))
        self.abs_eff_up += float(np.sum(np.abs(eff_up) * mask))
        self.abs_eff_down += float(np.sum(np.abs(eff_down) * mask))
        self.abs_eff_met += float(np.sum(np.abs(eff_met) * mask))
        self.mult_up += float(np.sum(mult_up * mask))
        self.mult_down += float(np.sum(mult_down * mask))
        self.mult_met += float(np.sum(mult_met * mask))
        self.up_avail += float(np.sum(up_avail * mask))
        self.down_avail += float(np.sum(down_avail * mask))
        self.positive_sse_reduction_final += float(np.sum(((err_saits_sq - err_final_sq) > 0).astype(np.float64) * mask))
        self.positive_sse_reduction_spatial += float(np.sum(((err_saits_sq - err_spatial_only_sq) > 0).astype(np.float64) * mask))

    @staticmethod
    def _imp(rmse_base: float, rmse_var: float) -> float:
        return float((rmse_base - rmse_var) / max(rmse_base, 1e-12) * 100.0)

    def row(self) -> Dict[str, Any]:
        denom = max(self.count, 1.0)
        if self.count <= 0:
            rmse_saits = rmse_up = rmse_down = rmse_spatial = rmse_final = np.nan
        else:
            rmse_saits = float(np.sqrt(self.sse_saits / denom))
            rmse_up = float(np.sqrt(self.sse_up_only / denom))
            rmse_down = float(np.sqrt(self.sse_down_only / denom))
            rmse_spatial = float(np.sqrt(self.sse_spatial_only / denom))
            rmse_final = float(np.sqrt(self.sse_final / denom))

        abs_up = self.abs_eff_up / denom
        abs_down = self.abs_eff_down / denom
        abs_met = self.abs_eff_met / denom
        spatial_abs = abs_up + abs_down
        total_abs = spatial_abs + abs_met

        return {
            "count": int(round(self.count)),
            "rmse_saits_backbone": rmse_saits,
            "rmse_up_only": rmse_up,
            "rmse_down_only": rmse_down,
            "rmse_spatial_only": rmse_spatial,
            "rmse_final": rmse_final,
            "up_only_improvement_pct": self._imp(rmse_saits, rmse_up) if self.count > 0 else np.nan,
            "down_only_improvement_pct": self._imp(rmse_saits, rmse_down) if self.count > 0 else np.nan,
            "spatial_only_improvement_pct": self._imp(rmse_saits, rmse_spatial) if self.count > 0 else np.nan,
            "final_improvement_pct": self._imp(rmse_saits, rmse_final) if self.count > 0 else np.nan,
            "mean_abs_effective_up": abs_up,
            "mean_abs_effective_down": abs_down,
            "mean_abs_effective_spatial": spatial_abs,
            "mean_abs_effective_met": abs_met,
            "up_effective_share": abs_up / max(total_abs, 1e-12),
            "down_effective_share": abs_down / max(total_abs, 1e-12),
            "spatial_effective_share": spatial_abs / max(total_abs, 1e-12),
            "met_effective_share": abs_met / max(total_abs, 1e-12),
            "mean_source_multiplier_up": self.mult_up / denom,
            "mean_source_multiplier_down": self.mult_down / denom,
            "mean_source_multiplier_met": self.mult_met / denom,
            "mean_up_avail": self.up_avail / denom,
            "mean_down_avail": self.down_avail / denom,
            "positive_sse_reduction_ratio_final": self.positive_sse_reduction_final / denom,
            "positive_sse_reduction_ratio_spatial": self.positive_sse_reduction_spatial / denom,
        }


class SpatialAggregators:
    def __init__(self, avail_bins: Sequence[Tuple[str, float, float]]):
        self.avail_bins = list(avail_bins)
        self.up_station_group = {"without_upstream": GroupStats(), "with_upstream": GroupStats()}
        self.down_station_group = {"without_downstream": GroupStats(), "with_downstream": GroupStats()}
        self.up_degree_group: Dict[str, GroupStats] = {}
        self.down_degree_group: Dict[str, GroupStats] = {}
        self.up_avail_bin = {label: GroupStats() for label, _, _ in self.avail_bins}
        self.down_avail_bin = {label: GroupStats() for label, _, _ in self.avail_bins}
        self.spatial_avail_bin = {label: GroupStats() for label, _, _ in self.avail_bins}

    @staticmethod
    def _update_group_dict(group_dict: Dict[str, GroupStats], labels_per_sample: np.ndarray, base_mask: np.ndarray, *args):
        unique_labels = sorted(pd.unique(labels_per_sample).tolist())
        for lab in unique_labels:
            if lab not in group_dict:
                group_dict[lab] = GroupStats()
            sample_mask = (labels_per_sample == lab)[:, None, None].astype(np.float64)
            group_dict[lab].update(base_mask * sample_mask, *args)

    def _update_bins(self, bin_dict: Dict[str, GroupStats], values: np.ndarray, base_mask: np.ndarray, *args):
        for label, lo, hi in self.avail_bins:
            if label == "0":
                bin_mask = (values <= hi).astype(np.float64)
            else:
                bin_mask = ((values > lo) & (values <= hi)).astype(np.float64)
            bin_dict[label].update(base_mask * bin_mask, *args)

    def update_batch(
        self,
        m_art: np.ndarray,
        station_id: np.ndarray,
        has_upstream: np.ndarray,
        has_downstream: np.ndarray,
        up_degree_labels: np.ndarray,
        down_degree_labels: np.ndarray,
        err_saits_sq: np.ndarray,
        err_up_only_sq: np.ndarray,
        err_down_only_sq: np.ndarray,
        err_spatial_only_sq: np.ndarray,
        err_final_sq: np.ndarray,
        eff_up: np.ndarray,
        eff_down: np.ndarray,
        eff_met: np.ndarray,
        mult_up: np.ndarray,
        mult_down: np.ndarray,
        mult_met: np.ndarray,
        up_avail: np.ndarray,
        down_avail: np.ndarray,
    ):
        base_mask = m_art.astype(np.float64)
        stat_args = (
            err_saits_sq, err_up_only_sq, err_down_only_sq, err_spatial_only_sq, err_final_sq,
            eff_up, eff_down, eff_met, mult_up, mult_down, mult_met, up_avail, down_avail,
        )
        sid = station_id.astype(int)

        # with/without upstream/downstream station groups.
        sample_has_up = has_upstream[sid]
        self.up_station_group["with_upstream"].update(base_mask * sample_has_up[:, None, None].astype(np.float64), *stat_args)
        self.up_station_group["without_upstream"].update(base_mask * (~sample_has_up)[:, None, None].astype(np.float64), *stat_args)

        sample_has_down = has_downstream[sid]
        self.down_station_group["with_downstream"].update(base_mask * sample_has_down[:, None, None].astype(np.float64), *stat_args)
        self.down_station_group["without_downstream"].update(base_mask * (~sample_has_down)[:, None, None].astype(np.float64), *stat_args)

        # Degree groups: no / one / two-plus. This is more informative than 1 vs 27 downstream station split.
        self._update_group_dict(self.up_degree_group, up_degree_labels[sid], base_mask, *stat_args)
        self._update_group_dict(self.down_degree_group, down_degree_labels[sid], base_mask, *stat_args)

        # Availability bins at indicator level.
        spatial_avail = np.maximum(up_avail, down_avail)
        self._update_bins(self.up_avail_bin, up_avail, base_mask, *stat_args)
        self._update_bins(self.down_avail_bin, down_avail, base_mask, *stat_args)
        self._update_bins(self.spatial_avail_bin, spatial_avail, base_mask, *stat_args)

    @staticmethod
    def _rows_from_group_dict(group_dict: Dict[str, GroupStats], seed: int, length: int, col_name: str) -> List[Dict[str, Any]]:
        rows = []
        for label, stats in sorted(group_dict.items(), key=lambda x: x[0]):
            row = stats.row()
            row.update({"seed": int(seed), "block_length": int(length), col_name: label})
            rows.append(row)
        return rows

    def rows(self, seed: int, length: int) -> Dict[str, List[Dict[str, Any]]]:
        return {
            "up_station_group": self._rows_from_group_dict(self.up_station_group, seed, length, "up_station_group"),
            "down_station_group": self._rows_from_group_dict(self.down_station_group, seed, length, "down_station_group"),
            "up_degree_group": self._rows_from_group_dict(self.up_degree_group, seed, length, "up_degree_group"),
            "down_degree_group": self._rows_from_group_dict(self.down_degree_group, seed, length, "down_degree_group"),
            "up_avail_bin": self._bin_rows(self.up_avail_bin, seed, length, "up_avail_bin"),
            "down_avail_bin": self._bin_rows(self.down_avail_bin, seed, length, "down_avail_bin"),
            "spatial_avail_bin": self._bin_rows(self.spatial_avail_bin, seed, length, "spatial_avail_bin"),
        }

    def _bin_rows(self, bin_dict: Dict[str, GroupStats], seed: int, length: int, col_name: str) -> List[Dict[str, Any]]:
        rows = []
        order = {label: i for i, (label, _, _) in enumerate(self.avail_bins)}
        for label, stats in bin_dict.items():
            row = stats.row()
            row.update({
                "seed": int(seed),
                "block_length": int(length),
                col_name: label,
                f"{col_name}_order": int(order[label]),
            })
            rows.append(row)
        return rows


# ---------------------------------------------------------------------
# Evaluation core
# ---------------------------------------------------------------------

def evaluate_one_seed(
    seed: int,
    config_path: Path,
    checkpoint_path: Path,
    train_script: Path,
    lengths: Sequence[int],
    analysis_num_workers: int,
    batch_size_override: Optional[int],
    output_dir: Path,
    cfg: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    print("=" * 100, flush=True)
    print(f"[SEED] {seed}", flush=True)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[CKPT]   {checkpoint_path}", flush=True)
    print(f"[SCRIPT] {train_script}", flush=True)

    module = import_train_module(train_script, config_path, seed, analysis_num_workers, batch_size_override)
    arrays = module.prepare_arrays()
    x_train, x_val, x_test = module.split_by_time(arrays.target_true_std)
    m_train, m_val, m_test = module.split_by_time(arrays.m_orig)
    met_train, met_val, met_test = module.split_by_time(arrays.met_std)

    spatial_info = get_station_spatial_info(arrays, cfg)
    up_degree_labels = make_degree_groups(spatial_info["upstream_count"], "upstream")
    down_degree_labels = make_degree_groups(spatial_info["downstream_count"], "downstream")

    # Print degree group counts for interpretation.
    print("[INFO] upstream degree groups:", pd.Series(up_degree_labels).value_counts().to_dict(), flush=True)
    print("[INFO] downstream degree groups:", pd.Series(down_degree_labels).value_counts().to_dict(), flush=True)

    model = build_model_from_module(module, arrays, checkpoint_path)
    avail_bins = cfg.get("availability_bins", DEFAULT_AVAIL_BINS)
    avail_bins = [(str(x[0]), float(x[1]), float(x[2])) for x in avail_bins]

    all_rows: Dict[str, List[Dict[str, Any]]] = {
        "up_station_group": [],
        "down_station_group": [],
        "up_degree_group": [],
        "down_degree_group": [],
        "up_avail_bin": [],
        "down_avail_bin": [],
        "spatial_avail_bin": [],
    }

    for length in lengths:
        print(f"[EVAL] seed={seed}, L={length}", flush=True)
        ds = instantiate_test_dataset(module, x_test, m_test, met_test, arrays, int(length))
        loader = module.make_loader(ds, shuffle=False, dynamic_train=False)
        aggs = SpatialAggregators(avail_bins)

        with torch.no_grad():
            for batch in loader:
                batch = module.move_batch(batch, module.device)
                outputs = forward_model(model, batch)

                m_art = to_numpy(batch["m_art"]).astype(np.float64)
                y_true = to_numpy(batch["x_true"]).astype(np.float64)
                station_id = to_numpy(batch["station_id"]).astype(int)

                eff_up_t, eff_down_t, eff_met_t = get_effective_corrections(outputs)
                mult_up_t, mult_down_t, mult_met_t = get_source_multipliers(outputs, eff_up_t, eff_down_t, eff_met_t)
                up_avail_t = get_availability(batch, outputs, "up", eff_up_t)
                down_avail_t = get_availability(batch, outputs, "down", eff_down_t)

                eff_up = to_numpy(eff_up_t).astype(np.float64)
                eff_down = to_numpy(eff_down_t).astype(np.float64)
                eff_met = to_numpy(eff_met_t).astype(np.float64)
                mult_up = to_numpy(mult_up_t).astype(np.float64)
                mult_down = to_numpy(mult_down_t).astype(np.float64)
                mult_met = to_numpy(mult_met_t).astype(np.float64)
                up_avail = to_numpy(up_avail_t).astype(np.float64)
                down_avail = to_numpy(down_avail_t).astype(np.float64)

                saits_raw = to_numpy(get_saits_raw(outputs)).astype(np.float64)
                final = to_numpy(outputs["imputation_final"]).astype(np.float64)

                up_only = saits_raw + eff_up
                down_only = saits_raw + eff_down
                spatial_only = saits_raw + eff_up + eff_down

                err_saits_sq = (saits_raw - y_true) ** 2
                err_up_only_sq = (up_only - y_true) ** 2
                err_down_only_sq = (down_only - y_true) ** 2
                err_spatial_only_sq = (spatial_only - y_true) ** 2
                err_final_sq = (final - y_true) ** 2

                aggs.update_batch(
                    m_art=m_art,
                    station_id=station_id,
                    has_upstream=spatial_info["has_upstream"],
                    has_downstream=spatial_info["has_downstream"],
                    up_degree_labels=up_degree_labels,
                    down_degree_labels=down_degree_labels,
                    err_saits_sq=err_saits_sq,
                    err_up_only_sq=err_up_only_sq,
                    err_down_only_sq=err_down_only_sq,
                    err_spatial_only_sq=err_spatial_only_sq,
                    err_final_sq=err_final_sq,
                    eff_up=eff_up,
                    eff_down=eff_down,
                    eff_met=eff_met,
                    mult_up=mult_up,
                    mult_down=mult_down,
                    mult_met=mult_met,
                    up_avail=up_avail,
                    down_avail=down_avail,
                )

        rows_by_table = aggs.rows(seed, int(length))
        for k, rows in rows_by_table.items():
            all_rows[k].extend(rows)

        # Concise log.
        up_with = [r for r in rows_by_table["up_station_group"] if r["up_station_group"] == "with_upstream"][0]
        up_without = [r for r in rows_by_table["up_station_group"] if r["up_station_group"] == "without_upstream"][0]
        down_with = [r for r in rows_by_table["down_station_group"] if r["down_station_group"] == "with_downstream"][0]
        down_without = [r for r in rows_by_table["down_station_group"] if r["down_station_group"] == "without_downstream"][0]
        print(
            f"[L{length}] up-with spatial_imp={up_with['spatial_only_improvement_pct']:.3f}%, abs_up={up_with['mean_abs_effective_up']:.5f}; "
            f"up-without spatial_imp={up_without['spatial_only_improvement_pct']:.3f}%, abs_up={up_without['mean_abs_effective_up']:.5f}; "
            f"down-with abs_down={down_with['mean_abs_effective_down']:.5f}; "
            f"down-without abs_down={down_without['mean_abs_effective_down']:.5f}",
            flush=True,
        )

    seed_out = output_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    out = {k: pd.DataFrame(v) for k, v in all_rows.items()}
    for k, df in out.items():
        df.to_csv(seed_out / f"{k}.csv", index=False, encoding="utf-8-sig")
    return out


# ---------------------------------------------------------------------
# Aggregation and plotting
# ---------------------------------------------------------------------

def aggregate_mean_std(df: pd.DataFrame, key_cols: Sequence[str]) -> pd.DataFrame:
    key_cols = list(key_cols)
    metric_cols = [c for c in df.columns if c not in key_cols and c != "seed"]
    metric_cols = [c for c in metric_cols if pd.api.types.is_numeric_dtype(df[c])]
    metric_cols = [c for c in metric_cols if c not in key_cols]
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


def save_all_and_summary(table_name: str, dfs: List[pd.DataFrame], output_dir: Path, key_cols: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(output_dir / f"{table_name}_all_seeds.csv", index=False, encoding="utf-8-sig")
    summary = aggregate_mean_std(all_df, key_cols=key_cols)
    summary.to_csv(output_dir / f"{table_name}_mean_std.csv", index=False, encoding="utf-8-sig")
    return all_df, summary


def _line_plot(summary: pd.DataFrame, group_col: str, y_col: str, title: str, ylabel: str, output_path: Path, zero_line: bool = False):
    lengths = sorted(summary["block_length"].unique())
    x = np.arange(len(lengths))
    labels = [f"L{int(v)}" for v in lengths]
    plt.figure(figsize=(8, 5))
    for g in sorted(summary[group_col].dropna().unique()):
        sub = summary[summary[group_col] == g].sort_values("block_length")
        if y_col not in sub.columns:
            continue
        plt.plot(x, sub[y_col], marker="o", label=str(g))
    if zero_line:
        plt.axhline(0, linestyle="--", linewidth=1)
    plt.xticks(x, labels)
    plt.xlabel("Missing block length")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path.with_suffix(".png"), dpi=300)
    plt.savefig(output_path.with_suffix(".pdf"))
    plt.close()


def plot_group_lines(summaries: Dict[str, pd.DataFrame], output_dir: Path):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Upstream no/with: meaningful because 13 vs 15-like split.
    if "up_station_group" in summaries:
        s = summaries["up_station_group"]
        _line_plot(s, "up_station_group", "mean_abs_effective_up_mean",
                   "Effective upstream correction by upstream-station group",
                   "Mean |effective upstream correction|",
                   plot_dir / "up_station_group_effective_up")
        _line_plot(s, "up_station_group", "spatial_only_improvement_pct_mean",
                   "Spatial-only improvement by upstream-station group",
                   "RMSE improvement relative to SAITS backbone (%)",
                   plot_dir / "up_station_group_spatial_only_improvement", zero_line=True)

    # Downstream with/without: output but not recommended as main evidence due to 1 vs 27 split.
    if "down_station_group" in summaries:
        s = summaries["down_station_group"]
        _line_plot(s, "down_station_group", "mean_abs_effective_down_mean",
                   "Effective downstream correction by downstream-station group",
                   "Mean |effective downstream correction|",
                   plot_dir / "down_station_group_effective_down")

    # Degree groups are better for downstream than no/with split.
    for table, group_col, y, title, fname in [
        ("up_degree_group", "up_degree_group", "mean_abs_effective_up_mean", "Effective upstream correction by upstream degree", "up_degree_effective_up"),
        ("down_degree_group", "down_degree_group", "mean_abs_effective_down_mean", "Effective downstream correction by downstream degree", "down_degree_effective_down"),
        ("up_degree_group", "up_degree_group", "spatial_only_improvement_pct_mean", "Spatial-only improvement by upstream degree", "up_degree_spatial_only_improvement"),
        ("down_degree_group", "down_degree_group", "spatial_only_improvement_pct_mean", "Spatial-only improvement by downstream degree", "down_degree_spatial_only_improvement"),
    ]:
        if table in summaries:
            _line_plot(summaries[table], group_col, y, title, "Value", plot_dir / fname, zero_line=("improvement" in y))


def plot_avail_bin_lines(summary: pd.DataFrame, bin_col: str, output_dir: Path, prefix: str):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    order_col = f"{bin_col}_order"
    if order_col not in summary.columns:
        return
    pooled = aggregate_mean_std(summary, key_cols=[bin_col, order_col]).sort_values(order_col)
    labels = pooled[bin_col].tolist()
    x = np.arange(len(labels))

    metrics = [
        ("mean_abs_effective_up_mean", "Mean |effective upstream correction|", f"{prefix}_bin_effective_up"),
        ("mean_abs_effective_down_mean", "Mean |effective downstream correction|", f"{prefix}_bin_effective_down"),
        ("mean_abs_effective_spatial_mean", "Mean |effective spatial correction|", f"{prefix}_bin_effective_spatial"),
        ("spatial_only_improvement_pct_mean", "Spatial-only RMSE improvement (%)", f"{prefix}_bin_spatial_only_improvement"),
        ("final_improvement_pct_mean", "Final-model RMSE improvement (%)", f"{prefix}_bin_final_improvement"),
    ]
    for col, ylabel, fname in metrics:
        if col not in pooled.columns:
            continue
        plt.figure(figsize=(7.5, 5))
        plt.plot(x, pooled[col], marker="o")
        if "improvement" in col:
            plt.axhline(0, linestyle="--", linewidth=1)
        plt.xticks(x, labels)
        plt.xlabel(f"{prefix} availability bin")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} by {prefix} availability")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{fname}.png", dpi=300)
        plt.savefig(plot_dir / f"{fname}.pdf")
        plt.close()


def plot_avail_length_heatmaps(summary: pd.DataFrame, bin_col: str, output_dir: Path, prefix: str, bins_order: Sequence[str]):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("count_mean", "Count", f"heatmap_{prefix}_avail_x_length_count"),
        ("mean_abs_effective_up_mean", "Mean |effective upstream correction|", f"heatmap_{prefix}_avail_x_length_effective_up"),
        ("mean_abs_effective_down_mean", "Mean |effective downstream correction|", f"heatmap_{prefix}_avail_x_length_effective_down"),
        ("mean_abs_effective_spatial_mean", "Mean |effective spatial correction|", f"heatmap_{prefix}_avail_x_length_effective_spatial"),
        ("spatial_only_improvement_pct_mean", "Spatial-only RMSE improvement (%)", f"heatmap_{prefix}_avail_x_length_spatial_only_improvement"),
        ("final_improvement_pct_mean", "Final-model RMSE improvement (%)", f"heatmap_{prefix}_avail_x_length_final_improvement"),
    ]
    for metric, title, fname in metrics:
        if metric not in summary.columns:
            continue
        pivot = summary.pivot(index=bin_col, columns="block_length", values=metric).reindex(index=bins_order)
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
        plt.ylabel(f"{prefix} availability bin")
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="最新空间模块分析_configs.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_cfg = cfg["main_model"]
    root = str(model_cfg["root"])
    seeds = [int(x) for x in model_cfg.get("seeds", [42, 2024, 3407, 5051])]
    lengths = [int(x) for x in cfg.get("block_lengths", DEFAULT_LENGTHS)]
    output_dir = Path(cfg.get("output_dir", "spatial_module_outputs_new_main")).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_script = maybe_find_train_script(root, model_cfg.get("train_script"))
    config_candidates = model_cfg.get("config_candidates", [
        "{root}/seed_configs/saits_up_down_met_sigmoid_gate_seed{seed}.yaml",
        "{root}/seed_configs/saits_up_down_met_seed{seed}.yaml",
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

    all_tables: Dict[str, List[pd.DataFrame]] = {
        "up_station_group": [],
        "down_station_group": [],
        "up_degree_group": [],
        "down_degree_group": [],
        "up_avail_bin": [],
        "down_avail_bin": [],
        "spatial_avail_bin": [],
    }

    for seed in seeds:
        config_path = find_first_existing(config_candidates, root=root, seed=seed, label="config")
        ckpt_path = find_first_existing(checkpoint_candidates, root=root, seed=seed, label="best_model.pt")
        out = evaluate_one_seed(
            seed=seed,
            config_path=config_path,
            checkpoint_path=ckpt_path,
            train_script=train_script,
            lengths=lengths,
            analysis_num_workers=analysis_num_workers,
            batch_size_override=batch_size_override,
            output_dir=output_dir,
            cfg=cfg,
        )
        for k, df in out.items():
            all_tables[k].append(df)

    summaries: Dict[str, pd.DataFrame] = {}
    key_cols_map = {
        "up_station_group": ["block_length", "up_station_group"],
        "down_station_group": ["block_length", "down_station_group"],
        "up_degree_group": ["block_length", "up_degree_group"],
        "down_degree_group": ["block_length", "down_degree_group"],
        "up_avail_bin": ["block_length", "up_avail_bin", "up_avail_bin_order"],
        "down_avail_bin": ["block_length", "down_avail_bin", "down_avail_bin_order"],
        "spatial_avail_bin": ["block_length", "spatial_avail_bin", "spatial_avail_bin_order"],
    }
    for table_name, dfs in all_tables.items():
        all_df, summary = save_all_and_summary(table_name, dfs, output_dir, key_cols=key_cols_map[table_name])
        summaries[table_name] = summary

    plot_group_lines(summaries, output_dir)
    bins_order = [str(x[0]) for x in cfg.get("availability_bins", DEFAULT_AVAIL_BINS)]
    for table_name, bin_col, prefix in [
        ("up_avail_bin", "up_avail_bin", "upstream"),
        ("down_avail_bin", "down_avail_bin", "downstream"),
        ("spatial_avail_bin", "spatial_avail_bin", "spatial"),
    ]:
        if table_name in summaries:
            # line plots use all seed-level rows pooled across lengths, so pass all_seeds file reloaded.
            all_df = pd.read_csv(output_dir / f"{table_name}_all_seeds.csv")
            plot_avail_bin_lines(all_df, bin_col, output_dir, prefix)
            plot_avail_length_heatmaps(summaries[table_name], bin_col, output_dir, prefix, bins_order)

    # Write a short interpretation note reminding downstream no-neighbor imbalance.
    note = output_dir / "README_interpretation_notes.txt"
    note.write_text(
        "Spatial module analysis for BiSpatial + Met sigmoid model.\n\n"
        "Important interpretation note:\n"
        "- Upstream no/with station comparison is useful because the confirmed adjacency convention is A[target, upstream]=1, "
        "and row-zero stations represent no-upstream/headwater stations.\n"
        "- Downstream no/with station comparison is reported but should NOT be the main evidence if only one station has no downstream neighbor. "
        "For downstream information, use downstream availability bins and downstream degree groups instead.\n"
        "- Partial predictions are computed as SAITS+up, SAITS+down, and SAITS+up+down to isolate spatial effects before meteorological correction.\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print("[DONE] New-main spatial module analysis finished.")
    print(f"[OUTPUT] {output_dir}")
    print("Main files:")
    for name in summaries:
        print(f"  {output_dir / (name + '_mean_std.csv')}")
    print(f"  {output_dir / 'plots'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
