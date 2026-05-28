#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Meteorological-event analysis for the current main model:
    SAITS + upstream residual + downstream residual + meteorological residual + sigmoid source gate.

Purpose:
- Re-run test-set evaluation for each seed and each missing-block length.
- Stratify artificial missing positions by meteorological events, e.g. dry / rain / heavy rain.
- Compare SAITS backbone, met-only residual correction, spatial-only residual correction, and final model.
- Quantify whether meteorological correction is stronger under rainfall / high-intensity / wet antecedent events.

All statistics are computed only at artificially masked positions m_art=1.
The script uses the internal SAITS backbone output from the same trained model as the baseline:
    outputs["reconstruction_saits_raw"]
This avoids having to load a separate pure-SAITs checkpoint and keeps the event split exactly matched.
"""

import argparse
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
DEFAULT_TARGET_SHORT = {"总氮": "TN", "总磷": "TP", "水温": "WT", "pH": "pH", "溶解氧": "DO"}

# ============================================================
# Basic utilities
# ============================================================

def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_template(template: str, root: str, seed: int) -> str:
    return template.format(root=root, seed=seed)


def find_first_existing(candidates: Sequence[str], root: str, seed: int, label: str) -> Path:
    tried = []
    for c in candidates:
        p = Path(format_template(c, root=root, seed=seed)).expanduser()
        tried.append(str(p))
        if p.exists():
            return p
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
    ]
    for name in candidates:
        p = Path(root) / name
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find train script. Set main_model.train_script in config.")


def import_train_module(script_path: Path, config_path: Path, seed: int, analysis_num_workers: int, batch_size_override: Optional[int]):
    os.environ["CONFIG_PATH"] = str(config_path)
    module_name = f"saits_train_module_met_event_seed_{seed}_{abs(hash(str(script_path))) % 10_000_000}"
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

# ============================================================
# Model output helpers
# ============================================================

def _effective_from_outputs(outputs: Dict[str, torch.Tensor], source: str) -> torch.Tensor:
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
    raise KeyError(f"Cannot find correction for source={source}")


def get_effective_corrections(outputs: Dict[str, torch.Tensor]):
    return (_effective_from_outputs(outputs, "up"), _effective_from_outputs(outputs, "down"), _effective_from_outputs(outputs, "met"))


def _source_multiplier(outputs: Dict[str, torch.Tensor], source: str, like: torch.Tensor) -> torch.Tensor:
    if f"source_scale_{source}" in outputs:
        return outputs[f"source_scale_{source}"]
    if f"source_gate_{source}" in outputs:
        return outputs[f"source_gate_{source}"]
    return torch.ones_like(like)


def get_source_multipliers(outputs: Dict[str, torch.Tensor], like: torch.Tensor):
    return (_source_multiplier(outputs, "up", like), _source_multiplier(outputs, "down", like), _source_multiplier(outputs, "met", like))

# ============================================================
# Evaluation helpers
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
    return module.WQWindowDataset(
        x_test, m_test, met_test,
        arrays.upstream_indices, arrays.downstream_indices,
        mode="test",
        block_lengths_override=[int(length)],
        num_blocks_override=getattr(module, "TEST_NUM_BLOCKS_PER_SAMPLE", 1),
        base_seed_override=int(getattr(module, "TEST_EVAL_BLOCK_SEED", 5051)) + int(length) * 1009,
    )


def forward_model(module, model, batch):
    return model(
        x_in=batch["x_in"],
        m_in=batch["m_in"],
        up_feat=batch["up_feat"],
        up_avail=batch["up_avail"],
        down_feat=batch["down_feat"],
        down_avail=batch["down_avail"],
        met=batch["met"],
        gap=batch.get("gap"),
    )

# ============================================================
# Event schemes
# ============================================================

def raw_met_from_std(met_std: np.ndarray, met_mean: np.ndarray, met_std_val: np.ndarray) -> np.ndarray:
    return met_std * met_std_val.reshape(1, 1, -1) + met_mean.reshape(1, 1, -1)


def compute_event_thresholds(met_test_std: np.ndarray, arrays, met_names: Sequence[str], schemes: List[Dict[str, Any]]) -> pd.DataFrame:
    """Compute event thresholds from the full test split raw meteorology, pooled across time and stations."""
    if met_test_std.shape[-1] == 0:
        raise ValueError("No meteorological features found in the loaded model/config.")
    met_raw = raw_met_from_std(met_test_std, arrays.met_mean, arrays.met_std_val)  # [T,S,M]
    rows = []
    for sc in schemes:
        var = sc["variable"]
        if var not in met_names:
            print(f"[WARN] event variable {var} not in met feature names; skip threshold computation", flush=True)
            continue
        idx = met_names.index(var)
        vals = met_raw[:, :, idx].reshape(-1)
        vals = vals[np.isfinite(vals)]
        method = sc.get("method", "dry_q75")
        row = {"event_set": sc["name"], "variable": var, "method": method, "n_values": int(vals.size)}
        if vals.size == 0:
            row.update({"q50": np.nan, "q75": np.nan, "q90": np.nan, "dry_threshold": np.nan})
        else:
            row.update({
                "q50": float(np.quantile(vals, 0.50)),
                "q75": float(np.quantile(vals, 0.75)),
                "q90": float(np.quantile(vals, 0.90)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            })
            if method == "dry_q75":
                dry_thr = float(sc.get("dry_threshold", 0.0))
                eps = float(sc.get("dry_epsilon", 1e-8))
                positive = vals[vals > dry_thr + eps]
                if positive.size >= 10:
                    hq = float(sc.get("heavy_quantile", 0.75))
                    row["dry_threshold"] = dry_thr
                    row["heavy_threshold"] = float(np.quantile(positive, hq))
                    row["extreme_threshold"] = float(np.quantile(positive, float(sc.get("extreme_quantile", 0.90))))
                    row["n_positive"] = int(positive.size)
                else:
                    # fallback: use all-value quantile when no clear zero/nonzero separation exists
                    row["dry_threshold"] = float(np.quantile(vals, float(sc.get("low_quantile", 0.50))))
                    row["heavy_threshold"] = float(np.quantile(vals, float(sc.get("heavy_quantile", 0.75))))
                    row["extreme_threshold"] = float(np.quantile(vals, float(sc.get("extreme_quantile", 0.90))))
                    row["n_positive"] = int(positive.size)
            elif method == "quantile3":
                row["low_threshold"] = float(np.quantile(vals, float(sc.get("q_low", 0.50))))
                row["high_threshold"] = float(np.quantile(vals, float(sc.get("q_high", 0.75))))
            else:
                raise ValueError(f"Unknown event method: {method}")
        rows.append(row)
    return pd.DataFrame(rows)


def classify_event_values(values: np.ndarray, scheme: Dict[str, Any], thr_row: pd.Series) -> np.ndarray:
    """Return object array [B,L] of event labels for one variable raw values."""
    method = scheme.get("method", "dry_q75")
    labels = np.empty(values.shape, dtype=object)
    if method == "dry_q75":
        dry_thr = float(thr_row.get("dry_threshold", scheme.get("dry_threshold", 0.0)))
        heavy_thr = float(thr_row.get("heavy_threshold", np.nan))
        extreme_thr = float(thr_row.get("extreme_threshold", np.nan))
        # Default 3 bins: dry / rain_nonheavy / heavy_rain.
        labels[:] = "rain_nonheavy"
        labels[values <= dry_thr + float(scheme.get("dry_epsilon", 1e-8))] = "dry"
        labels[values > heavy_thr] = "heavy_rain"
        if bool(scheme.get("use_extreme_bin", False)) and np.isfinite(extreme_thr):
            labels[(values > heavy_thr) & (values <= extreme_thr)] = "heavy_rain"
            labels[values > extreme_thr] = "extreme_rain"
    elif method == "quantile3":
        low_thr = float(thr_row["low_threshold"])
        high_thr = float(thr_row["high_threshold"])
        labels[:] = "moderate"
        labels[values <= low_thr] = "low"
        labels[values > high_thr] = "high"
    else:
        raise ValueError(f"Unknown event method: {method}")
    labels[~np.isfinite(values)] = "missing_met"
    return labels

# ============================================================
# Metric accumulation
# ============================================================

def empty_sums() -> Dict[str, float]:
    return {
        "count": 0.0,
        "sum_abs_err_backbone": 0.0,
        "sum_sq_err_backbone": 0.0,
        "sum_abs_err_final": 0.0,
        "sum_sq_err_final": 0.0,
        "sum_sq_err_met_only": 0.0,
        "sum_sq_err_spatial_only": 0.0,
        "sum_abs_eff_up": 0.0,
        "sum_abs_eff_down": 0.0,
        "sum_abs_eff_met": 0.0,
        "sum_source_mult_up": 0.0,
        "sum_source_mult_down": 0.0,
        "sum_source_mult_met": 0.0,
        "sum_up_avail": 0.0,
        "sum_down_avail": 0.0,
        "sum_sse_reduction_final": 0.0,
        "sum_sse_reduction_met_only": 0.0,
        "sum_sse_reduction_spatial_only": 0.0,
        "sum_positive_final": 0.0,
        "sum_event_value": 0.0,
    }


def add_to_sums(d: Dict[str, float], mask: np.ndarray, y_true: np.ndarray, pred_backbone: np.ndarray, pred_final: np.ndarray,
                pred_met_only: np.ndarray, pred_spatial_only: np.ndarray,
                eff_up: np.ndarray, eff_down: np.ndarray, eff_met: np.ndarray,
                mult_up: np.ndarray, mult_down: np.ndarray, mult_met: np.ndarray,
                up_avail: np.ndarray, down_avail: np.ndarray,
                event_values_2d: np.ndarray):
    m = mask.astype(np.float64)
    c = float(m.sum())
    if c <= 0:
        return
    eb = pred_backbone - y_true
    ef = pred_final - y_true
    em = pred_met_only - y_true
    es = pred_spatial_only - y_true
    d["count"] += c
    d["sum_abs_err_backbone"] += float(np.sum(np.abs(eb) * m))
    d["sum_sq_err_backbone"] += float(np.sum((eb ** 2) * m))
    d["sum_abs_err_final"] += float(np.sum(np.abs(ef) * m))
    d["sum_sq_err_final"] += float(np.sum((ef ** 2) * m))
    d["sum_sq_err_met_only"] += float(np.sum((em ** 2) * m))
    d["sum_sq_err_spatial_only"] += float(np.sum((es ** 2) * m))
    d["sum_abs_eff_up"] += float(np.sum(np.abs(eff_up) * m))
    d["sum_abs_eff_down"] += float(np.sum(np.abs(eff_down) * m))
    d["sum_abs_eff_met"] += float(np.sum(np.abs(eff_met) * m))
    d["sum_source_mult_up"] += float(np.sum(mult_up * m))
    d["sum_source_mult_down"] += float(np.sum(mult_down * m))
    d["sum_source_mult_met"] += float(np.sum(mult_met * m))
    d["sum_up_avail"] += float(np.sum(up_avail * m))
    d["sum_down_avail"] += float(np.sum(down_avail * m))
    sse_red_final = (eb ** 2) - (ef ** 2)
    sse_red_met = (eb ** 2) - (em ** 2)
    sse_red_sp = (eb ** 2) - (es ** 2)
    d["sum_sse_reduction_final"] += float(np.sum(sse_red_final * m))
    d["sum_sse_reduction_met_only"] += float(np.sum(sse_red_met * m))
    d["sum_sse_reduction_spatial_only"] += float(np.sum(sse_red_sp * m))
    d["sum_positive_final"] += float(np.sum((sse_red_final > 0).astype(np.float64) * m))
    # event_values_2d [B,L] -> broadcast to [B,L,F]
    d["sum_event_value"] += float(np.sum(event_values_2d[:, :, None] * m))


def finalize_row(key: Dict[str, Any], d: Dict[str, float]) -> Dict[str, Any]:
    c = max(float(d["count"]), 1.0)
    rmse_b = float(np.sqrt(d["sum_sq_err_backbone"] / c))
    rmse_f = float(np.sqrt(d["sum_sq_err_final"] / c))
    rmse_m = float(np.sqrt(d["sum_sq_err_met_only"] / c))
    rmse_s = float(np.sqrt(d["sum_sq_err_spatial_only"] / c))
    abs_up = d["sum_abs_eff_up"] / c
    abs_down = d["sum_abs_eff_down"] / c
    abs_met = d["sum_abs_eff_met"] / c
    total_abs = max(abs_up + abs_down + abs_met, 1e-12)
    return {
        **key,
        "count": int(round(d["count"])),
        "mae_backbone": d["sum_abs_err_backbone"] / c,
        "mae_final": d["sum_abs_err_final"] / c,
        "rmse_backbone": rmse_b,
        "rmse_final": rmse_f,
        "rmse_met_only": rmse_m,
        "rmse_spatial_only": rmse_s,
        "final_rmse_improvement_pct": (rmse_b - rmse_f) / max(rmse_b, 1e-12) * 100.0,
        "met_only_rmse_improvement_pct": (rmse_b - rmse_m) / max(rmse_b, 1e-12) * 100.0,
        "spatial_only_rmse_improvement_pct": (rmse_b - rmse_s) / max(rmse_b, 1e-12) * 100.0,
        "mean_abs_effective_up": abs_up,
        "mean_abs_effective_down": abs_down,
        "mean_abs_effective_met": abs_met,
        "up_effective_share": abs_up / total_abs,
        "down_effective_share": abs_down / total_abs,
        "met_effective_share": abs_met / total_abs,
        "spatial_effective_share": (abs_up + abs_down) / total_abs,
        "mean_source_multiplier_up": d["sum_source_mult_up"] / c,
        "mean_source_multiplier_down": d["sum_source_mult_down"] / c,
        "mean_source_multiplier_met": d["sum_source_mult_met"] / c,
        "mean_up_avail": d["sum_up_avail"] / c,
        "mean_down_avail": d["sum_down_avail"] / c,
        "mean_sse_reduction_final": d["sum_sse_reduction_final"] / c,
        "mean_sse_reduction_met_only": d["sum_sse_reduction_met_only"] / c,
        "mean_sse_reduction_spatial_only": d["sum_sse_reduction_spatial_only"] / c,
        "positive_sse_reduction_ratio_final": d["sum_positive_final"] / c,
        "mean_event_value": d["sum_event_value"] / c,
    }

# ============================================================
# Main evaluation
# ============================================================

def evaluate_one_seed(seed: int, config_path: Path, ckpt_path: Path, train_script: Path, lengths: Sequence[int],
                      schemes: List[Dict[str, Any]], output_dir: Path,
                      analysis_num_workers: int, batch_size_override: Optional[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("=" * 88, flush=True)
    print(f"[SEED] {seed}", flush=True)
    print(f"[CONFIG] {config_path}", flush=True)
    print(f"[CKPT] {ckpt_path}", flush=True)
    module = import_train_module(train_script, config_path, seed, analysis_num_workers, batch_size_override)
    arrays = module.prepare_arrays()
    x_train, x_val, x_test = module.split_by_time(arrays.target_true_std)
    m_train, m_val, m_test = module.split_by_time(arrays.m_orig)
    met_train, met_val, met_test = module.split_by_time(arrays.met_std)
    model = build_model_from_module(module, arrays, ckpt_path)

    target_names = list(getattr(module, "TARGET_NAMES", DEFAULT_TARGETS))
    met_names = list(getattr(module, "METEOROLOGICAL_FEATURE_NAMES", []))
    thresholds = compute_event_thresholds(met_test, arrays, met_names, schemes)
    thresholds.to_csv(output_dir / f"event_thresholds_seed{seed}.csv", index=False, encoding="utf-8-sig")

    all_sums: Dict[Tuple, Dict[str, float]] = {}

    def get_sums(key: Tuple) -> Dict[str, float]:
        if key not in all_sums:
            all_sums[key] = empty_sums()
        return all_sums[key]

    threshold_map = {(r["event_set"]): r for _, r in thresholds.iterrows()}

    for length in lengths:
        print(f"[EVAL] seed={seed}, L={length}", flush=True)
        ds = make_test_dataset(module, x_test, m_test, met_test, arrays, int(length))
        loader = module.make_loader(ds, shuffle=False, dynamic_train=False)
        with torch.no_grad():
            for batch in loader:
                batch = module.move_batch(batch, module.device)
                outputs = forward_model(module, model, batch)

                y_true = to_numpy(batch["x_true"]).astype(np.float64)           # [B,L,F]
                m_art = to_numpy(batch["m_art"]).astype(np.float64)             # [B,L,F]
                met_std_b = to_numpy(batch["met"]).astype(np.float64)           # [B,L,M]
                met_raw_b = raw_met_from_std(met_std_b, arrays.met_mean, arrays.met_std_val)

                eff_up_t, eff_down_t, eff_met_t = get_effective_corrections(outputs)
                eff_up = to_numpy(eff_up_t).astype(np.float64)
                eff_down = to_numpy(eff_down_t).astype(np.float64)
                eff_met = to_numpy(eff_met_t).astype(np.float64)
                mult_up_t, mult_down_t, mult_met_t = get_source_multipliers(outputs, eff_up_t)
                mult_up = to_numpy(mult_up_t).astype(np.float64)
                mult_down = to_numpy(mult_down_t).astype(np.float64)
                mult_met = to_numpy(mult_met_t).astype(np.float64)
                up_avail = to_numpy(batch["up_avail"]).astype(np.float64)
                down_avail = to_numpy(batch["down_avail"]).astype(np.float64)

                pred_backbone = to_numpy(outputs["reconstruction_saits_raw"]).astype(np.float64)
                pred_final = to_numpy(outputs.get("reconstruction_raw", outputs["imputation_final"])).astype(np.float64)
                pred_met_only = pred_backbone + eff_met
                pred_spatial_only = pred_backbone + eff_up + eff_down

                B, L, F = y_true.shape
                for sc in schemes:
                    name = sc["name"]
                    var = sc["variable"]
                    if var not in met_names:
                        continue
                    midx = met_names.index(var)
                    ev_values = met_raw_b[:, :, midx]
                    labels = classify_event_values(ev_values, sc, threshold_map[name])  # [B,L]
                    bins = list(dict.fromkeys(labels.reshape(-1).tolist()))
                    # keep configured order where possible
                    if sc.get("method", "dry_q75") == "dry_q75":
                        order = ["dry", "rain_nonheavy", "heavy_rain", "extreme_rain", "missing_met"]
                    else:
                        order = ["low", "moderate", "high", "missing_met"]
                    bins = [b for b in order if b in bins]
                    for ev_bin in bins:
                        event_mask_2d = (labels == ev_bin).astype(np.float64)
                        if event_mask_2d.sum() <= 0:
                            continue
                        mask_all = m_art * event_mask_2d[:, :, None]
                        # Overall row across targets
                        key_all = (seed, int(length), name, var, ev_bin, "ALL")
                        add_to_sums(get_sums(key_all), mask_all, y_true, pred_backbone, pred_final, pred_met_only, pred_spatial_only,
                                    eff_up, eff_down, eff_met, mult_up, mult_down, mult_met, up_avail, down_avail, ev_values)
                        # Per-target rows
                        for fi, tname in enumerate(target_names):
                            mask_f = np.zeros_like(m_art)
                            mask_f[:, :, fi] = mask_all[:, :, fi]
                            key_f = (seed, int(length), name, var, ev_bin, tname)
                            add_to_sums(get_sums(key_f), mask_f, y_true, pred_backbone, pred_final, pred_met_only, pred_spatial_only,
                                        eff_up, eff_down, eff_met, mult_up, mult_down, mult_met, up_avail, down_avail, ev_values)

    rows = []
    for key, sums in all_sums.items():
        seed0, length, event_set, variable, event_bin, target = key
        rows.append(finalize_row({
            "seed": seed0,
            "block_length": length,
            "event_set": event_set,
            "event_variable": variable,
            "event_bin": event_bin,
            "target": target,
        }, sums))
    df = pd.DataFrame(rows)
    return df, thresholds

# ============================================================
# Aggregation and plotting
# ============================================================

def aggregate_mean_std(df: pd.DataFrame, key_cols: Sequence[str]) -> pd.DataFrame:
    metric_cols = [c for c in df.columns if c not in key_cols and c != "seed"]
    metric_cols = [c for c in metric_cols if pd.api.types.is_numeric_dtype(df[c])]
    out = df.groupby(list(key_cols), as_index=False)[metric_cols].agg(["mean", "std"]).reset_index()
    cols = []
    for c in out.columns:
        if isinstance(c, tuple):
            base, stat = c
            if stat == "":
                cols.append(base)
            else:
                cols.append(f"{base}_{stat}")
        else:
            cols.append(c)
    out.columns = cols
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def plot_metric_by_event(summary_all: pd.DataFrame, output_dir: Path, metric: str, ylabel: str, title_prefix: str):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for event_set in sorted(summary_all["event_set"].unique()):
        sub = summary_all[(summary_all["event_set"] == event_set) & (summary_all["target"] == "ALL")].copy()
        if sub.empty or f"{metric}_mean" not in sub.columns:
            continue
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        for ev_bin in sorted(sub["event_bin"].unique()):
            ss = sub[sub["event_bin"] == ev_bin].sort_values("block_length")
            ax.plot(np.arange(len(ss)), ss[f"{metric}_mean"], marker="o", label=str(ev_bin))
        lengths = sorted(sub["block_length"].unique())
        ax.set_xticks(np.arange(len(lengths)), [f"L{int(x)}" for x in lengths])
        ax.set_xlabel("Missing block length")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title_prefix}: {event_set}")
        ax.legend()
        fig.tight_layout()
        safe = str(event_set).replace("/", "_").replace(" ", "_")
        fig.savefig(plot_dir / f"{safe}_{metric}.png", dpi=300)
        fig.savefig(plot_dir / f"{safe}_{metric}.pdf")
        plt.close(fig)


def plot_target_heatmap_for_each_event(summary: pd.DataFrame, output_dir: Path, metric: str, title: str, target_short: Dict[str, str]):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    col = f"{metric}_mean"
    if col not in summary.columns:
        return
    for event_set in sorted(summary["event_set"].unique()):
        for ev_bin in sorted(summary["event_bin"].unique()):
            sub = summary[(summary["event_set"] == event_set) & (summary["event_bin"] == ev_bin) & (summary["target"] != "ALL")].copy()
            if sub.empty:
                continue
            pivot = sub.pivot_table(index="target", columns="block_length", values=col, aggfunc="mean")
            order = [t for t in DEFAULT_TARGETS if t in pivot.index]
            if order:
                pivot = pivot.loc[order]
            arr = pivot.values.astype(float)
            fig, ax = plt.subplots(figsize=(9.2, 4.8))
            im = ax.imshow(arr, aspect="auto", cmap="RdYlGn")
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label(title)
            ax.set_xticks(np.arange(len(pivot.columns)), [f"L{int(x)}" for x in pivot.columns])
            ax.set_yticks(np.arange(len(pivot.index)), [target_short.get(x, x) for x in pivot.index])
            ax.set_xlabel("Missing block length")
            ax.set_ylabel("Water-quality indicator")
            ax.set_title(f"{title}: {event_set} / {ev_bin}")
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    if np.isfinite(arr[i, j]):
                        ax.text(j, i, f"{arr[i,j]:.1f}" if "pct" in metric else f"{arr[i,j]:.3f}", ha="center", va="center", fontsize=8)
            fig.tight_layout()
            safe = f"{event_set}_{ev_bin}_{metric}".replace("/", "_").replace(" ", "_")
            fig.savefig(plot_dir / f"heatmap_{safe}.png", dpi=300)
            fig.savefig(plot_dir / f"heatmap_{safe}.pdf")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="最新气象事件分析_configs.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)

    model_cfg = cfg["main_model"]
    root = str(model_cfg["root"])
    seeds = [int(x) for x in model_cfg.get("seeds", [42, 2024, 3407, 5051])]
    lengths = [int(x) for x in cfg.get("block_lengths", DEFAULT_LENGTHS)]
    output_dir = Path(cfg.get("output_dir", "meteorological_event_outputs_new_main")).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_script = maybe_find_train_script(root, model_cfg.get("train_script"))
    config_candidates = model_cfg.get("config_candidates", [
        "{root}/seed_configs/saits_seed{seed}.yaml",
        "{root}/seed_configs/saits_up_down_met_sigmoid_gate_seed{seed}.yaml",
        "{root}/seed{seed}/results/used_config.yaml",
        "{root}/seed{seed}/results/config.yaml",
        "{root}/seed{seed}/config.yaml",
    ])
    checkpoint_candidates = model_cfg.get("checkpoint_candidates", [
        "{root}/seed{seed}/results/best_model.pt",
        "{root}/seed{seed}/best_model.pt",
    ])
    schemes = cfg.get("event_schemes", [])
    if not schemes:
        raise ValueError("event_schemes cannot be empty.")
    analysis_num_workers = int(cfg.get("analysis_num_workers", 0))
    batch_size_override = cfg.get("batch_size_override", None)
    batch_size_override = int(batch_size_override) if batch_size_override is not None else None

    all_dfs = []
    all_thresholds = []
    for seed in seeds:
        cp = find_first_existing(config_candidates, root=root, seed=seed, label="config")
        ck = find_first_existing(checkpoint_candidates, root=root, seed=seed, label="best_model.pt")
        df, thr = evaluate_one_seed(seed, cp, ck, train_script, lengths, schemes, output_dir, analysis_num_workers, batch_size_override)
        all_dfs.append(df)
        thr["seed"] = seed
        all_thresholds.append(thr)

    all_df = pd.concat(all_dfs, ignore_index=True)
    threshold_df = pd.concat(all_thresholds, ignore_index=True) if all_thresholds else pd.DataFrame()
    all_df.to_csv(output_dir / "meteorological_event_metrics_all_seeds.csv", index=False, encoding="utf-8-sig")
    threshold_df.to_csv(output_dir / "meteorological_event_thresholds_all_seeds.csv", index=False, encoding="utf-8-sig")

    key_cols = ["block_length", "event_set", "event_variable", "event_bin", "target"]
    summary = aggregate_mean_std(all_df, key_cols=key_cols)
    summary.to_csv(output_dir / "meteorological_event_metrics_mean_std.csv", index=False, encoding="utf-8-sig")

    # Overall rows only
    summary_all = summary[summary["target"] == "ALL"].copy()
    summary_all.to_csv(output_dir / "meteorological_event_metrics_overall_mean_std.csv", index=False, encoding="utf-8-sig")

    plot_metric_by_event(summary, output_dir, "final_rmse_improvement_pct", "Final-model RMSE improvement (%)", "Final model improvement by meteorological event")
    plot_metric_by_event(summary, output_dir, "met_only_rmse_improvement_pct", "Met-only RMSE improvement (%)", "Met residual improvement by meteorological event")
    plot_metric_by_event(summary, output_dir, "mean_abs_effective_met", "Mean |effective meteorological correction|", "Effective meteorological correction by event")
    plot_metric_by_event(summary, output_dir, "met_effective_share", "Meteorological effective share", "Meteorological share by event")

    plot_target_heatmap_for_each_event(summary, output_dir, "final_rmse_improvement_pct", "Final RMSE improvement (%)", DEFAULT_TARGET_SHORT)
    plot_target_heatmap_for_each_event(summary, output_dir, "met_only_rmse_improvement_pct", "Met-only RMSE improvement (%)", DEFAULT_TARGET_SHORT)
    plot_target_heatmap_for_each_event(summary, output_dir, "mean_abs_effective_met", "Mean |effective meteorological correction|", DEFAULT_TARGET_SHORT)

    print("=" * 88, flush=True)
    print(f"[SAVE] {output_dir}", flush=True)
    print("Key files:", flush=True)
    print("  meteorological_event_metrics_all_seeds.csv", flush=True)
    print("  meteorological_event_metrics_mean_std.csv", flush=True)
    print("  meteorological_event_metrics_overall_mean_std.csv", flush=True)
    print("  meteorological_event_thresholds_all_seeds.csv", flush=True)
    print("  plots/*.png", flush=True)

if __name__ == "__main__":
    main()
