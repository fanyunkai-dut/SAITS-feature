#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate indicator-level RMSE-improvement heatmaps for the latest main model.

Latest main model in this workflow:
  SAITS + bidirectional spatial residuals + meteorological residuals + sigmoid source gate
  中文：SAITS + 上下游双向空间 + 气象 + sigmoid 门控

Input expected for each model root:
  root/seed42/results/test_metrics_by_target_L6.csv
  root/seed42/results/test_metrics_by_target_L18.csv
  ...

Each CSV should include columns at least:
  target, rmse, mae, r2, nse, count

Main outputs:
  1. all_models_per_target_seed_metrics.csv
  2. mean_metrics_by_model_length_target.csv
  3. improvement_<comparison>_rmse_pct.csv
  4. heatmap_<comparison>_rmse_improvement.png/pdf/svg
  5. long_gap_summary.csv
  6. model_rank_by_length_target_rmse.csv

Improvement formula for error metrics:
  improvement(%) = (RMSE_baseline - RMSE_variant) / RMSE_baseline * 100

Positive value means the variant is better than the baseline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


# -----------------------------
# Basic utilities
# -----------------------------

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_target_csv(root: Path, seed: int, length: int) -> Optional[Path]:
    """Find per-target metric CSV for a given model root, seed and missing length."""
    filename = f"test_metrics_by_target_L{length}.csv"
    candidates = [
        root / f"seed{seed}" / "results" / filename,
        root / f"seed_{seed}" / "results" / filename,
        root / str(seed) / "results" / filename,
        root / "results" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p

    # Fallback: recursive search. Prefer paths containing the seed tag.
    matches = list(root.glob(f"**/{filename}"))
    if not matches:
        return None
    seed_tags = [f"seed{seed}", f"seed_{seed}", f"/{seed}/"]
    seed_matches = [p for p in matches if any(tag in str(p) for tag in seed_tags)]
    if seed_matches:
        return sorted(seed_matches, key=lambda x: len(str(x)))[0]
    return sorted(matches, key=lambda x: len(str(x)))[0]


def normalize_target_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize target names if target_name column is used instead of target."""
    out = df.copy()
    if "target" not in out.columns and "target_name" in out.columns:
        out = out.rename(columns={"target_name": "target"})
    return out


# -----------------------------
# Read and aggregate metrics
# -----------------------------

def read_one_model(model_key: str, model_cfg: dict, seeds: Sequence[int], lengths: Sequence[int]) -> pd.DataFrame:
    root = Path(model_cfg["root"]).expanduser()
    label = model_cfg.get("label", model_key)
    rows = []
    missing_files = []

    for seed in seeds:
        for L in lengths:
            p = find_target_csv(root, int(seed), int(L))
            if p is None:
                missing_files.append((model_key, seed, L, str(root)))
                continue

            df = pd.read_csv(p)
            df = normalize_target_names(df)
            if "target" not in df.columns:
                raise ValueError(f"{p} 缺少 target 列，也没有 target_name 列。")
            if "block_length" not in df.columns:
                df["block_length"] = int(L)
            df["block_length"] = df["block_length"].astype(int)
            df["seed"] = int(seed)
            df["model"] = model_key
            df["model_label"] = label
            df["source_file"] = str(p)
            rows.append(df)

    if missing_files:
        print("\n[WARN] Some per-target CSV files were not found:")
        for item in missing_files[:80]:
            print(f"  model={item[0]} seed={item[1]} L={item[2]} root={item[3]}")
        if len(missing_files) > 80:
            print(f"  ... {len(missing_files) - 80} more not shown")
        print("[NOTE] If these files do not exist, run evaluation-only first to save per-target CSVs.\n")

    if not rows:
        raise RuntimeError(f"Model {model_key} did not load any test_metrics_by_target_L*.csv. root={root}")

    return pd.concat(rows, ignore_index=True)


def aggregate_metrics(all_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate seed-level per-target metrics safely across seeds.

    This implementation avoids repeated merges, which can create duplicate index_x columns
    in some pandas versions.
    """
    key_cols = ["model", "model_label", "block_length", "target"]
    metric_cols = [c for c in ["loss", "mae", "rmse", "r2", "nse", "count"] if c in all_df.columns]

    if not metric_cols:
        raise ValueError("No metric columns found. Need at least one of loss/mae/rmse/r2/nse/count.")

    df = all_df.copy()
    for c in metric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = df.groupby(key_cols, as_index=False)[metric_cols].agg(["mean", "std"]).reset_index()

    flat_cols = []
    for col in out.columns:
        if isinstance(col, tuple):
            base, stat = col
            if stat == "" or base in key_cols:
                flat_cols.append(base)
            else:
                flat_cols.append(f"{base}_{stat}")
        else:
            flat_cols.append(col)
    out.columns = flat_cols

    # Remove accidental index columns and duplicate columns.
    out = out.loc[:, [c for c in out.columns if not str(c).startswith("index")]]
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def pivot_metric(mean_df: pd.DataFrame, model: str, metric: str, target_order: Sequence[str], lengths: Sequence[int]) -> pd.DataFrame:
    col = f"{metric}_mean"
    if col not in mean_df.columns:
        raise ValueError(f"mean_df does not contain {col}")
    sub = mean_df[mean_df["model"] == model].copy()
    if sub.empty:
        available = sorted(mean_df["model"].unique().tolist())
        raise ValueError(f"Model key '{model}' not found. Available model keys: {available}")
    mat = sub.pivot(index="target", columns="block_length", values=col)
    mat = mat.reindex(index=list(target_order), columns=list(lengths))
    return mat


def compute_improvement(
    mean_df: pd.DataFrame,
    baseline: str,
    variant: str,
    target_order: Sequence[str],
    lengths: Sequence[int],
    metric: str = "rmse",
) -> pd.DataFrame:
    base = pivot_metric(mean_df, baseline, metric, target_order, lengths)
    var = pivot_metric(mean_df, variant, metric, target_order, lengths)

    metric_lower = metric.lower()
    if metric_lower in ["rmse", "mae", "loss"]:
        imp = (base - var) / base * 100.0
    elif metric_lower in ["r2", "nse"]:
        # Larger is better; report absolute change by default.
        imp = var - base
    else:
        raise ValueError(f"Unsupported metric for improvement: {metric}")

    return imp


# -----------------------------
# Plotting
# -----------------------------

def _resolve_color_range(values: np.ndarray, plot_cfg: dict) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("No finite values to plot.")

    if "vmin" in plot_cfg and "vmax" in plot_cfg:
        return float(plot_cfg["vmin"]), float(plot_cfg["vmax"])

    vmax_abs_cfg = plot_cfg.get("vmax_abs", None)
    if vmax_abs_cfg is not None:
        vmax = abs(float(vmax_abs_cfg))
        return -vmax, vmax

    vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite))))
    if vmax < 1e-9:
        vmax = 1.0
    return -vmax, vmax


def plot_heatmap(
    mat: pd.DataFrame,
    title: str,
    out_prefix: Path,
    target_labels: Dict[str, str],
    plot_cfg: dict,
    unit: str = "%",
    decimals: int = 1,
) -> None:
    plot_mat = mat.copy()
    plot_mat.index = [target_labels.get(x, x) for x in plot_mat.index]
    values = plot_mat.values.astype(float)

    vmin, vmax = _resolve_color_range(values, plot_cfg)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    cmap = plot_cfg.get("cmap", "RdYlGn")
    fig_w = float(plot_cfg.get("fig_w", max(8.5, 0.85 * plot_mat.shape[1] + 2.5)))
    fig_h = float(plot_cfg.get("fig_h", max(3.8, 0.58 * plot_mat.shape[0] + 2.2)))
    dpi = int(plot_cfg.get("dpi", 300))
    fontsize = int(plot_cfg.get("fontsize", 10))
    annot_fontsize = int(plot_cfg.get("annot_fontsize", 9))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(values, aspect="auto", cmap=cmap, norm=norm)

    ax.set_xticks(np.arange(plot_mat.shape[1]))
    ax.set_xticklabels([f"L{int(x)}" for x in plot_mat.columns], rotation=0, fontsize=fontsize)
    ax.set_yticks(np.arange(plot_mat.shape[0]))
    ax.set_yticklabels(plot_mat.index, fontsize=fontsize)
    ax.set_xlabel(plot_cfg.get("x_label", "Missing block length"), fontsize=fontsize + 1)
    ax.set_ylabel(plot_cfg.get("y_label", "Water-quality indicator"), fontsize=fontsize + 1)
    ax.set_title(title, fontsize=fontsize + 3)

    # Grid lines.
    ax.set_xticks(np.arange(-0.5, plot_mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, plot_mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(plot_mat.shape[0]):
        for j in range(plot_mat.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.{decimals}f}", ha="center", va="center", fontsize=annot_fontsize, color="black")
            else:
                ax.text(j, i, "NA", ha="center", va="center", fontsize=annot_fontsize, color="gray")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(plot_cfg.get("cbar_label", f"Improvement ({unit})"), fontsize=fontsize + 1)
    cbar.ax.tick_params(labelsize=fontsize)

    fig.tight_layout()
    for ext in plot_cfg.get("formats", ["png", "pdf", "svg"]):
        fig.savefig(f"{out_prefix}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Summaries
# -----------------------------

def summarize_long_gaps(
    improvement_tables: Dict[str, pd.DataFrame],
    long_lengths: Sequence[int],
    very_long_lengths: Sequence[int],
) -> pd.DataFrame:
    rows = []
    for name, mat in improvement_tables.items():
        for target in mat.index:
            long_cols = [L for L in long_lengths if L in mat.columns]
            vlong_cols = [L for L in very_long_lengths if L in mat.columns]
            vals_long = mat.loc[target, long_cols].astype(float) if long_cols else pd.Series(dtype=float)
            vals_vlong = mat.loc[target, vlong_cols].astype(float) if vlong_cols else pd.Series(dtype=float)
            rows.append({
                "comparison": name,
                "target": target,
                "long_lengths": ",".join(map(str, long_cols)),
                "very_long_lengths": ",".join(map(str, vlong_cols)),
                "long_mean_improvement_pct": float(np.nanmean(vals_long.values)) if len(vals_long) else np.nan,
                "very_long_mean_improvement_pct": float(np.nanmean(vals_vlong.values)) if len(vals_vlong) else np.nan,
            })
    return pd.DataFrame(rows)


def make_model_rank(mean_df: pd.DataFrame, target_order: Sequence[str], lengths: Sequence[int], metric: str = "rmse") -> pd.DataFrame:
    col = f"{metric}_mean"
    if col not in mean_df.columns:
        return pd.DataFrame()
    sub = mean_df[["model", "model_label", "block_length", "target", col]].copy()
    sub = sub[sub["block_length"].isin(lengths) & sub["target"].isin(target_order)]
    sub["rank"] = sub.groupby(["block_length", "target"])[col].rank(method="min", ascending=True)
    sub = sub.sort_values(["block_length", "target", "rank", col])
    return sub


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="最新热力图_configs.yaml", help="Path to heatmap config yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    output_dir = Path(cfg.get("output_dir", "indicator_heatmap_outputs_new_main")).expanduser()
    ensure_dir(output_dir)

    seeds = [int(x) for x in cfg["seeds"]]
    lengths = [int(x) for x in cfg["lengths"]]
    target_order = list(cfg["target_order"])
    target_labels = cfg.get("target_labels", {})
    models = cfg["models"]
    plot_cfg = cfg.get("plot", {})

    all_parts = []
    for model_key, model_cfg in models.items():
        if not bool(model_cfg.get("enabled", True)):
            print(f"[SKIP] model disabled: {model_key}")
            continue
        print(f"[INFO] Reading model: {model_key} -> {model_cfg.get('root')}")
        all_parts.append(read_one_model(model_key, model_cfg, seeds, lengths))

    if not all_parts:
        raise RuntimeError("No enabled models were loaded.")

    all_df = pd.concat(all_parts, ignore_index=True)
    all_path = output_dir / "all_models_per_target_seed_metrics.csv"
    all_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {all_path}")

    mean_df = aggregate_metrics(all_df)
    mean_path = output_dir / "mean_metrics_by_model_length_target.csv"
    mean_df.to_csv(mean_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {mean_path}")

    rank_df = make_model_rank(mean_df, target_order, lengths, metric="rmse")
    if not rank_df.empty:
        rank_path = output_dir / "model_rank_by_length_target_rmse.csv"
        rank_df.to_csv(rank_path, index=False, encoding="utf-8-sig")
        print(f"[SAVE] {rank_path}")

    improvement_tables: Dict[str, pd.DataFrame] = {}
    comparisons = cfg.get("comparisons", {})
    if not comparisons:
        raise ValueError("Config must define comparisons.")

    for comp_name, comp in comparisons.items():
        if not bool(comp.get("enabled", True)):
            print(f"[SKIP] comparison disabled: {comp_name}")
            continue
        baseline = comp["baseline"]
        variant = comp["variant"]
        metric = comp.get("metric", "rmse")
        title = comp.get("title", f"{variant} vs {baseline}")
        decimals = int(comp.get("decimals", plot_cfg.get("decimals", 1)))

        mat = compute_improvement(mean_df, baseline, variant, target_order, lengths, metric=metric)
        improvement_tables[comp_name] = mat

        csv_path = output_dir / f"improvement_{comp_name}_{metric}_pct.csv"
        mat.to_csv(csv_path, encoding="utf-8-sig")
        print(f"[SAVE] {csv_path}")

        plot_prefix = output_dir / f"heatmap_{comp_name}_{metric}_improvement"
        # Each comparison can override global plot config.
        comp_plot_cfg = dict(plot_cfg)
        comp_plot_cfg.update(comp.get("plot", {}))
        plot_heatmap(mat, title=title, out_prefix=plot_prefix, target_labels=target_labels, plot_cfg=comp_plot_cfg, unit="%", decimals=decimals)
        print(f"[SAVE] {plot_prefix}.png/.pdf/.svg")

    long_lengths = [int(x) for x in cfg.get("long_lengths", [84, 126, 168, 210, 252])]
    very_long_lengths = [int(x) for x in cfg.get("very_long_lengths", [168, 210, 252])]
    long_df = summarize_long_gaps(improvement_tables, long_lengths, very_long_lengths)
    long_path = output_dir / "long_gap_summary.csv"
    long_df.to_csv(long_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {long_path}")

    print("\n[DONE] Indicator-level improvement heatmaps generated.")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
