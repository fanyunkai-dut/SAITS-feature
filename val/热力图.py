#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate indicator-level improvement heatmaps from saved per-target evaluation CSVs.

Input expected:
  root/seed42/results/test_metrics_by_target_L6.csv
  root/seed42/results/test_metrics_by_target_L18.csv
  ...

Each CSV should include columns at least:
  target, rmse, mae, r2, nse, count

Output:
  1. all_models_per_target_seed_metrics.csv
  2. mean_metrics_by_model_length_target.csv
  3. improvement_<comparison>.csv
  4. heatmap_<comparison>.png/pdf/svg
  5. long_gap_summary.csv
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_target_csv(root: Path, seed: int, length: int) -> Optional[Path]:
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

    # Fallback: recursive search, but prefer paths containing seedXX.
    matches = list(root.glob(f"**/{filename}"))
    if not matches:
        return None
    seed_tag = f"seed{seed}"
    seed_matches = [p for p in matches if seed_tag in str(p)]
    if seed_matches:
        return sorted(seed_matches, key=lambda x: len(str(x)))[0]
    return sorted(matches, key=lambda x: len(str(x)))[0]


def read_one_model(model_key: str, model_cfg: dict, seeds: List[int], lengths: List[int]) -> pd.DataFrame:
    root = Path(model_cfg["root"]).expanduser()
    label = model_cfg.get("label", model_key)
    rows = []
    missing_files = []

    for seed in seeds:
        for L in lengths:
            p = find_target_csv(root, seed, L)
            if p is None:
                missing_files.append((model_key, seed, L, str(root)))
                continue
            df = pd.read_csv(p)
            if "target" not in df.columns:
                raise ValueError(f"{p} 缺少 target 列")
            if "block_length" not in df.columns:
                df["block_length"] = L
            df["block_length"] = df["block_length"].astype(int)
            df["seed"] = int(seed)
            df["model"] = model_key
            df["model_label"] = label
            df["source_file"] = str(p)
            rows.append(df)

    if missing_files:
        print("\n[WARN] 有些 per-target CSV 没找到。缺失列表如下：")
        for item in missing_files[:50]:
            print(f"  model={item[0]} seed={item[1]} L={item[2]} root={item[3]}")
        if len(missing_files) > 50:
            print(f"  ... 还有 {len(missing_files) - 50} 个未显示")
        print("\n[提示] 如果这些文件确实不存在，说明当时训练脚本没有保存 per-target 评价；需要补跑评价。")

    if not rows:
        raise RuntimeError(f"模型 {model_key} 没有读取到任何 test_metrics_by_target_L*.csv。root={root}")
    return pd.concat(rows, ignore_index=True)


def aggregate_metrics(all_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate seed-level per-target metrics safely.

    旧版本逐个 metric 聚合再 merge，在部分 pandas 版本下会产生多余 index 列，
    反复 merge 后触发 duplicate columns {'index_x'} 的错误。

    这里改成一次性 groupby 聚合所有指标，不再 merge。
    """
    key_cols = ["model", "model_label", "block_length", "target"]
    metric_cols = [c for c in ["loss", "mae", "rmse", "r2", "nse", "count"] if c in all_df.columns]

    if not metric_cols:
        raise ValueError("没有找到可聚合的指标列：需要至少包含 loss/mae/rmse/r2/nse/count 中的一列。")

    df = all_df.copy()
    for c in metric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = df.groupby(key_cols, as_index=False)[metric_cols].agg(["mean", "std"]).reset_index()

    new_cols = []
    for col in out.columns:
        if isinstance(col, tuple):
            base, stat = col
            if stat == "" or base in key_cols:
                new_cols.append(base)
            else:
                new_cols.append(f"{base}_{stat}")
        else:
            new_cols.append(col)

    out.columns = new_cols

    # 防止部分 pandas 版本生成多余 index 列
    out = out.loc[:, [c for c in out.columns if not str(c).startswith("index")]]

    return out


def pivot_metric(mean_df: pd.DataFrame, model: str, metric: str, target_order: List[str], lengths: List[int]) -> pd.DataFrame:
    col = f"{metric}_mean"
    sub = mean_df[mean_df["model"] == model].copy()
    mat = sub.pivot(index="target", columns="block_length", values=col)
    mat = mat.reindex(index=target_order, columns=lengths)
    return mat


def compute_improvement(mean_df: pd.DataFrame, baseline: str, variant: str, target_order: List[str], lengths: List[int], metric: str = "rmse") -> pd.DataFrame:
    base = pivot_metric(mean_df, baseline, metric, target_order, lengths)
    var = pivot_metric(mean_df, variant, metric, target_order, lengths)
    if metric.lower() in ["rmse", "mae", "loss"]:
        imp = (base - var) / base * 100.0
    else:
        # For r2/nse, larger is better; use absolute difference.
        imp = var - base
    return imp


def plot_heatmap(mat: pd.DataFrame, title: str, out_prefix: Path, target_labels: Dict[str, str], unit: str = "%", decimals: int = 1) -> None:
    # Rename row labels for publication-friendly plotting.
    plot_mat = mat.copy()
    plot_mat.index = [target_labels.get(x, x) for x in plot_mat.index]
    values = plot_mat.values.astype(float)

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"{title}: 没有有效数值可以画图")

    vmax = max(abs(np.nanmin(finite)), abs(np.nanmax(finite)))
    if vmax < 1e-9:
        vmax = 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig_w = max(8, 0.8 * plot_mat.shape[1] + 2)
    fig_h = max(3.5, 0.55 * plot_mat.shape[0] + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(values, aspect="auto", cmap="RdYlGn", norm=norm)

    ax.set_xticks(np.arange(plot_mat.shape[1]))
    ax.set_xticklabels([f"L{int(x)}" for x in plot_mat.columns], rotation=0)
    ax.set_yticks(np.arange(plot_mat.shape[0]))
    ax.set_yticklabels(plot_mat.index)
    ax.set_xlabel("Missing block length")
    ax.set_ylabel("Water-quality indicator")
    ax.set_title(title)

    # grid lines
    ax.set_xticks(np.arange(-0.5, plot_mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, plot_mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(plot_mat.shape[0]):
        for j in range(plot_mat.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                text = f"{v:.{decimals}f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=9, color="black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Improvement ({unit})")
    fig.tight_layout()

    for ext in ["png", "pdf", "svg"]:
        fig.savefig(f"{out_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarize_long_gaps(improvement_tables: Dict[str, pd.DataFrame], long_lengths: List[int], very_long_lengths: List[int]) -> pd.DataFrame:
    rows = []
    for name, mat in improvement_tables.items():
        for target in mat.index:
            vals_long = mat.loc[target, [L for L in long_lengths if L in mat.columns]].astype(float)
            vals_vlong = mat.loc[target, [L for L in very_long_lengths if L in mat.columns]].astype(float)
            rows.append({
                "comparison": name,
                "target": target,
                "long_mean_improvement_pct": float(np.nanmean(vals_long.values)) if len(vals_long) else np.nan,
                "very_long_mean_improvement_pct": float(np.nanmean(vals_vlong.values)) if len(vals_vlong) else np.nan,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="热力图_configs.yaml", help="Path to heatmap config yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    output_dir = Path(cfg.get("output_dir", "indicator_heatmap_outputs")).expanduser()
    ensure_dir(output_dir)

    seeds = [int(x) for x in cfg["seeds"]]
    lengths = [int(x) for x in cfg["lengths"]]
    target_order = list(cfg["target_order"])
    target_labels = cfg.get("target_labels", {})
    models = cfg["models"]

    all_parts = []
    for model_key, model_cfg in models.items():
        print(f"[INFO] Reading model: {model_key} -> {model_cfg.get('root')}")
        all_parts.append(read_one_model(model_key, model_cfg, seeds, lengths))

    all_df = pd.concat(all_parts, ignore_index=True)
    all_path = output_dir / "all_models_per_target_seed_metrics.csv"
    all_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {all_path}")

    mean_df = aggregate_metrics(all_df)
    mean_path = output_dir / "mean_metrics_by_model_length_target.csv"
    mean_df.to_csv(mean_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {mean_path}")

    improvement_tables = {}
    comparisons = cfg["comparisons"]
    for comp_name, comp in comparisons.items():
        baseline = comp["baseline"]
        variant = comp["variant"]
        title = comp.get("title", f"{variant} vs {baseline}")
        mat = compute_improvement(mean_df, baseline, variant, target_order, lengths, metric="rmse")
        improvement_tables[comp_name] = mat

        csv_path = output_dir / f"improvement_{comp_name}_rmse_pct.csv"
        mat.to_csv(csv_path, encoding="utf-8-sig")
        print(f"[SAVE] {csv_path}")

        plot_prefix = output_dir / f"heatmap_{comp_name}_rmse_improvement"
        plot_heatmap(mat, title=title, out_prefix=plot_prefix, target_labels=target_labels, unit="%", decimals=1)
        print(f"[SAVE] {plot_prefix}.png/.pdf/.svg")

    long_lengths = [int(x) for x in cfg.get("long_lengths", [84, 126, 168, 210, 252])]
    very_long_lengths = [int(x) for x in cfg.get("very_long_lengths", [126, 168, 210, 252])]
    long_df = summarize_long_gaps(improvement_tables, long_lengths, very_long_lengths)
    long_path = output_dir / "long_gap_summary.csv"
    long_df.to_csv(long_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {long_path}")

    print("\n[DONE] Indicator-level improvement heatmaps generated.")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
