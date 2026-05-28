#!/usr/bin/env python3
"""Export original-scale seed42 HGR-SAITS predictions for manuscript figures.

This script intentionally does not train or modify the existing seed results.
It imports the saved model definition, loads best_model.pt, evaluates the
mixed-length test set, inverse-transforms target variables, and writes all
outputs to a separate directory.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader


LABELS = {
    "\u603b\u6c2e": "TN",
    "\u603b\u78f7": "TP",
    "\u6c34\u6e29": "Water temperature",
    "pH": "pH",
    "\u6eb6\u89e3\u6c27": "DO",
}


def unit_label(unit: str) -> str:
    if not unit:
        return ""
    return unit.replace("\u2103", "deg C").replace("\u00b0C", "deg C")


def axis_label(prefix: str, target_name: str, unit: str) -> str:
    label = LABELS.get(target_name, target_name)
    unit = unit_label(unit)
    if unit:
        return f"{prefix} {label} ({unit})"
    return f"{prefix} {label}"


def import_model_module(model_script: Path, config_path: Path):
    os.environ["CONFIG_PATH"] = str(config_path)
    spec = importlib.util.spec_from_file_location("hgr_saits_model", str(model_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import model script: {model_script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_target_metrics(module, targets, trues, preds, output_dir: Path):
    rows = []
    for name, y_true, y_pred in zip(targets, trues, preds):
        metrics = module.compute_metrics_np(y_true, y_pred)
        rows.append(
            {
                "target": name,
                "label": LABELS.get(name, name),
                "unit": unit_label(module.TARGET_UNITS.get(name, "")),
                "count": int(metrics["count"]),
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "r2": metrics["r2"],
                "nse": metrics["nse"],
            }
        )

    with (output_dir / "seed42_original_scale_metrics_by_target.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["target", "label", "unit", "count", "rmse", "mae", "r2", "nse"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_all_points(targets, trues, preds, output_dir: Path):
    with gzip.open(output_dir / "seed42_original_scale_points.csv.gz", "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "label", "y_true_original_scale", "y_pred_original_scale"])
        for name, y_true, y_pred in zip(targets, trues, preds):
            label = LABELS.get(name, name)
            for yt, yp in zip(y_true, y_pred):
                writer.writerow([name, label, f"{float(yt):.10g}", f"{float(yp):.10g}"])


def write_npz(targets, trues, preds, output_dir: Path):
    payload = {"target_names": np.array(targets, dtype=object)}
    for idx, (name, y_true, y_pred) in enumerate(zip(targets, trues, preds)):
        label = LABELS.get(name, name)
        payload[f"target_{idx}_name"] = np.array(name, dtype=object)
        payload[f"target_{idx}_label"] = np.array(label, dtype=object)
        payload[f"target_{idx}_true"] = y_true.astype(np.float64)
        payload[f"target_{idx}_pred"] = y_pred.astype(np.float64)
    np.savez_compressed(output_dir / "seed42_original_scale_predictions.npz", **payload)


def plot_scatter(module, targets, trues, preds, metrics_rows, output_dir: Path, max_points: int, seed: int):
    rng = np.random.default_rng(seed)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 15,
            "axes.titlesize": 17,
            "axes.labelsize": 15,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
        }
    )

    fig, axes = plt.subplots(3, 2, figsize=(13.2, 17.2), dpi=300)
    axes = axes.ravel()

    for ax_idx, (ax, name, y_true, y_pred, row) in enumerate(zip(axes, targets, trues, preds, metrics_rows)):
        n = y_true.size
        if n > max_points:
            sample = rng.choice(np.arange(n), size=max_points, replace=False)
            x = y_pred[sample]
            y = y_true[sample]
        else:
            x = y_pred
            y = y_true

        finite = np.isfinite(x) & np.isfinite(y)
        x = x[finite]
        y = y[finite]
        lo = float(np.nanmin([np.nanmin(x), np.nanmin(y)]))
        hi = float(np.nanmax([np.nanmax(x), np.nanmax(y)]))
        if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
            lo, hi = 0.0, 1.0
        pad = 0.06 * (hi - lo)
        lo -= pad
        hi += pad

        color = "#2F73B7"
        ax.scatter(x, y, s=9, alpha=0.28, color=color, edgecolors="none", rasterized=True)
        ax.plot([lo, hi], [lo, hi], color="#333333", linewidth=1.2, linestyle="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="#E6E6E6", linewidth=0.6)
        ax.set_title(f"({chr(97 + ax_idx)}) {LABELS.get(name, name)}", loc="left", fontweight="bold")
        unit = module.TARGET_UNITS.get(name, "")
        ax.set_xlabel(axis_label("Predicted", name, unit))
        ax.set_ylabel(axis_label("Observed", name, unit))
        text = f"RMSE={row['rmse']:.3f}\nMAE={row['mae']:.3f}\nR2={row['r2']:.3f}"
        ax.text(
            0.04,
            0.96,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=13,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.88},
        )

    axes[-1].axis("off")
    axes[-1].text(
        0.02,
        0.70,
        "Representative seed: 42\nValues are inverse-transformed\nto physical units.",
        ha="left",
        va="top",
        fontsize=15,
        linespacing=1.35,
    )

    fig.tight_layout(pad=2.0, h_pad=2.6, w_pad=2.2)
    fig.savefig(output_dir / "seed42_original_scale_scatter_multipanel.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "seed42_original_scale_scatter_multipanel.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-script", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-points", type=int, default=30000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    module = import_model_module(args.model_script, args.config)
    module.NUM_WORKERS = 0
    module.PERSISTENT_WORKERS = False

    arrays = module.prepare_arrays()
    _, _, x_test = module.split_by_time(arrays.target_true_std)
    _, _, m_test = module.split_by_time(arrays.m_orig)
    _, _, met_test = module.split_by_time(arrays.met_std)

    test_ds = module.WQWindowDataset(
        x_test,
        m_test,
        met_test,
        arrays.upstream_indices,
        arrays.downstream_indices,
        mode="test",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=module.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(module.device.type == "cuda"),
        drop_last=False,
    )

    model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES), met_dim=arrays.met_std.shape[-1]).to(module.device)
    checkpoint = torch.load(args.checkpoint, map_location=module.device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_true_by_target, y_pred_by_target, overall, per_target = module.collect_predictions(
        model,
        test_loader,
        target_mean=arrays.target_mean,
        target_std_val=arrays.target_std_val,
        inverse_transform=True,
    )

    metrics_rows = write_target_metrics(module, module.TARGET_NAMES, y_true_by_target, y_pred_by_target, args.output_dir)
    write_all_points(module.TARGET_NAMES, y_true_by_target, y_pred_by_target, args.output_dir)
    write_npz(module.TARGET_NAMES, y_true_by_target, y_pred_by_target, args.output_dir)
    plot_scatter(module, module.TARGET_NAMES, y_true_by_target, y_pred_by_target, metrics_rows, args.output_dir, args.max_points, module.SEED)

    with (args.output_dir / "seed42_original_scale_overall_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)
    with (args.output_dir / "export_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": str(args.config),
                "checkpoint": str(args.checkpoint),
                "model_script": str(args.model_script),
                "test_windows": len(test_ds),
                "mixed_test_block_lengths": module.TEST_BLOCK_LENGTHS,
                "test_block_seed": module.TEST_BLOCK_SEED,
                "note": "Predictions are inverse-transformed using seed42 normalization statistics.",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"DONE {args.output_dir}")


if __name__ == "__main__":
    main()
