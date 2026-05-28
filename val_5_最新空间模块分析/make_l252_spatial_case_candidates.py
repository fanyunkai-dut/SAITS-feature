#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create L252 spatial case-study candidates for pH and DO.

Outputs are written under:
  /home/fanyunkai/FYK_Saits_feature/val_5_最新空间模块分析

The script creates a new timestamped output directory and does not delete,
move, or overwrite existing analysis files.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader


ROOT = Path("/home/fanyunkai/FYK_Saits_feature")
VAL5_DIR = ROOT / "val_5_最新空间模块分析"
DEFAULT_FONT_DIR = VAL5_DIR / "times_new_roman_fonts"
HGR_SCRIPT = ROOT / "saits_model" / "saits_5.3_气象和上下游门控.py"
HGR_CONFIG = ROOT / "saits_5.3_气象和上下游门控" / "seed_configs" / "saits_seed42.yaml"
HGR_CKPT = ROOT / "saits_5.3_气象和上下游门控" / "seed42" / "results" / "best_model.pt"
SAITS_SCRIPT = ROOT / "saits_model" / "saits_1_baseline.py"
SAITS_CONFIG = ROOT / "saits_1_baseline" / "seed_configs" / "saits_seed42.yaml"
SAITS_CKPT = ROOT / "saits_1_baseline" / "seed42" / "results" / "best_model.pt"

STATION_NAMES = [
    "绿埠头", "双牌水库", "诸葛庙", "归阳镇", "罗渡镇", "舂陵水入湘江口", "城北水厂",
    "大河滩", "耒水入湘江口", "联江村", "蒸水入湘江口", "渡口大桥", "草市镇",
    "洣水入湘江口", "熬洲", "桐车湾", "金鱼石", "渌水入河口", "霞湾", "西阳渡口",
    "街埠头", "涟水入河口", "昭山", "桔子洲", "三角洲", "捞刀河口", "胜利", "樟树港",
]
MAINSTREAM_FLAGS = [
    True, False, False, True, False, False, True, False, False, False, False, False,
    False, False, True, False, False, False, True, False, False, False, True, True,
    False, False, False, True,
]

TARGET_LABEL = {"pH": "pH", "溶解氧": "DO"}
TARGET_SHORT = {"pH": "pH", "溶解氧": "DO"}
TARGET_UNIT = {"pH": "", "溶解氧": "mg/L"}
LINE_OBS = "#1F1F1F"
LINE_SAITS = "#D55E00"
LINE_HGR = "#0072B2"
UP_BAR = "#87B5E5"
DOWN_BAR = "#E7A979"
NEIGHBOR_BAR_ALPHA = 0.31


@dataclass
class Candidate:
    kind: str
    rank_score: float
    target_name: str
    target_idx: int
    dataset_idx: int
    start_in_test: int
    station_idx: int
    paper_station_id: str
    station_name_cn: str
    gap_start: int
    gap_end: int
    rmse_saits: float
    rmse_hgr: float
    improvement: float
    improvement_pct: float
    hgr_closer_ratio: float
    true_range: float
    up_range: float
    down_range: float
    up_coverage: float
    down_coverage: float
    start_time: str
    gap_start_time: str
    gap_end_time: str
    arrays: Dict[str, np.ndarray]


def build_station_map() -> Dict[int, Tuple[str, str, str]]:
    mapping: Dict[int, Tuple[str, str, str]] = {}
    m_count = 0
    t_count = 0
    for idx, (name, is_main) in enumerate(zip(STATION_NAMES, MAINSTREAM_FLAGS), start=1):
        if is_main:
            m_count += 1
            mapping[idx] = (f"M{m_count}", name, "mainstream")
        else:
            t_count += 1
            mapping[idx] = (f"T{t_count}", name, "tributary")
    return mapping


def setup_times_font(font_dir: Path) -> str:
    if font_dir.exists():
        for font_path in sorted(font_dir.glob("*.ttf")):
            font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    })
    return font_manager.FontProperties(family="Times New Roman").get_name()


def import_module(module_name: str, script_path: Path, config_path: Path):
    os.environ["CONFIG_PATH"] = str(config_path)
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if hasattr(module, "NUM_WORKERS"):
        module.NUM_WORKERS = 0
    if hasattr(module, "PERSISTENT_WORKERS"):
        module.PERSISTENT_WORKERS = False
    if hasattr(module, "BATCH_SIZE"):
        module.BATCH_SIZE = min(int(getattr(module, "BATCH_SIZE")), 4)
    return module


def config_copy_with_output(src: Path, dst: Path, output_dir: Path) -> Path:
    with src.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for value in cfg.values():
        if isinstance(value, dict) and "OUTPUT_DIR" in value:
            value["OUTPUT_DIR"] = str(output_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return dst


def load_hgr_model(module, arrays, checkpoint: Path):
    model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES), met_dim=arrays.met_std.shape[-1]).to(module.device)
    ckpt = torch.load(str(checkpoint), map_location=module.device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()
    return model


def load_saits_model(module, checkpoint: Path, device):
    model = module.ContextSAITS(input_dim=len(module.TARGET_NAMES)).to(device)
    ckpt = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()
    return model


def move_batch(batch: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def inverse_target(x: np.ndarray, target_idx: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return x * float(std[target_idx]) + float(mean[target_idx])


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def finite_range(a: np.ndarray) -> float:
    vals = np.asarray(a, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    return float(np.nanmax(vals) - np.nanmin(vals))


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 8:
        return 0.0
    aa = a[mask]
    bb = b[mask]
    if float(np.std(aa)) < 1e-12 or float(np.std(bb)) < 1e-12:
        return 0.0
    return float(np.corrcoef(aa, bb)[0, 1])


def build_time_index(total_t: int, start: str, freq_hours: int) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), periods=total_t, freq=f"{int(freq_hours)}h")


def contiguous_gap(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    idx = np.where(mask > 0.5)[0]
    if idx.size == 0:
        return None
    start = int(idx[0])
    end = int(idx[-1]) + 1
    if idx.size != end - start:
        return None
    return start, end


def neighbor_mean_original(
    x_test: np.ndarray,
    m_test: np.ndarray,
    start: int,
    seq_len: int,
    station_idx: int,
    target_idx: int,
    neighbor_indices: Sequence[np.ndarray],
    target_mean: np.ndarray,
    target_std_val: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    nbrs = np.asarray(neighbor_indices[station_idx], dtype=np.int64)
    if nbrs.size == 0:
        return np.full(seq_len, np.nan, dtype=np.float64), np.zeros(seq_len, dtype=np.float64)
    x = x_test[start:start + seq_len, nbrs, target_idx]
    m = m_test[start:start + seq_len, nbrs, target_idx]
    denom = np.sum(m, axis=1)
    numer = np.sum(x * m, axis=1)
    mean_std = np.divide(numer, denom, out=np.full(seq_len, np.nan, dtype=np.float64), where=denom > 0)
    mean_orig = inverse_target(mean_std, target_idx, target_mean, target_std_val)
    coverage = denom / float(nbrs.size)
    return mean_orig.astype(np.float64), coverage.astype(np.float64)


def score_candidate(
    true_gap: np.ndarray,
    saits_gap: np.ndarray,
    hgr_gap: np.ndarray,
    up_gap: np.ndarray,
    down_gap: np.ndarray,
    up_cov_gap: np.ndarray,
    down_cov_gap: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    rmse_s = rmse(true_gap, saits_gap)
    rmse_h = rmse(true_gap, hgr_gap)
    improvement = rmse_s - rmse_h
    improvement_pct = 100.0 * improvement / rmse_s if rmse_s > 1e-12 else 0.0
    closer_ratio = float(np.nanmean((np.abs(hgr_gap - true_gap) < np.abs(saits_gap - true_gap)).astype(np.float32)))
    true_rng = finite_range(true_gap)
    up_rng = finite_range(up_gap)
    down_rng = finite_range(down_gap)
    up_coverage = float(np.nanmean(up_cov_gap > 0))
    down_coverage = float(np.nanmean(down_cov_gap > 0))
    corr_up = abs(safe_corr(true_gap, up_gap))
    corr_down = abs(safe_corr(true_gap, down_gap))
    score = (
        improvement_pct
        + 10.0 * closer_ratio
        + 0.8 * true_rng
        + 2.0 * (up_coverage + down_coverage)
        + 3.0 * (corr_up + corr_down)
        + 0.25 * (up_rng + down_rng)
    )
    if up_coverage < 0.08 or down_coverage < 0.08:
        score -= 1000.0
    return score, {
        "rmse_saits": rmse_s,
        "rmse_hgr": rmse_h,
        "improvement": improvement,
        "improvement_pct": improvement_pct,
        "hgr_closer_ratio": closer_ratio,
        "true_range": true_rng,
        "up_range": up_rng,
        "down_range": down_rng,
        "up_coverage": up_coverage,
        "down_coverage": down_coverage,
    }


def keep_top(candidates: List[Candidate], candidate: Candidate, limit: int) -> None:
    candidates.append(candidate)
    candidates.sort(key=lambda x: x.rank_score, reverse=True)
    del candidates[max(limit * 5, limit):]


def select_ranked_candidates(candidates: List[Candidate], top_k: int, max_per_station: int) -> List[Candidate]:
    ordered = sorted(candidates, key=lambda x: x.rank_score, reverse=True)
    if max_per_station <= 0:
        return ordered[:top_k]

    selected: List[Candidate] = []
    counts: Dict[str, int] = {}
    for cand in ordered:
        count = counts.get(cand.paper_station_id, 0)
        if count >= max_per_station:
            continue
        selected.append(cand)
        counts[cand.paper_station_id] = count + 1
        if len(selected) == top_k:
            return selected

    selected_ids = {id(cand) for cand in selected}
    for cand in ordered:
        if id(cand) in selected_ids:
            continue
        selected.append(cand)
        if len(selected) == top_k:
            break
    return selected


def short_date(value: str) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def apply_shared_y_axis(ax, ax2, *series: np.ndarray) -> None:
    values = []
    for arr in series:
        arr = np.asarray(arr, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            values.append(finite)
    if not values:
        return

    merged = np.concatenate(values)
    ymin = float(np.min(merged))
    ymax = float(np.max(merged))
    if np.isclose(ymin, ymax):
        pad = max(abs(ymin) * 0.02, 0.1)
    else:
        pad = (ymax - ymin) * 0.06
    ticks = MaxNLocator(nbins=6).tick_values(ymin - pad, ymax + pad)
    ax.set_ylim(float(ticks[0]), float(ticks[-1]))
    ax2.set_ylim(float(ticks[0]), float(ticks[-1]))
    ax.set_yticks(ticks)
    ax2.set_yticks(ticks)


def make_plot(candidate: Candidate, output_dir: Path) -> Tuple[Path, Path, Path]:
    kind_dir = output_dir / candidate.kind
    data_dir = output_dir / "candidate_data" / candidate.kind
    kind_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    arr = candidate.arrays
    dates = pd.to_datetime(arr["dates"])
    true = arr["true"]
    saits = arr["saits"]
    hgr = arr["hgr"]
    up = arr["upstream"]
    down = arr["downstream"]
    up_cov = arr["upstream_coverage"]
    down_cov = arr["downstream_coverage"]
    gap = arr["gap_mask"].astype(bool)

    fig, ax = plt.subplots(figsize=(12.4, 5.25), dpi=300)
    ax2 = ax.twinx()
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    width = 0.065
    up_plot = np.where(up_cov > 0, up, np.nan)
    down_plot = np.where(down_cov > 0, down, np.nan)
    ax2.bar(dates - pd.Timedelta(hours=1), up_plot, width=width, color=UP_BAR, alpha=NEIGHBOR_BAR_ALPHA, edgecolor="none", label="Upstream mean")
    ax2.bar(dates + pd.Timedelta(hours=1), down_plot, width=width, color=DOWN_BAR, alpha=NEIGHBOR_BAR_ALPHA, edgecolor="none", label="Downstream mean")

    gap_dates = dates[gap]
    if len(gap_dates) > 0:
        ax.axvspan(gap_dates[0], gap_dates[-1], color="#BDBDBD", alpha=0.20, lw=0, label="L252 masked gap")

    ax.plot(dates, true, color=LINE_OBS, linewidth=2.25, label="Observed", zorder=4)
    ax.plot(dates, saits, color=LINE_SAITS, linewidth=2.0, linestyle="--", label="Pure SAITS", zorder=5)
    ax.plot(dates, hgr, color=LINE_HGR, linewidth=2.15, label="HGR-SAITS", zorder=6)
    apply_shared_y_axis(ax, ax2, true, saits, hgr, up_plot, down_plot)

    unit = TARGET_UNIT[candidate.target_name]
    left_label = f"{TARGET_LABEL[candidate.target_name]} ({unit})" if unit else TARGET_LABEL[candidate.target_name]
    right_label = f"Neighbor {TARGET_LABEL[candidate.target_name]} ({unit})" if unit else f"Neighbor {TARGET_LABEL[candidate.target_name]}"
    title = (
        f"{candidate.kind} candidate | station {candidate.paper_station_id} | "
        f"Gap: {short_date(candidate.gap_start_time)} to {short_date(candidate.gap_end_time)} | "
        f"RMSE {candidate.rmse_saits:.3f} -> {candidate.rmse_hgr:.3f} "
        f"({candidate.improvement_pct:.1f}%)"
    )
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(left_label)
    ax2.set_ylabel(right_label)
    ax.set_xlabel("Time")
    ax.grid(True, color="#E6E6E6", linewidth=0.7)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=0, ha="center")

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    stem = f"{candidate.kind}_candidate_{int(arr['rank'][0]):02d}_{candidate.paper_station_id}_station{candidate.station_idx + 1:02d}"
    png_path = kind_dir / f"{stem}.png"
    pdf_path = kind_dir / f"{stem}.pdf"
    csv_path = data_dir / f"{stem}.csv"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "time", "gap_mask", "paper_station_id", "station_name_cn", "observed",
            "pure_saits", "hgr_saits", "upstream_mean", "downstream_mean",
            "upstream_coverage", "downstream_coverage",
        ])
        for row in zip(dates.astype(str), gap.astype(int), true, saits, hgr, up, down, up_cov, down_cov):
            writer.writerow([row[0], row[1], candidate.paper_station_id, candidate.station_name_cn, *row[2:]])
    return png_path, pdf_path, csv_path


def write_station_mapping(output_dir: Path, station_map: Dict[int, Tuple[str, str, str]]) -> Path:
    path = output_dir / "station_paper_id_mapping.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["station_index_1based", "station_name_cn", "station_type", "paper_station_id"])
        for idx in sorted(station_map):
            paper_id, name, station_type = station_map[idx]
            writer.writerow([idx, name, station_type, paper_id])
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=VAL5_DIR)
    parser.add_argument("--font-dir", type=Path, default=DEFAULT_FONT_DIR)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-per-station", type=int, default=0)
    parser.add_argument("--length", type=int, default=252)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--start-date", default="2020-11-09 00:00:00")
    parser.add_argument("--freq-hours", type=int, default=4)
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    station_cap_suffix = f"_max{args.max_per_station}perstation" if args.max_per_station > 0 else ""
    out_dir = args.output_root / f"L252_spatial_case_candidates_seed42_sharedaxis{station_cap_suffix}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    setup_times_font(args.font_dir)
    station_map = build_station_map()
    station_mapping_path = write_station_mapping(out_dir, station_map)

    run_config_dir = out_dir / "run_configs"
    hgr_config_runtime = config_copy_with_output(HGR_CONFIG, run_config_dir / "hgr_seed42_runtime.yaml", out_dir / "module_output_hgr")
    saits_config_runtime = config_copy_with_output(SAITS_CONFIG, run_config_dir / "pure_saits_seed42_runtime.yaml", out_dir / "module_output_pure_saits")
    hgr = import_module("hgr_saits_seed42_spatial_case_module", HGR_SCRIPT, hgr_config_runtime)
    saits = import_module("pure_saits_seed42_spatial_case_module", SAITS_SCRIPT, saits_config_runtime)
    hgr.NUM_WORKERS = 0
    hgr.PERSISTENT_WORKERS = False
    hgr.BATCH_SIZE = int(args.batch_size)

    arrays = hgr.prepare_arrays()
    _, _, x_test = hgr.split_by_time(arrays.target_true_std)
    _, _, m_test = hgr.split_by_time(arrays.m_orig)
    _, _, met_test = hgr.split_by_time(arrays.met_std)
    base_seed = int(getattr(hgr, "TEST_EVAL_BLOCK_SEED", 5051)) + int(args.length) * 1009
    test_ds = hgr.WQWindowDataset(
        x_test, m_test, met_test, arrays.upstream_indices, arrays.downstream_indices,
        mode="test",
        block_lengths_override=[int(args.length)],
        num_blocks_override=int(getattr(hgr, "TEST_NUM_BLOCKS_PER_SAMPLE", 1)),
        base_seed_override=base_seed,
    )
    loader = DataLoader(test_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0, pin_memory=(hgr.device.type == "cuda"), drop_last=False)
    hgr_model = load_hgr_model(hgr, arrays, HGR_CKPT)
    saits_model = load_saits_model(saits, SAITS_CKPT, hgr.device)

    target_to_idx = {name: i for i, name in enumerate(hgr.TARGET_NAMES)}
    ph_idx = target_to_idx["pH"]
    do_idx = target_to_idx["溶解氧"]
    total_t = arrays.target_true_std.shape[0]
    test_offset = int(total_t * float(hgr.TRAIN_RATIO)) + int(total_t * float(hgr.VAL_RATIO))
    full_dates = build_time_index(total_t, args.start_date, args.freq_hours)

    ph_candidates: List[Candidate] = []
    do_candidates: List[Candidate] = []
    candidate_buffer_limit = max(args.top_k, 1000) if args.max_per_station > 0 else args.top_k
    processed = 0

    with torch.no_grad():
        for batch in loader:
            batch_size = int(batch["x_true"].shape[0])
            b = move_batch(batch, hgr.device)
            hgr_out = hgr_model(
                x_in=b["x_in"], m_in=b["m_in"], up_feat=b["up_feat"], up_avail=b["up_avail"],
                down_feat=b["down_feat"], down_avail=b["down_avail"], met=b["met"], gap=b["gap"],
            )
            saits_out = saits_model(x_in=b["x_in"], m_in=b["m_in"], gap=b["gap"], station_id=b["station_id"])
            true_np = b["x_true"].detach().cpu().numpy()
            hgr_np = hgr_out["imputation_final"].detach().cpu().numpy()
            saits_np = saits_out["imputation_final"].detach().cpu().numpy()
            mask_np = b["m_art"].detach().cpu().numpy()

            for j in range(batch_size):
                dataset_idx = processed + j
                start_in_test, station_idx = test_ds.indices[dataset_idx]
                station_1 = int(station_idx) + 1
                paper_id, station_name, _ = station_map[station_1]
                if len(arrays.upstream_indices[station_idx]) == 0 or len(arrays.downstream_indices[station_idx]) == 0:
                    continue
                abs_start = test_offset + int(start_in_test)
                dates = full_dates[abs_start:abs_start + int(hgr.SEQ_LEN)]

                for kind, target_idx, target_name, candidates in [
                    ("pH", ph_idx, "pH", ph_candidates),
                    ("DO", do_idx, "溶解氧", do_candidates),
                ]:
                    gap_info = contiguous_gap(mask_np[j, :, target_idx])
                    if gap_info is None:
                        continue
                    gap_start, gap_end = gap_info
                    if gap_end - gap_start != int(args.length):
                        continue
                    true = inverse_target(true_np[j, :, target_idx], target_idx, arrays.target_mean, arrays.target_std_val)
                    hgr_pred = inverse_target(hgr_np[j, :, target_idx], target_idx, arrays.target_mean, arrays.target_std_val)
                    saits_pred = inverse_target(saits_np[j, :, target_idx], target_idx, arrays.target_mean, arrays.target_std_val)
                    up_mean, up_cov = neighbor_mean_original(
                        x_test, m_test, int(start_in_test), int(hgr.SEQ_LEN), int(station_idx),
                        target_idx, arrays.upstream_indices, arrays.target_mean, arrays.target_std_val,
                    )
                    down_mean, down_cov = neighbor_mean_original(
                        x_test, m_test, int(start_in_test), int(hgr.SEQ_LEN), int(station_idx),
                        target_idx, arrays.downstream_indices, arrays.target_mean, arrays.target_std_val,
                    )
                    gap_slice = slice(gap_start, gap_end)
                    score, metrics = score_candidate(
                        true[gap_slice], saits_pred[gap_slice], hgr_pred[gap_slice],
                        up_mean[gap_slice], down_mean[gap_slice], up_cov[gap_slice], down_cov[gap_slice],
                    )
                    if metrics["improvement"] <= 0:
                        continue
                    gap_mask = np.zeros(int(hgr.SEQ_LEN), dtype=np.float32)
                    gap_mask[gap_start:gap_end] = 1.0
                    keep_top(
                        candidates,
                        Candidate(
                            kind=kind,
                            rank_score=float(score),
                            target_name=target_name,
                            target_idx=target_idx,
                            dataset_idx=dataset_idx,
                            start_in_test=int(start_in_test),
                            station_idx=int(station_idx),
                            paper_station_id=paper_id,
                            station_name_cn=station_name,
                            gap_start=int(gap_start),
                            gap_end=int(gap_end),
                            rmse_saits=metrics["rmse_saits"],
                            rmse_hgr=metrics["rmse_hgr"],
                            improvement=metrics["improvement"],
                            improvement_pct=metrics["improvement_pct"],
                            hgr_closer_ratio=metrics["hgr_closer_ratio"],
                            true_range=metrics["true_range"],
                            up_range=metrics["up_range"],
                            down_range=metrics["down_range"],
                            up_coverage=metrics["up_coverage"],
                            down_coverage=metrics["down_coverage"],
                            start_time=str(dates[0]),
                            gap_start_time=str(dates[gap_start]),
                            gap_end_time=str(dates[gap_end - 1]),
                            arrays={
                                "dates": dates.to_numpy(),
                                "true": true.astype(np.float64),
                                "saits": saits_pred.astype(np.float64),
                                "hgr": hgr_pred.astype(np.float64),
                                "upstream": up_mean.astype(np.float64),
                                "downstream": down_mean.astype(np.float64),
                                "upstream_coverage": up_cov.astype(np.float64),
                                "downstream_coverage": down_cov.astype(np.float64),
                                "gap_mask": gap_mask,
                                "rank": np.array([0], dtype=np.int32),
                            },
                        ),
                        candidate_buffer_limit,
                    )
            processed += batch_size

    ph_candidates = select_ranked_candidates(ph_candidates, args.top_k, args.max_per_station)
    do_candidates = select_ranked_candidates(do_candidates, args.top_k, args.max_per_station)
    rows = []
    for candidates in [ph_candidates, do_candidates]:
        for rank, cand in enumerate(candidates, start=1):
            cand.arrays["rank"] = np.array([rank], dtype=np.int32)
            png_path, pdf_path, data_csv = make_plot(cand, out_dir)
            rows.append({
                "kind": cand.kind,
                "rank": rank,
                "target": cand.target_name,
                "paper_station_id": cand.paper_station_id,
                "station_name_cn": cand.station_name_cn,
                "station_index_1based": cand.station_idx + 1,
                "dataset_idx": cand.dataset_idx,
                "start_in_test": cand.start_in_test,
                "gap_start": cand.gap_start,
                "gap_end_exclusive": cand.gap_end,
                "window_start_time": cand.start_time,
                "gap_start_time": cand.gap_start_time,
                "gap_end_time": cand.gap_end_time,
                "rmse_saits": cand.rmse_saits,
                "rmse_hgr": cand.rmse_hgr,
                "improvement": cand.improvement,
                "improvement_pct": cand.improvement_pct,
                "hgr_closer_ratio": cand.hgr_closer_ratio,
                "true_range": cand.true_range,
                "up_range": cand.up_range,
                "down_range": cand.down_range,
                "up_coverage": cand.up_coverage,
                "down_coverage": cand.down_coverage,
                "rank_score": cand.rank_score,
                "png": str(png_path),
                "pdf": str(pdf_path),
                "data_csv": str(data_csv),
            })

    index_path = out_dir / "candidate_index.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with index_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "created_at": stamp,
        "output_dir": str(out_dir),
        "station_mapping": str(station_mapping_path),
        "length": args.length,
        "top_k": args.top_k,
        "max_per_station": args.max_per_station,
        "neighbor_bar_alpha": NEIGHBOR_BAR_ALPHA,
        "y_axis_policy": "left and right y-axes share identical limits and ticks across station and neighbor series",
        "base_seed": base_seed,
        "test_windows": len(test_ds),
        "processed_windows": processed,
        "hgr_script": str(HGR_SCRIPT),
        "hgr_config_runtime": str(hgr_config_runtime),
        "hgr_checkpoint": str(HGR_CKPT),
        "saits_script": str(SAITS_SCRIPT),
        "saits_config_runtime": str(saits_config_runtime),
        "saits_checkpoint": str(SAITS_CKPT),
        "note": "Upstream/downstream bars are mask-weighted means of available neighboring stations for the same target.",
    }
    with (out_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "output_dir": str(out_dir),
        "candidate_index": str(index_path),
        "station_mapping": str(station_mapping_path),
        "ph_candidates": len(ph_candidates),
        "do_candidates": len(do_candidates),
        "total_rows": len(rows),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
