#!/usr/bin/env python3
"""Bundle section 3.1 source files on the remote server using ASCII arcnames."""

from __future__ import annotations

import tarfile
from pathlib import Path


ROOT = Path("/home/fanyunkai/FYK_Saits_feature")
OUT = ROOT / "section31_bundle.tgz"
SEEDS = [42, 2024, 3407, 5051]
LENGTHS = [6, 18, 42, 84, 126, 168, 210, 252]


def find_hgr_dir() -> Path:
    candidates = [p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("saits_5.3_")]
    if not candidates:
        raise FileNotFoundError("Could not find saits_5.3 directory")
    return candidates[0]


def find_original_scale_dir(hgr_dir: Path) -> Path:
    candidates = [p for p in hgr_dir.iterdir() if p.is_dir() and p.name.startswith("seed42") and p.name != "seed42"]
    if not candidates:
        raise FileNotFoundError("Could not find seed42 original-scale result directory")
    return candidates[0]


def add_if_exists(tar: tarfile.TarFile, path: Path, arcname: str) -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))
    tar.add(path, arcname=arcname)


def main() -> None:
    hgr_dir = find_hgr_dir()
    original_dir = find_original_scale_dir(hgr_dir)

    with tarfile.open(OUT, "w:gz") as tar:
        add_if_exists(
            tar,
            ROOT / "other_models" / "without_met" / "baseline_no_met_results" / "summary_all_models_mean.csv",
            "baseline_no_met_summary_all_models_mean.csv",
        )

        for seed in SEEDS:
            add_if_exists(
                tar,
                ROOT / "saits_1_baseline" / f"seed{seed}" / "results" / "test_metrics_by_block_length.csv",
                f"saits_seed{seed}_block.csv",
            )
            add_if_exists(
                tar,
                hgr_dir / f"seed{seed}" / "results" / "test_metrics_by_block_length.csv",
                f"hgr_seed{seed}_block.csv",
            )
            for length in LENGTHS:
                add_if_exists(
                    tar,
                    hgr_dir / f"seed{seed}" / "results" / f"test_metrics_by_target_L{length}.csv",
                    f"hgr_seed{seed}_target_L{length}.csv",
                )

        for filename in [
            "seed42_original_scale_predictions.npz",
            "seed42_original_scale_metrics_by_target.csv",
            "seed42_original_scale_points.csv.gz",
            "seed42_original_scale_scatter_multipanel.png",
            "seed42_original_scale_scatter_multipanel.pdf",
            "seed42_original_scale_overall_metrics.json",
            "export_metadata.json",
        ]:
            add_if_exists(tar, original_dir / filename, filename)

    print(OUT)


if __name__ == "__main__":
    main()
