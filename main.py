"""
DeepfakeGuard-X: Main Command-Line Interface, Reproducible Experiment Manager,
Baseline Comparison Suite, and 10-Way Ablation Framework.

Provides:
1. `ExperimentManager`: Records Experiment ID, model architecture, dataset split IDs,
   seed, hyperparameters, augmentation settings, checkpoint path, evaluation metrics,
   and runtime into machine-readable JSON/CSV manifests, and supports reproducing runs.
2. Research Experiment Runners (Experiments 1-8, Protocols A-E, Baselines A-D vs. SFR-Net).
3. `run_ablation_suite`: Executes the 10-way ablation study comparing spatial-only,
   frequency-only, fusion types, robustness profiles, consistency regularization,
   backbones, and frequency bands.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from torch.utils.data import DataLoader

from dataset import (
    DeepfakeDataset,
    MetadataDatasetAdapter,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_resolution_degradation,
    build_dataloaders,
    create_cross_dataset_splits,
    create_cross_generator_splits,
    create_leak_free_splits,
    create_leave_one_generator_out_splits,
)
from evaluation import (
    compute_classification_metrics,
    evaluate_cross_generator_generalization,
    evaluate_degradation_sweep,
    evaluate_model,
    evaluate_robustness_suite,
    plot_confusion_matrix,
    plot_reliability_diagram,
    plot_robustness_curves,
    plot_roc_and_pr_curves,
    run_inference_on_dataloader,
)
from inference import DeepfakeInferenceEngine, aggregate_frame_probabilities
from model import (
    SUPPORTED_BACKBONES,
    SUPPORTED_MODEL_VARIANTS,
    DeepfakeDetector,
    load_checkpoint,
    save_checkpoint,
)
from preprocessing import ImagePreprocessor, load_config
from trainer import DeepfakeTrainer, resolve_device, seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("DeepfakeGuard-X")


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars to strict RFC-8259 JSON values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.generic):
        return _sanitize_json(obj.item())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


# ==============================================================================
# 1. Reproducibility & Experiment Management System
# ==============================================================================


class ExperimentManager:
    """
    Manages reproducible experiment tracking, directory creation, manifest logging,
    and configuration snapshot archiving.
    """

    def __init__(self, base_dir: Union[str, Path] = "experiments") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create_experiment_dir(self, experiment_id: str) -> Path:
        clean_id = str(experiment_id).strip()
        if (
            not clean_id
            or clean_id in (".", "..")
            or "/" in clean_id
            or "\\" in clean_id
            or "\x00" in clean_id
        ):
            raise ValueError(
                f"Invalid experiment_id '{experiment_id}': must be a single safe directory name."
            )
        base_resolved = self.base_dir.resolve()
        exp_dir = (base_resolved / clean_id).resolve()
        if not exp_dir.is_relative_to(base_resolved):
            raise ValueError(
                f"Path traversal detected for experiment_id '{experiment_id}'."
            )
        exp_dir.mkdir(parents=True, exist_ok=True)
        return exp_dir

    def record_experiment(
        self,
        experiment_id: str,
        config: Dict[str, Any],
        splits: Dict[str, pd.DataFrame],
        checkpoint_path: Optional[Union[str, Path]],
        metrics: Dict[str, Any],
        runtime_seconds: float,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save a comprehensive machine-readable provenance manifest (JSON) and config snapshot (YAML).
        """
        exp_dir = self.create_experiment_dir(experiment_id)
        group_col = config.get("dataset", {}).get("video_column", "video_id")

        split_identifiers: Dict[str, Any] = {}
        for split_name, split_df in splits.items():
            if not split_df.empty and group_col in split_df.columns:
                groups = sorted(split_df[group_col].astype(str).unique().tolist())
            else:
                groups = []
            split_identifiers[split_name] = {
                "num_samples": int(len(split_df)),
                "num_groups": int(len(groups)),
                "group_ids": groups,
            }

        manifest: Dict[str, Any] = {
            "experiment_id": str(experiment_id),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "training_seed": int(config.get("project", {}).get("seed", 42)),
            "model_architecture": copy.deepcopy(config.get("model", {})),
            "dataset_configuration": copy.deepcopy(config.get("dataset", {})),
            "hyperparameters": copy.deepcopy(config.get("training", {})),
            "augmentation_configuration": copy.deepcopy(config.get("augmentation", {})),
            "dataset_split_identifiers": split_identifiers,
            "checkpoint_location": str(checkpoint_path) if checkpoint_path else None,
            "evaluation_metrics": metrics,
            "runtime_seconds": round(float(runtime_seconds), 3),
        }
        if extra_metadata:
            manifest["extra_metadata"] = extra_metadata

        manifest_path = exp_dir / "experiment_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(_sanitize_json(manifest), f, indent=2, allow_nan=False)

        config_path = exp_dir / "config_snapshot.yaml"
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        return manifest_path

    @staticmethod
    def load_manifest(manifest_path: Union[str, Path]) -> Dict[str, Any]:
        """Load a previously saved experiment provenance manifest JSON."""
        path = Path(manifest_path)
        if not path.exists():
            raise FileNotFoundError(f"Experiment manifest not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def reproduce_experiment(
        self,
        manifest_path: Union[str, Path],
        metadata_df: Optional[pd.DataFrame] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Reproduce an experiment from a saved `experiment_manifest.json` (and its adjacent
        `config_snapshot.yaml`), restoring the exact seed, model architecture, split group IDs,
        and hyperparameters.
        """
        manifest_file = Path(manifest_path)
        manifest = self.load_manifest(manifest_file)
        snapshot_path = manifest_file.parent / "config_snapshot.yaml"

        if snapshot_path.exists():
            config = load_config(snapshot_path)
        else:
            config = {
                "project": {
                    "name": "DeepfakeGuard-X",
                    "seed": manifest.get("training_seed", 42),
                    "device": "auto",
                    "output_dir": str(self.base_dir),
                    "checkpoint_dir": str(self.base_dir / "checkpoints"),
                },
                "preprocessing": {"image_size": 224},
                "dataset": manifest.get("dataset_configuration", {}),
                "model": manifest.get("model_architecture", {}),
                "training": manifest.get("hyperparameters", {}),
                "augmentation": manifest.get("augmentation_configuration", {}),
                "evaluation": {"classification_threshold": 0.5},
            }

        seed = int(manifest.get("training_seed", config.get("project", {}).get("seed", 42)))
        config.setdefault("project", {})["seed"] = seed
        seed_everything(seed)

        if metadata_df is None:
            adapter = MetadataDatasetAdapter.from_config(config)
            metadata_df = adapter.load_metadata(validate_files_exist=True)

        group_col = config.get("dataset", {}).get("video_column", "video_id")
        saved_splits = manifest.get("dataset_split_identifiers", {})
        splits: Dict[str, pd.DataFrame] = {}

        if saved_splits and group_col in metadata_df.columns:
            for split_name, split_info in saved_splits.items():
                gids = set(str(g) for g in split_info.get("group_ids", []))
                if gids:
                    splits[split_name] = metadata_df[
                        metadata_df[group_col].astype(str).isin(gids)
                    ].reset_index(drop=True)
        if not splits or "train" not in splits:
            splits = create_leak_free_splits(metadata_df, seed=seed)

        raw_exp_id = Path(str(manifest.get("experiment_id", "exp"))).name or "exp"
        repro_id = f"{raw_exp_id}_reproduced"
        target_base = Path(output_dir) if output_dir else self.base_dir
        return execute_single_configuration(
            experiment_id=repro_id,
            splits=splits,
            config=config,
            base_output_dir=target_base,
        )


# ==============================================================================
# 2. Core Research Experiments & Baseline Comparisons
# ==============================================================================


def execute_single_configuration(
    experiment_id: str,
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
    base_output_dir: Union[str, Path] = "experiments",
    evaluate_degraded: bool = False,
    resume_from: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Train and evaluate a single model/training configuration on pre-computed splits,
    recording full provenance via `ExperimentManager`.
    """
    t0 = time.perf_counter()
    exp_mgr = ExperimentManager(base_dir=base_output_dir)
    exp_dir = exp_mgr.create_experiment_dir(experiment_id)

    cfg = copy.deepcopy(config)
    seed = int(cfg.get("project", {}).get("seed", 42))
    seed_everything(seed)

    cfg["project"]["output_dir"] = str(exp_dir)
    cfg["project"]["checkpoint_dir"] = str(exp_dir / "checkpoints")

    loaders = build_dataloaders(splits, cfg)
    model = DeepfakeDetector.from_config(cfg)
    num_params = model.count_parameters(trainable_only=True)

    trainer = DeepfakeTrainer(model=model, config=cfg)
    history = trainer.fit(loaders["train"], loaders.get("val"), resume_from=resume_from)

    best_ckpt = history.best_checkpoint_path
    best_epoch = history.best_epoch
    if best_ckpt and Path(best_ckpt).exists():
        model, ckpt_meta = load_checkpoint(best_ckpt, device=trainer.device)
        best_epoch = int(ckpt_meta.get("epoch", best_epoch))

    # Optional post-hoc temperature scaling calibration on validation split
    eval_cfg = cfg.get("evaluation", {})
    if bool(eval_cfg.get("calibrate_temperature", False)) and "val" in loaders and len(loaders["val"]) > 0:
        calibrated_t = model.calibrate_temperature(loaders["val"], device=trainer.device)
        logger.info("Calibrated temperature on validation split: T=%.4f", calibrated_t)
        if best_ckpt:
            save_checkpoint(
                model=model,
                checkpoint_path=best_ckpt,
                epoch=best_epoch,
                metrics={"calibrated_temperature": calibrated_t},
                config=cfg,
            )

    threshold = float(eval_cfg.get("classification_threshold", 0.5))
    n_bins = int(eval_cfg.get("calibration_bins", 10))
    target_fprs = tuple(float(x) for x in eval_cfg.get("tpr_at_fpr_targets", [0.01, 0.05, 0.10]))
    test_key = "test" if "test" in loaders else "in_domain_test"
    report, preds_df = evaluate_model(
        model,
        loaders[test_key],
        device=trainer.device,
        threshold=threshold,
        n_bins=n_bins,
        target_fprs=target_fprs,
    )

    preds_df.to_csv(exp_dir / "test_predictions.csv", index=False)
    plt.close(plot_confusion_matrix(report.confusion_matrix, output_path=exp_dir / "confusion_matrix.png"))
    plt.close(plot_roc_and_pr_curves(report, output_path=exp_dir / "roc_pr_curves.png"))
    plt.close(plot_reliability_diagram(report, output_path=exp_dir / "reliability_diagram.png"))

    metrics_summary = report.to_dict()
    metrics_summary["trainable_params"] = num_params
    metrics_summary["temperature"] = round(float(model.temperature), 4)

    if "unseen_test" in loaders:
        unseen_rep, _ = evaluate_model(
            model,
            loaders["unseen_test"],
            device=trainer.device,
            threshold=threshold,
            n_bins=n_bins,
            target_fprs=target_fprs,
        )
        unseen_dict = unseen_rep.to_dict()
        metrics_summary["unseen_roc_auc"] = unseen_dict["roc_auc"]
        metrics_summary["unseen_f1_score"] = unseen_dict["f1_score"]
        metrics_summary["unseen_eer"] = unseen_dict["equal_error_rate"]

    if evaluate_degraded:
        deg_df = evaluate_degradation_sweep(
            model=model,
            metadata_df=splits[test_key],
            degradation_name="JPEG Q=50",
            param_name="quality",
            param_values=[50],
            degradation_builder=lambda q: (lambda img: apply_jpeg_compression(img, quality=int(q))),
            preprocessor=ImagePreprocessor.from_config(cfg),
            batch_size=int(cfg["training"]["batch_size"]),
            device=trainer.device,
            threshold=threshold,
            n_bins=n_bins,
            target_fprs=target_fprs,
        )
        metrics_summary["degraded_roc_auc"] = float(deg_df["roc_auc"].iloc[0])
        metrics_summary["degraded_f1_score"] = float(deg_df["f1_score"].iloc[0])

    runtime = time.perf_counter() - t0
    exp_mgr.record_experiment(
        experiment_id=experiment_id,
        config=cfg,
        splits=splits,
        checkpoint_path=best_ckpt,
        metrics=metrics_summary,
        runtime_seconds=runtime,
    )
    return metrics_summary


def run_experiment_1_baseline(
    metadata_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/exp1_baseline",
    resume_from: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Experiment 1 (Protocol A): In-Domain Deepfake Classification & Calibration.
    """
    seed = int(config.get("project", {}).get("seed", 42))
    d_cfg = config.get("dataset", {})
    ratios = d_cfg.get("split_ratios", {})
    splits = create_leak_free_splits(
        metadata_df,
        train_ratio=float(ratios.get("train", 0.70)),
        val_ratio=float(ratios.get("val", 0.15)),
        test_ratio=float(ratios.get("test", 0.15)),
        group_col=d_cfg.get("video_column", "video_id"),
        seed=seed,
        check_near_duplicates=bool(d_cfg.get("check_near_duplicates", False)),
    )
    resolved_out = Path(output_dir).resolve()
    out_parent = resolved_out.parent
    exp_name = resolved_out.name
    metrics = execute_single_configuration(
        experiment_id=exp_name,
        splits=splits,
        config=config,
        base_output_dir=out_parent,
        resume_from=resume_from,
    )
    return {"metrics": metrics}


def run_baseline_comparison(
    metadata_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "experiments/baselines_comparison",
) -> pd.DataFrame:
    """
    Compare all 4 Research Baselines (A, B, C, D) against the proposed SFR-Net
    on identical dataset splits and evaluation protocols:
      - Baseline A: ResNet-18 Spatial Only (standard aug)
      - Baseline B: EfficientNet-B0 Spatial Only (standard aug)
      - Baseline C: 2D DCT Frequency Only (standard aug)
      - Baseline D: Spatial-Frequency Fusion without robustness training (aug='none')
      - Proposed SFR-Net: Spatial-Frequency Fusion + combined robustness + consistency reg.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("project", {}).get("seed", 42))
    splits = create_leak_free_splits(metadata_df, seed=seed)

    specs = [
        ("baseline_a_resnet", "standard", False),
        ("baseline_b_efficientnet", "standard", False),
        ("baseline_c_frequency", "standard", False),
        ("baseline_d_fusion_no_rob", "none", False),
        ("sfr_net", "combined_robustness", True),
    ]

    rows: List[Dict[str, Any]] = []
    for variant_name, aug_profile, use_cons in specs:
        cfg = copy.deepcopy(config)
        cfg["model"]["variant"] = variant_name
        cfg["augmentation"]["profile"] = aug_profile
        cfg["training"].setdefault("consistency_regularization", {})["enabled"] = use_cons

        metrics = execute_single_configuration(
            experiment_id=variant_name,
            splits=splits,
            config=cfg,
            base_output_dir=out,
            evaluate_degraded=True,
        )
        rows.append(
            {
                "model_variant": variant_name,
                "augmentation_profile": aug_profile,
                "consistency_reg": use_cons,
                **metrics,
            }
        )

    df_res = pd.DataFrame(rows)
    df_res.to_csv(out / "baseline_comparison_table.csv", index=False)
    return df_res


# ==============================================================================
# 3. Reusable 10-Way Ablation Study Framework (Section 9)
# ==============================================================================


def run_ablation_suite(
    metadata_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "experiments/ablations",
) -> pd.DataFrame:
    """
    Execute the 10-part ablation study comparing:
      1. Spatial branch only
      2. Frequency branch only
      3. Spatial + frequency fusion (concatenation)
      4. Learnable weighted fusion vs. Attention fusion
      5. Fusion without robustness training
      6. Fusion with robustness training
      7. Without consistency regularization
      8. With consistency regularization
      9. Backbone architecture comparison (ResNet-18 vs. EfficientNet-B0)
      10. Frequency band configurations (low-only vs. mid+high only)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("project", {}).get("seed", 42))
    splits = create_leak_free_splits(metadata_df, seed=seed)

    ablation_configs = [
        {
            "id": "01_spatial_only",
            "branch_mode": "spatial_only",
            "fusion_type": "concat",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": False,
        },
        {
            "id": "02_frequency_only",
            "branch_mode": "frequency_only",
            "fusion_type": "concat",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": False,
        },
        {
            "id": "03_fusion_concat",
            "branch_mode": "both",
            "fusion_type": "concat",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": False,
        },
        {
            "id": "04_fusion_weighted",
            "branch_mode": "both",
            "fusion_type": "weighted",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": False,
        },
        {
            "id": "05_fusion_no_robustness",
            "branch_mode": "both",
            "fusion_type": "attention",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "none",
            "consistency": False,
        },
        {
            "id": "06_fusion_compression_only",
            "branch_mode": "both",
            "fusion_type": "attention",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "compression_only",
            "consistency": False,
        },
        {
            "id": "07_fusion_combined_no_consistency",
            "branch_mode": "both",
            "fusion_type": "attention",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": False,
        },
        {
            "id": "08_with_consistency_sfr_net",
            "branch_mode": "both",
            "fusion_type": "attention",
            "backbone": "resnet18",
            "bands": ["low", "mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": True,
        },
        {
            "id": "09_backbone_efficientnet_b0",
            "branch_mode": "both",
            "fusion_type": "attention",
            "backbone": "efficientnet_b0",
            "bands": ["low", "mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": True,
        },
        {
            "id": "10a_freq_low_band_only",
            "branch_mode": "both",
            "fusion_type": "attention",
            "backbone": "resnet18",
            "bands": ["low"],
            "aug_profile": "combined_robustness",
            "consistency": True,
        },
        {
            "id": "10b_freq_mid_high_bands",
            "branch_mode": "both",
            "fusion_type": "attention",
            "backbone": "resnet18",
            "bands": ["mid", "high"],
            "aug_profile": "combined_robustness",
            "consistency": True,
        },
    ]

    rows: List[Dict[str, Any]] = []
    for spec in ablation_configs:
        cfg = copy.deepcopy(config)
        cfg["model"]["variant"] = "sfr_net"
        cfg["model"]["branch_mode"] = spec["branch_mode"]
        cfg["model"]["fusion_type"] = spec["fusion_type"]
        cfg["model"]["backbone"] = spec["backbone"]
        cfg["model"].setdefault("frequency", {})["active_bands"] = spec["bands"]
        cfg["augmentation"]["profile"] = spec["aug_profile"]
        cfg["training"].setdefault("consistency_regularization", {})["enabled"] = spec["consistency"]

        metrics = execute_single_configuration(
            experiment_id=spec["id"],
            splits=splits,
            config=cfg,
            base_output_dir=out,
            evaluate_degraded=True,
        )
        rows.append(
            {
                "ablation_id": spec["id"],
                "branch_mode": spec["branch_mode"],
                "fusion_type": spec["fusion_type"],
                "backbone": spec["backbone"],
                "frequency_bands": ",".join(spec["bands"]),
                "aug_profile": spec["aug_profile"],
                "consistency": spec["consistency"],
                **metrics,
            }
        )

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(out / "ablation_comparison.csv", index=False)

    # Save comparative bar plot of Clean vs Degraded ROC-AUC across ablations
    fig, ax = plt.subplots(figsize=(11, 5))
    x_pos = np.arange(len(ablation_df))
    y_col = "roc_auc" if not ablation_df["roc_auc"].isna().all() else "accuracy"
    deg_col = "degraded_roc_auc" if y_col == "roc_auc" else "degraded_f1_score"
    has_deg = deg_col in ablation_df.columns and not ablation_df[deg_col].isna().all()
    if has_deg:
        width = 0.38
        ax.bar(x_pos - width / 2, ablation_df[y_col], width=width, color="steelblue", alpha=0.9, label=f"Clean {y_col.upper()}")
        ax.bar(x_pos + width / 2, ablation_df[deg_col], width=width, color="darkorange", alpha=0.85, label="Degraded (JPEG Q=50)")
    else:
        ax.bar(x_pos, ablation_df[y_col], color="steelblue", alpha=0.85, label=f"Clean {y_col.upper()}")
    ax.set_xticks(list(x_pos))
    ax.set_xticklabels(ablation_df["ablation_id"], rotation=35, ha="right")
    ax.set_ylabel(y_col.upper())
    ax.set_title("SFR-Net 10-Way Ablation Study Comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "ablation_comparison.png", dpi=150)
    plt.close(fig)

    return ablation_df


# ==============================================================================
# 4. Robustness & Cross-Generator Experiment Runners (Experiments 2 - 8)
# ==============================================================================


def run_experiment_2_jpeg_robustness(
    model: DeepfakeDetector,
    test_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/exp2_jpeg_robustness",
) -> pd.DataFrame:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.get("project", {}).get("device", "auto"))
    qualities = config.get("evaluation", {}).get("robustness", {}).get(
        "jpeg_qualities", [100, 85, 70, 50, 30, 15]
    )
    threshold = float(config.get("evaluation", {}).get("classification_threshold", 0.5))
    batch_size = int(config.get("training", {}).get("batch_size", 16))

    df_res = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="JPEG Compression",
        param_name="quality",
        param_values=qualities,
        degradation_builder=lambda q: (lambda img: apply_jpeg_compression(img, quality=int(q))),
        preprocessor=ImagePreprocessor.from_config(config),
        batch_size=batch_size,
        device=device,
        threshold=threshold,
    )
    df_res.to_csv(out / "jpeg_robustness.csv", index=False)
    plt.close(plot_robustness_curves({"jpeg": df_res}, output_path=out / "jpeg_robustness_curve.png"))
    return df_res


def run_experiment_3_blur_and_noise(
    model: DeepfakeDetector,
    test_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/exp3_blur_noise",
) -> Dict[str, pd.DataFrame]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.get("project", {}).get("device", "auto"))
    rob_cfg = config.get("evaluation", {}).get("robustness", {})
    blur_sigmas = rob_cfg.get("blur_sigmas", [0.0, 0.5, 1.0, 2.0, 3.0])
    noise_stds = rob_cfg.get("noise_stds", [0.0, 0.01, 0.03, 0.05, 0.08])
    threshold = float(config.get("evaluation", {}).get("classification_threshold", 0.5))
    batch_size = int(config.get("training", {}).get("batch_size", 16))
    seed = int(config.get("project", {}).get("seed", 42))
    prep = ImagePreprocessor.from_config(config)

    blur_df = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Gaussian Blur",
        param_name="sigma",
        param_values=blur_sigmas,
        degradation_builder=lambda s: (lambda img: apply_gaussian_blur(img, sigma=float(s))),
        preprocessor=prep,
        batch_size=batch_size,
        device=device,
        threshold=threshold,
    )

    def _noise_builder(st: Union[int, float]):
        rng = np.random.default_rng(seed)
        return lambda img: apply_gaussian_noise(img, std=float(st), rng=rng)

    noise_df = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Gaussian Noise",
        param_name="std",
        param_values=noise_stds,
        degradation_builder=_noise_builder,
        preprocessor=prep,
        batch_size=batch_size,
        device=device,
        threshold=threshold,
    )

    blur_df.to_csv(out / "blur_robustness.csv", index=False)
    noise_df.to_csv(out / "noise_robustness.csv", index=False)
    plt.close(
        plot_robustness_curves(
            {"blur": blur_df, "noise": noise_df}, output_path=out / "blur_noise_curves.png"
        )
    )
    return {"blur": blur_df, "noise": noise_df}


def run_experiment_4_resolution_degradation(
    model: DeepfakeDetector,
    test_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/exp4_resolution",
) -> pd.DataFrame:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.get("project", {}).get("device", "auto"))
    scales = config.get("evaluation", {}).get("robustness", {}).get(
        "resolution_scales", [1.0, 0.75, 0.5, 0.35, 0.25]
    )
    threshold = float(config.get("evaluation", {}).get("classification_threshold", 0.5))
    batch_size = int(config.get("training", {}).get("batch_size", 16))

    res_df = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Resolution Reduction",
        param_name="scale",
        param_values=scales,
        degradation_builder=lambda sc: (lambda img: apply_resolution_degradation(img, scale=float(sc))),
        preprocessor=ImagePreprocessor.from_config(config),
        batch_size=batch_size,
        device=device,
        threshold=threshold,
    )
    res_df.to_csv(out / "resolution_robustness.csv", index=False)
    plt.close(plot_robustness_curves({"resolution": res_df}, output_path=out / "resolution_curve.png"))
    return res_df


def run_experiment_5_cross_generator(
    metadata_df: pd.DataFrame,
    train_generators: Sequence[str],
    unseen_generators: Sequence[str],
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/exp5_cross_generator",
    evaluate_under_degradation: bool = False,
) -> Dict[str, Any]:
    """
    Experiment 5 (Protocols C & E): Cross-Generator Generalization (and optional post-processing).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("project", {}).get("seed", 42))
    seed_everything(seed)

    cg_splits = create_cross_generator_splits(
        metadata_df,
        train_generators=train_generators,
        unseen_generators=unseen_generators,
        seed=seed,
    )
    loaders = build_dataloaders(cg_splits, config)

    cfg = copy.deepcopy(config)
    cfg["project"]["output_dir"] = str(out)
    cfg["project"]["checkpoint_dir"] = str(out / "checkpoints")

    model = DeepfakeDetector.from_config(cfg)
    trainer = DeepfakeTrainer(model=model, config=cfg)
    history = trainer.fit(loaders["train"], loaders["val"])

    if history.best_checkpoint_path and Path(history.best_checkpoint_path).exists():
        model, _ = load_checkpoint(history.best_checkpoint_path, device=trainer.device)

    in_preds = run_inference_on_dataloader(model, loaders["in_domain_test"], device=trainer.device)
    unseen_preds = run_inference_on_dataloader(model, loaders["unseen_test"], device=trainer.device)
    combined_preds = pd.concat([in_preds, unseen_preds], ignore_index=True)

    threshold = float(cfg.get("evaluation", {}).get("classification_threshold", 0.5))
    cg_report = evaluate_cross_generator_generalization(
        combined_preds,
        in_domain_generators=train_generators,
        unseen_generators=unseen_generators,
        threshold=threshold,
    )

    cg_report["generator_table"].to_csv(out / "generator_wise_metrics.csv", index=False)

    if evaluate_under_degradation:
        rob_unseen = evaluate_robustness_suite(
            model, cg_splits["unseen_test"], cfg, device=trainer.device
        )
        for name, rdf in rob_unseen.items():
            rdf.to_csv(out / f"protocol_e_unseen_{name}.csv", index=False)
        plt.close(
            plot_robustness_curves(
                rob_unseen, output_path=out / "protocol_e_unseen_robustness_curves.png"
            )
        )

    with open(out / "cross_generator_report.json", "w", encoding="utf-8") as f:
        json.dump(
            _sanitize_json(
                {
                    "in_domain_metrics": cg_report["in_domain_metrics"],
                    "unseen_metrics": cg_report["unseen_metrics"],
                    "macro_generator_metrics": cg_report["macro_generator_metrics"],
                    "generalization_gap": cg_report["generalization_gap"],
                }
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    return cg_report


def run_experiment_6_backbone_comparison(
    metadata_df: pd.DataFrame,
    config: Dict[str, Any],
    backbones: Sequence[str] = SUPPORTED_BACKBONES,
    output_dir: Union[str, Path] = "outputs/exp6_backbones",
) -> pd.DataFrame:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("project", {}).get("seed", 42))
    splits = create_leak_free_splits(metadata_df, seed=seed)

    rows: List[Dict[str, Any]] = []
    for bb_name in backbones:
        cfg = copy.deepcopy(config)
        cfg["model"]["backbone"] = bb_name
        metrics = execute_single_configuration(
            experiment_id=f"backbone_{bb_name}",
            splits=splits,
            config=cfg,
            base_output_dir=out,
        )
        rows.append({"backbone": bb_name, **metrics})

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(out / "backbone_comparison.csv", index=False)
    return comp_df


def run_experiment_7_image_vs_video(
    predictions_df: pd.DataFrame,
    threshold: float = 0.5,
    strategies: Sequence[str] = ("mean", "median", "top_k", "max"),
    output_dir: Union[str, Path] = "outputs/exp7_image_vs_video",
) -> pd.DataFrame:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    frame_report = compute_classification_metrics(
        predictions_df["y_true"].values, predictions_df["y_prob"].values, threshold=threshold
    )
    rows.append({"level": "frame_level", "aggregation": "none", **frame_report.to_dict()})

    for strat in strategies:
        vid_records: List[Dict[str, Any]] = []
        for vid_id, group in predictions_df.groupby("video_id"):
            agg_prob = aggregate_frame_probabilities(
                group["y_prob"].values, strategy=strat, threshold=threshold
            )
            vid_label = int(round(float(group["y_true"].iloc[0])))
            vid_records.append({"video_id": vid_id, "y_true": vid_label, "y_prob": agg_prob})

        vid_df = pd.DataFrame(vid_records)
        vid_rep = compute_classification_metrics(
            vid_df["y_true"].values, vid_df["y_prob"].values, threshold=threshold
        )
        rows.append({"level": "video_level", "aggregation": strat, **vid_rep.to_dict()})

    result_df = pd.DataFrame(rows)
    result_df.to_csv(out / "image_vs_video_comparison.csv", index=False)
    return result_df


def run_experiment_8_explainability(
    engine: DeepfakeInferenceEngine,
    sample_paths: Sequence[Union[str, Path]],
    output_dir: Union[str, Path] = "outputs/exp8_explainability",
) -> List[Dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    for idx, sample_path in enumerate(sample_paths):
        res = engine.predict_image(
            sample_path, generate_gradcam=True, generate_frequency_map=True
        )
        save_path = out / f"sample_{idx:03d}_{Path(sample_path).stem}_explanation.png"
        if res.gradcam_heatmap is not None and res.gradcam_overlay_rgb is not None:
            engine.explainer.save_explanation(
                res.face_crop_rgb,
                res.gradcam_heatmap,
                res.gradcam_overlay_rgb,
                save_path,
                frequency_rgb=res.frequency_viz_rgb,
            )
        records.append(
            {
                "filepath": str(sample_path),
                "prediction_label": res.prediction_label,
                "fake_probability": res.fake_probability,
                "confidence_score": res.confidence_score,
                "predictive_entropy": res.predictive_entropy,
                "is_uncertain": res.is_uncertain,
                "face_detected": res.face_detected,
                "explanation_image": str(save_path),
                **res.frequency_band_stats,
            }
        )

    pd.DataFrame(records).to_csv(out / "explainability_summary.csv", index=False)
    return records


def run_protocol_b_logo(
    metadata_df: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "experiments/protocol_b_logo",
) -> pd.DataFrame:
    """
    Protocol B: Leave-One-Generator-Out (LOGO) Evaluation.
    Automatically iterates over each fake generator $g_k$, training on all remaining
    generators $G \\setminus \\{g_k\\}$ and evaluating on $g_k$ as the unseen target.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("project", {}).get("seed", 42))
    logo_folds = create_leave_one_generator_out_splits(metadata_df, seed=seed)

    rows: List[Dict[str, Any]] = []
    for held_out_gen, fold_splits in logo_folds.items():
        safe_gen = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in str(held_out_gen))
        metrics = execute_single_configuration(
            experiment_id=f"logo_heldout_{safe_gen}",
            splits=fold_splits,
            config=config,
            base_output_dir=out,
            evaluate_degraded=True,
        )
        rows.append({"held_out_generator": held_out_gen, **metrics})

    logo_df = pd.DataFrame(rows)
    logo_df.to_csv(out / "protocol_b_logo_summary.csv", index=False)
    return logo_df


def run_protocol_d_cross_dataset(
    metadata_df: pd.DataFrame,
    train_datasets: Sequence[str],
    unseen_datasets: Sequence[str],
    config: Dict[str, Any],
    output_dir: Union[str, Path] = "experiments/protocol_d_cross_dataset",
) -> Dict[str, Any]:
    """
    Protocol D: Cross-Dataset Generalization Evaluation.
    Trains on source datasets `train_datasets` and evaluates on unseen target datasets `unseen_datasets`.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("project", {}).get("seed", 42))
    splits = create_cross_dataset_splits(
        metadata_df,
        train_sources=train_datasets,
        test_sources=unseen_datasets,
        seed=seed,
    )
    return execute_single_configuration(
        experiment_id="protocol_d_cross_dataset",
        splits=splits,
        config=config,
        base_output_dir=out,
        evaluate_degraded=True,
    )


# ==============================================================================
# 5. Command-Line Interface
# ==============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="DeepfakeGuard-X",
        description="Research-Grade Cross-Generator Deepfake Detection (SFR-Net Framework)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to centralized YAML configuration file.",
    )

    subparsers = parser.add_subparsers(dest="command", help="Execution mode")

    # 1. train subcommand
    train_p = subparsers.add_parser("train", help="Train SFR-Net or baseline model on dataset manifest")
    train_p.add_argument("--metadata", type=str, required=True, help="Path to CSV/JSON/Parquet manifest")
    train_p.add_argument("--variant", type=str, default=None, choices=list(SUPPORTED_MODEL_VARIANTS))
    train_p.add_argument("--backbone", type=str, default=None, help="Override spatial backbone")
    train_p.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    train_p.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    train_p.add_argument("--resume", type=str, default=None, help="Resume training from checkpoint")
    train_p.add_argument(
        "--calibrate",
        action="store_true",
        help="Run post-hoc temperature scaling calibration on the validation split after training",
    )
    train_p.add_argument("--output-dir", type=str, default=None, help="Override output directory")

    # 2. evaluate subcommand
    eval_p = subparsers.add_parser("evaluate", help="Evaluate checkpoint on dataset manifest")
    eval_p.add_argument("--metadata", type=str, required=True, help="Path to test CSV/JSON manifest")
    eval_p.add_argument("--checkpoint", type=str, required=True, help="Path to saved model checkpoint")
    eval_p.add_argument("--threshold", type=float, default=None, help="Override classification threshold")
    eval_p.add_argument("--output-dir", type=str, default=None, help="Override evaluation output directory")
    eval_p.add_argument(
        "--robustness",
        action="store_true",
        help="Run all 6 robustness evaluation sweeps (JPEG, Blur, Noise, Resolution, Color, Combined)",
    )

    # 3. predict subcommand
    pred_p = subparsers.add_parser("predict", help="Run inference on an image or video file")
    pred_p.add_argument("--input", type=str, required=True, help="Path to input image or video")
    pred_p.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    pred_p.add_argument("--output-dir", type=str, default="outputs/predictions", help="Output directory")
    pred_p.add_argument(
        "--face-detector",
        type=str,
        default=None,
        choices=["haar", "dnn", "none"],
        help="Override face detection method",
    )
    pred_p.add_argument("--threshold", type=float, default=None, help="Override classification threshold")
    pred_p.add_argument(
        "--no-abstention",
        action="store_true",
        help="Disable uncertainty abstention and always output binary REAL/FAKE verdict",
    )

    # 4. ablation subcommand
    abl_p = subparsers.add_parser("ablation", help="Run the 10-way SFR-Net ablation study suite")
    abl_p.add_argument("--metadata", type=str, required=True, help="Path to dataset manifest")
    abl_p.add_argument("--output-dir", type=str, default="experiments/ablations")

    # 5. baselines subcommand
    base_p = subparsers.add_parser("baselines", help="Run Baselines A, B, C, D vs. SFR-Net comparison")
    base_p.add_argument("--metadata", type=str, required=True, help="Path to dataset manifest")
    base_p.add_argument("--output-dir", type=str, default="experiments/baselines_comparison")

    # 6. experiment subcommand
    exp_p = subparsers.add_parser("experiment", help="Run research experiments (1-8)")
    exp_p.add_argument(
        "--id",
        type=int,
        choices=[1, 2, 3, 4, 5, 6, 7, 8],
        required=True,
    )
    exp_p.add_argument("--metadata", type=str, required=True, help="Path to dataset manifest CSV/JSON")
    exp_p.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for eval experiments")
    exp_p.add_argument("--train-generators", nargs="+", default=[])
    exp_p.add_argument("--unseen-generators", nargs="+", default=[])

    # 7. protocol subcommand (Protocols A, B, C, D, E)
    proto_p = subparsers.add_parser("protocol", help="Run Cross-Generator Generalization Protocols A-E")
    proto_p.add_argument(
        "--name",
        type=str,
        choices=["A", "B", "C", "D", "E"],
        required=True,
        help="Protocol identifier: A (In-Domain), B (LOGO), C (Selected-to-Unseen), D (Cross-Dataset), E (Cross-Gen + Degradation)",
    )
    proto_p.add_argument("--metadata", type=str, required=True, help="Path to dataset manifest CSV/JSON")
    proto_p.add_argument("--train-generators", nargs="+", default=[])
    proto_p.add_argument("--unseen-generators", nargs="+", default=[])
    proto_p.add_argument("--train-datasets", nargs="+", default=[])
    proto_p.add_argument("--unseen-datasets", nargs="+", default=[])
    proto_p.add_argument("--output-dir", type=str, default=None)

    # 8. reproduce subcommand
    repro_p = subparsers.add_parser(
        "reproduce", help="Reproduce a saved experiment from its experiment_manifest.json"
    )
    repro_p.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to saved experiment_manifest.json",
    )
    repro_p.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Optional override path to dataset manifest CSV/JSON",
    )
    repro_p.add_argument("--output-dir", type=str, default=None, help="Optional output directory")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    config = load_config(args.config)

    if args.command == "train":
        config["dataset"]["metadata_path"] = args.metadata
        if args.variant:
            config["model"]["variant"] = args.variant
        if args.backbone:
            config["model"]["backbone"] = args.backbone
        if args.epochs is not None:
            config["training"]["epochs"] = args.epochs
        if args.batch_size is not None:
            config["training"]["batch_size"] = args.batch_size
        if args.calibrate:
            config.setdefault("evaluation", {})["calibrate_temperature"] = True

        out_dir = args.output_dir or config["project"]["output_dir"]
        adapter = MetadataDatasetAdapter.from_config(config)
        df = adapter.load_metadata(validate_files_exist=True)
        summary = run_experiment_1_baseline(
            df,
            config,
            output_dir=out_dir,
            resume_from=args.resume,
        )
        logger.info(
            "Training and baseline evaluation complete: %s",
            json.dumps(_sanitize_json(summary), indent=2, allow_nan=False),
        )
        return 0

    if args.command == "evaluate":
        config["dataset"]["metadata_path"] = args.metadata
        adapter = MetadataDatasetAdapter.from_config(config)
        df = adapter.load_metadata(validate_files_exist=True)
        device = resolve_device(config.get("project", {}).get("device", "auto"))
        model, _ = load_checkpoint(args.checkpoint, device=device)

        prep = ImagePreprocessor.from_config(config)
        ds = DeepfakeDataset(df, preprocessor=prep, is_training=False)
        loader = DataLoader(ds, batch_size=int(config["training"]["batch_size"]), shuffle=False)
        eval_cfg = config.get("evaluation", {})
        threshold = (
            float(args.threshold)
            if args.threshold is not None
            else float(eval_cfg.get("classification_threshold", 0.5))
        )
        target_fprs = tuple(float(x) for x in eval_cfg.get("tpr_at_fpr_targets", (0.01, 0.05, 0.10)))
        n_bins = int(eval_cfg.get("calibration_bins", 10))

        report, preds_df = evaluate_model(
            model,
            loader,
            device=device,
            threshold=threshold,
            target_fprs=target_fprs,
            n_bins=n_bins,
        )
        out_dir = Path(args.output_dir) if args.output_dir else (Path(config["project"]["output_dir"]) / "evaluation")
        out_dir.mkdir(parents=True, exist_ok=True)
        preds_df.to_csv(out_dir / "predictions.csv", index=False)

        metrics_dict = _sanitize_json(report.to_dict())
        with (out_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=2, allow_nan=False)

        plt.close(plot_confusion_matrix(report.confusion_matrix, output_path=out_dir / "confusion_matrix.png"))
        plt.close(plot_roc_and_pr_curves(report, output_path=out_dir / "roc_pr_curves.png"))
        plt.close(plot_reliability_diagram(report, output_path=out_dir / "reliability_diagram.png"))
        logger.info("Evaluation Metrics: %s", json.dumps(metrics_dict, indent=2, allow_nan=False))

        if args.robustness:
            rob_results = evaluate_robustness_suite(model, df, config, device=device)
            for name, rdf in rob_results.items():
                rdf.to_csv(out_dir / f"robustness_{name}.csv", index=False)
            plt.close(plot_robustness_curves(rob_results, output_path=out_dir / "robustness_curves.png"))
        return 0

    if args.command == "predict":
        inp = Path(args.input)
        if not inp.is_file():
            raise FileNotFoundError(f"Input file not found: {inp}")

        if args.face_detector is not None:
            config["preprocessing"]["face_detector"]["method"] = args.face_detector

        engine = DeepfakeInferenceEngine(
            config=config,
            checkpoint_path=args.checkpoint,
            strict_checkpoint=bool(args.checkpoint),
        )
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        allow_abstention = False if args.no_abstention else None

        if inp.suffix.lower() in DeepfakeDataset.VIDEO_EXTENSIONS:
            vid_res = engine.predict_video(
                inp,
                threshold=args.threshold,
                allow_abstention=allow_abstention,
            )
            summary_payload = _sanitize_json(
                {
                    "input_path": str(inp),
                    "media_type": "video",
                    "prediction_label": vid_res.prediction_label,
                    "raw_binary_label": vid_res.raw_binary_label,
                    "fake_probability": vid_res.fake_probability,
                    "real_probability": vid_res.real_probability,
                    "confidence_score": vid_res.confidence_score,
                    "predictive_entropy": vid_res.predictive_entropy,
                    "is_uncertain": vid_res.is_uncertain,
                    "threshold": vid_res.threshold,
                    "aggregation_strategy": vid_res.aggregation_strategy,
                    "frames_with_faces": vid_res.frames_with_faces,
                    "total_sampled_frames": vid_res.total_sampled_frames,
                    "processing_time_sec": vid_res.processing_time_sec,
                    "is_checkpoint_loaded": vid_res.is_checkpoint_loaded,
                }
            )
            with (out_dir / f"{inp.stem}_video_prediction.json").open("w", encoding="utf-8") as f:
                json.dump(summary_payload, f, indent=2, allow_nan=False)

            logger.info(
                "Video Prediction: %s (Raw=%s) | P(Fake)=%.4f | Confidence=%.4f | Entropy=%.4f | "
                "Uncertain=%s | Frames=%d/%d | Time=%.2fs",
                vid_res.prediction_label,
                vid_res.raw_binary_label,
                vid_res.fake_probability,
                vid_res.confidence_score,
                vid_res.predictive_entropy,
                vid_res.is_uncertain,
                vid_res.frames_with_faces,
                vid_res.total_sampled_frames,
                vid_res.processing_time_sec,
            )
        else:
            img_res = engine.predict_image(
                inp,
                generate_gradcam=True,
                generate_frequency_map=True,
                threshold=args.threshold,
                allow_abstention=allow_abstention,
            )
            explanation_path: Optional[Path] = None
            if img_res.gradcam_heatmap is not None and img_res.gradcam_overlay_rgb is not None:
                explanation_path = out_dir / f"{inp.stem}_explanation.png"
                engine.explainer.save_explanation(
                    img_res.face_crop_rgb,
                    img_res.gradcam_heatmap,
                    img_res.gradcam_overlay_rgb,
                    explanation_path,
                    frequency_rgb=img_res.frequency_viz_rgb,
                )
            summary_payload = _sanitize_json(
                {
                    "input_path": str(inp),
                    "media_type": "image",
                    "prediction_label": img_res.prediction_label,
                    "raw_binary_label": img_res.raw_binary_label,
                    "fake_probability": img_res.fake_probability,
                    "real_probability": img_res.real_probability,
                    "confidence_score": img_res.confidence_score,
                    "predictive_entropy": img_res.predictive_entropy,
                    "is_uncertain": img_res.is_uncertain,
                    "threshold": img_res.threshold,
                    "face_detected": img_res.face_detected,
                    "face_bbox": list(img_res.face_bbox) if img_res.face_bbox is not None else None,
                    "frequency_band_stats": img_res.frequency_band_stats,
                    "fusion_weights": list(img_res.fusion_weights) if img_res.fusion_weights is not None else None,
                    "explanation_path": str(explanation_path) if explanation_path is not None else None,
                    "is_checkpoint_loaded": img_res.is_checkpoint_loaded,
                }
            )
            with (out_dir / f"{inp.stem}_prediction.json").open("w", encoding="utf-8") as f:
                json.dump(summary_payload, f, indent=2, allow_nan=False)

            logger.info(
                "Image Prediction: %s (Raw=%s) | P(Fake)=%.4f | Confidence=%.4f | Entropy=%.4f | Uncertain=%s",
                img_res.prediction_label,
                img_res.raw_binary_label,
                img_res.fake_probability,
                img_res.confidence_score,
                img_res.predictive_entropy,
                img_res.is_uncertain,
            )
        return 0

    if args.command == "ablation":
        config["dataset"]["metadata_path"] = args.metadata
        adapter = MetadataDatasetAdapter.from_config(config)
        df = adapter.load_metadata(validate_files_exist=True)
        run_ablation_suite(df, config, output_dir=args.output_dir)
        return 0

    if args.command == "baselines":
        config["dataset"]["metadata_path"] = args.metadata
        adapter = MetadataDatasetAdapter.from_config(config)
        df = adapter.load_metadata(validate_files_exist=True)
        run_baseline_comparison(df, config, output_dir=args.output_dir)
        return 0

    if args.command == "experiment":
        config["dataset"]["metadata_path"] = args.metadata
        adapter = MetadataDatasetAdapter.from_config(config)
        df = adapter.load_metadata(
            validate_files_exist=True,
            require_generator=(args.id == 5),
        )
        device = resolve_device(config.get("project", {}).get("device", "auto"))

        if args.id == 1:
            run_experiment_1_baseline(df, config)
        elif args.id in (2, 3, 4):
            if not args.checkpoint:
                raise ValueError(f"Experiment {args.id} requires --checkpoint")
            model, _ = load_checkpoint(args.checkpoint, device=device)
            if args.id == 2:
                run_experiment_2_jpeg_robustness(model, df, config)
            elif args.id == 3:
                run_experiment_3_blur_and_noise(model, df, config)
            elif args.id == 4:
                run_experiment_4_resolution_degradation(model, df, config)
        elif args.id == 5:
            if not args.train_generators or not args.unseen_generators:
                raise ValueError(
                    "Experiment 5 requires --train-generators and --unseen-generators"
                )
            run_experiment_5_cross_generator(
                df, args.train_generators, args.unseen_generators, config
            )
        elif args.id == 6:
            run_experiment_6_backbone_comparison(df, config)
        elif args.id == 7:
            if not args.checkpoint:
                raise ValueError("Experiment 7 requires --checkpoint")
            model, _ = load_checkpoint(args.checkpoint, device=device)
            prep = ImagePreprocessor.from_config(config)
            batch_size = int(config["training"]["batch_size"])
            threshold = float(config["evaluation"]["classification_threshold"])
            loader = DataLoader(DeepfakeDataset(df, preprocessor=prep, is_training=False), batch_size=batch_size)
            preds_df = run_inference_on_dataloader(model, loader, device=device)
            run_experiment_7_image_vs_video(preds_df, threshold=threshold)
        elif args.id == 8:
            engine = DeepfakeInferenceEngine(
                config=config,
                checkpoint_path=args.checkpoint,
                strict_checkpoint=bool(args.checkpoint),
            )
            run_experiment_8_explainability(engine, df["filepath"].tolist()[:20])
        return 0

    if args.command == "protocol":
        config["dataset"]["metadata_path"] = args.metadata
        adapter = MetadataDatasetAdapter.from_config(config)
        df = adapter.load_metadata(
            validate_files_exist=True,
            require_generator=(args.name in ("B", "C", "E")),
            require_dataset_source=(args.name == "D"),
        )
        if args.name == "A":
            run_experiment_1_baseline(
                df, config, output_dir=args.output_dir or "experiments/protocol_a_indomain"
            )
        elif args.name == "B":
            run_protocol_b_logo(
                df, config, output_dir=args.output_dir or "experiments/protocol_b_logo"
            )
        elif args.name in ("C", "E"):
            if not args.train_generators or not args.unseen_generators:
                raise ValueError(
                    f"Protocol {args.name} requires --train-generators and --unseen-generators"
                )
            run_experiment_5_cross_generator(
                df,
                args.train_generators,
                args.unseen_generators,
                config,
                output_dir=args.output_dir or f"experiments/protocol_{args.name.lower()}",
                evaluate_under_degradation=(args.name == "E"),
            )
        elif args.name == "D":
            if not args.train_datasets or not args.unseen_datasets:
                raise ValueError(
                    "Protocol D requires --train-datasets and --unseen-datasets"
                )
            run_protocol_d_cross_dataset(
                df,
                args.train_datasets,
                args.unseen_datasets,
                config,
                output_dir=args.output_dir or "experiments/protocol_d_cross_dataset",
            )
        return 0

    if args.command == "reproduce":
        exp_mgr = ExperimentManager(base_dir=args.output_dir or "experiments")
        df_override = None
        if args.metadata:
            config["dataset"]["metadata_path"] = args.metadata
            adapter = MetadataDatasetAdapter.from_config(config)
            df_override = adapter.load_metadata(validate_files_exist=True)
        metrics = exp_mgr.reproduce_experiment(
            args.manifest, metadata_df=df_override, output_dir=args.output_dir
        )
        logger.info(
            "Reproduced experiment metrics: %s",
            json.dumps(_sanitize_json(metrics), indent=2, allow_nan=False),
        )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())


