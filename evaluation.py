"""
DeepfakeGuard-X: Research-Grade Evaluation, Calibration, Robustness, and Generalization Framework.

Positive Class Convention:
    - Class 1 (Positive): Manipulated / Deepfake ('Fake')
    - Class 0 (Negative): Authentic / Unmanipulated ('Real')

Biometric & Security Error Rate Definitions:
    - Sensitivity / Recall (TPR): TP / (TP + FN) — fraction of fakes detected.
    - Specificity (TNR): TN / (TN + FP) — fraction of real samples accepted.
    - False Acceptance Rate (FAR): FN / (TP + FN) == FNR — proportion of fake samples
      falsely accepted as authentic/real.
    - False Rejection Rate (FRR): FP / (TN + FP) == FPR — proportion of real samples
      falsely rejected/flagged as fake.
    - Equal Error Rate (EER): Error rate at threshold theta* where FAR(theta*) == FRR(theta*).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from dataset import (
    DeepfakeDataset,
    apply_color_transformation,
    apply_combined_degradation,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_resolution_degradation,
)
from model import ModelOutput
from preprocessing import ImagePreprocessor

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    """Comprehensive container for classification, biometric, and calibration metrics."""

    accuracy: float
    precision: float
    recall: float                     # Sensitivity (TPR)
    sensitivity: float                # Alias for Recall (TPR)
    specificity: float                # TNR = TN / (TN + FP)
    f1_score: float
    roc_auc: float
    pr_auc: float
    false_positive_rate: float        # FPR = FP / (FP + TN)
    false_negative_rate: float        # FNR = FN / (FN + TP)
    false_acceptance_rate: float      # FAR = FNR (fake accepted as real)
    false_rejection_rate: float       # FRR = FPR (real rejected as fake)
    equal_error_rate: float           # EER where FAR == FRR
    eer_threshold: float              # Threshold achieving EER
    tpr_at_fpr: Dict[str, float]      # e.g. {'tpr@fpr=0.01': ..., 'tpr@fpr=0.05': ..., 'tpr@fpr=0.10': ...}
    expected_calibration_error: float # ECE (10 bins)
    brier_score: float                # Mean squared probability error
    mean_predictive_entropy: float    # Normalized Shannon entropy in [0, 1]
    confusion_matrix: np.ndarray      # 2x2 array [[TN, FP], [FN, TP]]
    threshold: float = 0.5
    num_samples: int = 0
    num_real: int = 0
    num_fake: int = 0
    precision_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    recall_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    fpr_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    tpr_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    bin_confidences: np.ndarray = field(default_factory=lambda: np.array([]))
    bin_accuracies: np.ndarray = field(default_factory=lambda: np.array([]))
    bin_counts: np.ndarray = field(default_factory=lambda: np.array([]))

    def to_dict(self) -> Dict[str, Any]:
        """Return scalar metrics as a serializable dictionary."""
        tn, fp, fn, tp = self.confusion_matrix.ravel()
        out: Dict[str, Any] = {
            "accuracy": round(float(self.accuracy), 4),
            "precision": round(float(self.precision), 4),
            "recall": round(float(self.recall), 4),
            "sensitivity": round(float(self.sensitivity), 4),
            "specificity": round(float(self.specificity), 4),
            "f1_score": round(float(self.f1_score), 4),
            "roc_auc": round(float(self.roc_auc), 4) if not np.isnan(self.roc_auc) else float("nan"),
            "pr_auc": round(float(self.pr_auc), 4) if not np.isnan(self.pr_auc) else float("nan"),
            "false_positive_rate": round(float(self.false_positive_rate), 4),
            "false_negative_rate": round(float(self.false_negative_rate), 4),
            "false_acceptance_rate": round(float(self.false_acceptance_rate), 4),
            "false_rejection_rate": round(float(self.false_rejection_rate), 4),
            "equal_error_rate": (
                round(float(self.equal_error_rate), 4)
                if not np.isnan(self.equal_error_rate)
                else float("nan")
            ),
            "eer_threshold": round(float(self.eer_threshold), 4),
            "expected_calibration_error": round(float(self.expected_calibration_error), 4),
            "brier_score": round(float(self.brier_score), 4),
            "mean_predictive_entropy": round(float(self.mean_predictive_entropy), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "threshold": float(self.threshold),
            "num_samples": int(self.num_samples),
            "num_real": int(self.num_real),
            "num_fake": int(self.num_fake),
        }
        for k, v in self.tpr_at_fpr.items():
            out[k] = round(float(v), 4) if not np.isnan(v) else float("nan")
        return out


# ==============================================================================
# Calibration, EER, and TPR@FPR Helper Functions
# ==============================================================================


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Expected Calibration Error (ECE) and reliability diagram bin statistics.

    Returns:
        Tuple of (ece, bin_confidences, bin_accuracies, bin_counts).
    """
    if int(n_bins) < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    n_bins = int(n_bins)

    targets = np.asarray(y_true, dtype=int).ravel()
    raw_probs = np.asarray(y_prob, dtype=float).ravel()
    if not np.isfinite(raw_probs).all():
        raise ValueError("y_prob contains non-finite (NaN/Inf) values.")
    probs = np.clip(raw_probs, 0.0, 1.0)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf = np.zeros(n_bins, dtype=float)
    bin_acc = np.zeros(n_bins, dtype=float)
    bin_cnt = np.zeros(n_bins, dtype=int)

    ece = 0.0
    n_total = max(1, len(targets))

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (probs >= low) & (probs <= high)
        else:
            in_bin = (probs > low) & (probs <= high)

        cnt = int(np.sum(in_bin))
        bin_cnt[i] = cnt
        if cnt > 0:
            # Binary positive-class calibration: mean P(Fake) vs empirical fraction of positives
            bin_conf[i] = float(np.mean(probs[in_bin]))
            bin_acc[i] = float(np.mean(targets[in_bin]))
            ece += (cnt / n_total) * abs(bin_acc[i] - bin_conf[i])

    return float(ece), bin_conf, bin_acc, bin_cnt


def compute_eer_and_tpr_at_fpr(
    fpr_curve: np.ndarray,
    tpr_curve: np.ndarray,
    thresholds: np.ndarray,
    target_fprs: Sequence[float] = (0.01, 0.05, 0.10),
) -> Tuple[float, float, Dict[str, float]]:
    """
    Compute Equal Error Rate (EER) where FAR (FNR = 1 - TPR) equals FRR (FPR),
    along with TPR interpolated at fixed FPR targets (e.g., 1%, 5%, 10%).
    """
    if fpr_curve.size == 0 or tpr_curve.size == 0:
        empty_tpr = {f"tpr@fpr={fpr:.2f}": float("nan") for fpr in target_fprs}
        return float("nan"), 0.5, empty_tpr

    fnr_curve = 1.0 - tpr_curve
    diff = np.abs(fpr_curve - fnr_curve)
    eer_idx = int(np.argmin(diff))
    eer = float((fpr_curve[eer_idx] + fnr_curve[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx]) if eer_idx < len(thresholds) else 0.5
    if not np.isfinite(eer_thresh):
        eer_thresh = 0.5

    tpr_at_fpr: Dict[str, float] = {}
    for target in target_fprs:
        val = float(np.interp(float(target), fpr_curve, tpr_curve))
        tpr_at_fpr[f"tpr@fpr={target:.2f}"] = val

    return eer, eer_thresh, tpr_at_fpr


def compute_array_predictive_entropy(y_prob: np.ndarray) -> np.ndarray:
    """Compute normalized binary Shannon entropy in [0, 1] from scalar probabilities P(Fake)."""
    p1 = np.clip(np.asarray(y_prob, dtype=float).ravel(), 1e-7, 1.0 - 1e-7)
    p0 = 1.0 - p1
    ent = -(p0 * np.log(p0) + p1 * np.log(p1)) / math.log(2.0)
    return np.clip(ent, 0.0, 1.0)


def compute_classification_metrics(
    y_true: Union[Sequence[int], np.ndarray],
    y_prob: Union[Sequence[float], np.ndarray],
    threshold: float = 0.5,
    n_bins: int = 10,
    target_fprs: Sequence[float] = (0.01, 0.05, 0.10),
) -> EvaluationReport:
    """
    Compute full binary classification, biometric security (FAR, FRR, EER, TPR@FPR),
    and probability calibration (ECE, Brier Score, Entropy) metrics.
    """
    targets = np.asarray(y_true, dtype=int).ravel()
    raw_probs = np.asarray(y_prob, dtype=float).ravel()

    if targets.size == 0 or raw_probs.size == 0:
        raise ValueError("Cannot compute evaluation metrics on empty prediction arrays.")
    if targets.shape != raw_probs.shape:
        raise ValueError(f"Shape mismatch between y_true {targets.shape} and y_prob {raw_probs.shape}")
    if not np.isfinite(raw_probs).all():
        raise ValueError("Cannot compute evaluation metrics: y_prob contains NaN or Inf values.")
    if not set(np.unique(targets)).issubset({0, 1}):
        raise ValueError(f"Binary targets must be in {{0, 1}}, got {set(np.unique(targets))}")

    probs = np.clip(raw_probs, 0.0, 1.0)
    preds = (probs >= threshold).astype(int)

    acc = float(accuracy_score(targets, preds))
    prec = float(precision_score(targets, preds, zero_division=0))
    rec = float(recall_score(targets, preds, zero_division=0))
    f1 = float(f1_score(targets, preds, zero_division=0))

    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sensitivity = rec

    # Biometric definitions:
    # FAR (Fake accepted as Real) = FNR
    # FRR (Real rejected as Fake) = FPR
    far = fnr
    frr = fpr

    ece, bin_conf, bin_acc, bin_cnt = compute_expected_calibration_error(
        targets, probs, n_bins=n_bins
    )
    brier = float(brier_score_loss(targets, probs))
    entropies = compute_array_predictive_entropy(probs)
    mean_entropy = float(np.mean(entropies))

    unique_classes = np.unique(targets)
    if len(unique_classes) == 2:
        roc_auc_val = float(roc_auc_score(targets, probs))
        fpr_arr, tpr_arr, roc_thresholds = roc_curve(targets, probs)
        prec_arr, rec_arr, _ = precision_recall_curve(targets, probs)
        pr_auc_val = float(auc(rec_arr, prec_arr))
        eer, eer_thresh, tpr_at_fpr = compute_eer_and_tpr_at_fpr(
            fpr_arr, tpr_arr, roc_thresholds, target_fprs=target_fprs
        )
    else:
        roc_auc_val = float("nan")
        pr_auc_val = float("nan")
        fpr_arr = np.array([])
        tpr_arr = np.array([])
        prec_arr = np.array([])
        rec_arr = np.array([])
        eer = float("nan")
        eer_thresh = float(threshold)
        tpr_at_fpr = {f"tpr@fpr={t:.2f}": float("nan") for t in target_fprs}

    return EvaluationReport(
        accuracy=acc,
        precision=prec,
        recall=rec,
        sensitivity=sensitivity,
        specificity=specificity,
        f1_score=f1,
        roc_auc=roc_auc_val,
        pr_auc=pr_auc_val,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        false_acceptance_rate=far,
        false_rejection_rate=frr,
        equal_error_rate=eer,
        eer_threshold=eer_thresh,
        tpr_at_fpr=tpr_at_fpr,
        expected_calibration_error=ece,
        brier_score=brier,
        mean_predictive_entropy=mean_entropy,
        confusion_matrix=cm,
        threshold=float(threshold),
        num_samples=int(targets.size),
        num_real=int(np.sum(targets == 0)),
        num_fake=int(np.sum(targets == 1)),
        precision_curve=prec_arr,
        recall_curve=rec_arr,
        fpr_curve=fpr_arr,
        tpr_curve=tpr_arr,
        bin_confidences=bin_conf,
        bin_accuracies=bin_acc,
        bin_counts=bin_cnt,
    )


@torch.no_grad()
def run_inference_on_dataloader(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: Union[str, torch.device] = "cpu",
) -> pd.DataFrame:
    """
    Run model inference over a DataLoader and return a DataFrame of sample-level predictions.
    """
    model.eval()
    model.to(device)

    records: List[Dict[str, Any]] = []
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].detach().cpu().numpy().ravel()
        generators = batch.get("generator", ["unspecified"] * len(labels))
        video_ids = batch.get("video_id", ["unknown"] * len(labels))
        subject_ids = batch.get("subject_id", video_ids)
        dataset_sources = batch.get("dataset_source", ["default_source"] * len(labels))
        filepaths = batch.get("filepath", [""] * len(labels))

        out = model(images, return_dict=True) if hasattr(model, "predict_proba") else model(images)
        if isinstance(out, ModelOutput):
            probs = out.probabilities.detach().cpu().numpy().ravel()
            entropies = (
                out.predictive_entropy.detach().cpu().numpy().ravel()
                if out.predictive_entropy is not None
                else compute_array_predictive_entropy(probs)
            )
        else:
            probs = torch.sigmoid(out).detach().cpu().numpy().ravel()
            entropies = compute_array_predictive_entropy(probs)

        for fp, vid, sid, gen, dsrc, yt, yp, ent in zip(
            filepaths, video_ids, subject_ids, generators, dataset_sources, labels, probs, entropies
        ):
            records.append(
                {
                    "filepath": str(fp),
                    "video_id": str(vid),
                    "subject_id": str(sid),
                    "generator": str(gen),
                    "dataset_source": str(dsrc),
                    "y_true": int(round(float(yt))),
                    "y_prob": float(yp),
                    "entropy": float(ent),
                }
            )

    return pd.DataFrame(records)


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: Union[str, torch.device] = "cpu",
    threshold: float = 0.5,
    n_bins: int = 10,
    target_fprs: Sequence[float] = (0.01, 0.05, 0.10),
) -> Tuple[EvaluationReport, pd.DataFrame]:
    """Evaluate a trained model on a DataLoader and return (EvaluationReport, predictions_df)."""
    preds_df = run_inference_on_dataloader(model, dataloader, device=device)
    report = compute_classification_metrics(
        y_true=preds_df["y_true"].values,
        y_prob=preds_df["y_prob"].values,
        threshold=threshold,
        n_bins=n_bins,
        target_fprs=target_fprs,
    )
    return report, preds_df


# ==============================================================================
# Robustness Evaluation Suite (JPEG, Blur, Noise, Resolution, Color, Combined)
# ==============================================================================


def evaluate_degradation_sweep(
    model: torch.nn.Module,
    metadata_df: pd.DataFrame,
    degradation_name: str,
    param_name: str,
    param_values: Sequence[Union[int, float]],
    degradation_builder: Callable[[Union[int, float]], Callable[[np.ndarray], np.ndarray]],
    preprocessor: Optional[ImagePreprocessor] = None,
    batch_size: int = 16,
    device: Union[str, torch.device] = "cpu",
    threshold: float = 0.5,
    detect_face: bool = True,
    n_bins: int = 10,
    target_fprs: Sequence[float] = (0.01, 0.05, 0.10),
) -> pd.DataFrame:
    """Evaluate model performance across a sequence of controlled perturbation severities."""
    prep = preprocessor or ImagePreprocessor()
    rows: List[Dict[str, Any]] = []

    for val in param_values:
        deg_fn = degradation_builder(val)
        ds = DeepfakeDataset(
            metadata_df=metadata_df,
            preprocessor=prep,
            augmenter=None,
            is_training=False,
            detect_face=detect_face,
            degradation_fn=deg_fn,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        report, _ = evaluate_model(
            model,
            loader,
            device=device,
            threshold=threshold,
            n_bins=n_bins,
            target_fprs=target_fprs,
        )

        row = {
            "degradation": degradation_name,
            "parameter": param_name,
            "level": float(val),
            **report.to_dict(),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def _build_seeded_noise_fn(std: float, seed: int = 42) -> Callable[[np.ndarray], np.ndarray]:
    """Return a deterministic yet per-image independent Gaussian noise callable."""
    rng = np.random.default_rng(seed)

    def _apply(img: np.ndarray) -> np.ndarray:
        return apply_gaussian_noise(img, std=float(std), rng=rng)

    return _apply


def evaluate_robustness_suite(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    config: Dict[str, Any],
    device: Union[str, torch.device] = "cpu",
    detect_face: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run the complete 6-condition robustness benchmark:
    1. JPEG Compression
    2. Gaussian Blur
    3. Gaussian Noise
    4. Resolution Reduction
    5. Color Transformations
    6. Combined Multi-Degradation Tiers
    """
    eval_cfg = config.get("evaluation", {})
    rob_cfg = eval_cfg.get("robustness", {})
    threshold = float(eval_cfg.get("classification_threshold", 0.5))
    n_bins = int(eval_cfg.get("calibration_bins", 10))
    target_fprs = tuple(float(x) for x in eval_cfg.get("tpr_at_fpr_targets", [0.01, 0.05, 0.10]))
    seed = int(config.get("project", {}).get("seed", 42))
    batch_size = int(config.get("training", {}).get("batch_size", 16))
    preprocessor = ImagePreprocessor.from_config(config)

    jpeg_levels = rob_cfg.get("jpeg_qualities", [100, 85, 70, 50, 30, 15])
    blur_levels = rob_cfg.get("blur_sigmas", [0.0, 0.5, 1.0, 2.0, 3.0])
    noise_levels = rob_cfg.get("noise_stds", [0.0, 0.01, 0.03, 0.05, 0.08])
    res_levels = rob_cfg.get("resolution_scales", [1.0, 0.75, 0.5, 0.35, 0.25])
    color_levels = rob_cfg.get("color_shifts", [0.0, 0.1, 0.2, 0.3, 0.4])
    combined_tiers = rob_cfg.get("combined_tiers", [0, 1, 2, 3, 4])

    common_sweep_kwargs = {
        "preprocessor": preprocessor,
        "batch_size": batch_size,
        "device": device,
        "threshold": threshold,
        "detect_face": detect_face,
        "n_bins": n_bins,
        "target_fprs": target_fprs,
    }

    results: Dict[str, pd.DataFrame] = {}

    results["jpeg_compression"] = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="JPEG Compression",
        param_name="quality",
        param_values=jpeg_levels,
        degradation_builder=lambda q: (lambda img: apply_jpeg_compression(img, quality=int(q))),
        **common_sweep_kwargs,
    )

    results["gaussian_blur"] = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Gaussian Blur",
        param_name="sigma",
        param_values=blur_levels,
        degradation_builder=lambda s: (lambda img: apply_gaussian_blur(img, sigma=float(s))),
        **common_sweep_kwargs,
    )

    results["gaussian_noise"] = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Gaussian Noise",
        param_name="std",
        param_values=noise_levels,
        degradation_builder=lambda st: _build_seeded_noise_fn(float(st), seed=seed),
        **common_sweep_kwargs,
    )

    results["resolution_reduction"] = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Resolution Reduction",
        param_name="scale",
        param_values=res_levels,
        degradation_builder=lambda sc: (lambda img: apply_resolution_degradation(img, scale=float(sc))),
        **common_sweep_kwargs,
    )

    results["color_transformation"] = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Color Transformation",
        param_name="shift",
        param_values=color_levels,
        degradation_builder=lambda c: (lambda img: apply_color_transformation(img, shift_strength=float(c))),
        **common_sweep_kwargs,
    )

    results["combined_degradation"] = evaluate_degradation_sweep(
        model=model,
        metadata_df=test_df,
        degradation_name="Combined Degradation",
        param_name="tier",
        param_values=combined_tiers,
        degradation_builder=lambda t: (lambda img: apply_combined_degradation(img, tier=int(t))),
        **common_sweep_kwargs,
    )

    return results


# ==============================================================================
# Cross-Generator & Cross-Dataset Generalization Evaluation
# ==============================================================================


def evaluate_cross_generator_generalization(
    predictions_df: pd.DataFrame,
    in_domain_generators: Sequence[str],
    unseen_generators: Sequence[str],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Analyze cross-generator generalization from a sample-level predictions DataFrame.

    Computes:
      1. `generator_table`: Per-generator metrics paired against real samples.
      2. `in_domain_metrics`: Aggregate performance on seen manipulation generators.
      3. `unseen_metrics`: Aggregate performance on unseen manipulation generators.
      4. `macro_generator_metrics`: Unweighted macro-average across manipulation generators.
      5. `generalization_gap`: In-Domain minus Unseen-Generator metrics.
    """
    required = {"y_true", "y_prob", "generator"}
    if not required.issubset(predictions_df.columns):
        raise ValueError(f"predictions_df must contain columns {required}")

    real_df = predictions_df[predictions_df["y_true"] == 0]
    fake_df = predictions_df[predictions_df["y_true"] == 1]

    in_set = set(in_domain_generators)
    unseen_set = set(unseen_generators)

    generator_rows: List[Dict[str, Any]] = []
    all_fake_generators = sorted(fake_df["generator"].unique())

    for gen_name in all_fake_generators:
        gen_fake_df = fake_df[fake_df["generator"] == gen_name]
        domain_tag = (
            "in_domain"
            if gen_name in in_set
            else ("unseen" if gen_name in unseen_set else "unspecified")
        )

        paired_df = (
            pd.concat([real_df, gen_fake_df], ignore_index=True)
            if not real_df.empty
            else gen_fake_df
        )
        rep = compute_classification_metrics(
            paired_df["y_true"].values, paired_df["y_prob"].values, threshold=threshold
        )
        metrics_dict = rep.to_dict()

        gen_preds = (gen_fake_df["y_prob"].values >= threshold).astype(int)
        detection_rate = float(np.mean(gen_preds == 1)) if len(gen_preds) > 0 else 0.0

        generator_rows.append(
            {
                "generator": gen_name,
                "domain": domain_tag,
                "fake_samples": int(len(gen_fake_df)),
                "detection_rate": round(detection_rate, 4),
                "accuracy": metrics_dict["accuracy"],
                "f1_score": metrics_dict["f1_score"],
                "roc_auc": metrics_dict["roc_auc"],
                "pr_auc": metrics_dict["pr_auc"],
                "equal_error_rate": metrics_dict["equal_error_rate"],
                "false_acceptance_rate": metrics_dict["false_acceptance_rate"],
                "false_negative_rate": metrics_dict["false_negative_rate"],
            }
        )

    generator_table = pd.DataFrame(generator_rows)

    # Macro-averaged metrics across all manipulation generators
    macro_metrics: Dict[str, float] = {}
    if not generator_table.empty:
        for col in ("detection_rate", "accuracy", "f1_score", "roc_auc", "pr_auc", "equal_error_rate"):
            valid_vals = generator_table[col].dropna()
            macro_metrics[f"macro_{col}"] = (
                round(float(valid_vals.mean()), 4) if not valid_vals.empty else float("nan")
            )

    in_domain_subset = pd.concat(
        [real_df, fake_df[fake_df["generator"].isin(in_set)]], ignore_index=True
    )
    unseen_subset = pd.concat(
        [real_df, fake_df[fake_df["generator"].isin(unseen_set)]], ignore_index=True
    )

    in_domain_report = (
        compute_classification_metrics(
            in_domain_subset["y_true"].values,
            in_domain_subset["y_prob"].values,
            threshold=threshold,
        ).to_dict()
        if not in_domain_subset.empty and (in_domain_subset["y_true"] == 1).any()
        else {}
    )

    unseen_report = (
        compute_classification_metrics(
            unseen_subset["y_true"].values,
            unseen_subset["y_prob"].values,
            threshold=threshold,
        ).to_dict()
        if not unseen_subset.empty and (unseen_subset["y_true"] == 1).any()
        else {}
    )

    generalization_gap: Dict[str, float] = {}
    if in_domain_report and unseen_report:
        for key in ("accuracy", "f1_score", "roc_auc", "pr_auc", "recall", "equal_error_rate"):
            in_val = in_domain_report.get(key, float("nan"))
            un_val = unseen_report.get(key, float("nan"))
            if not np.isnan(in_val) and not np.isnan(un_val):
                generalization_gap[f"{key}_gap"] = round(float(in_val - un_val), 4)
            else:
                generalization_gap[f"{key}_gap"] = float("nan")

    return {
        "generator_table": generator_table,
        "macro_generator_metrics": macro_metrics,
        "in_domain_metrics": in_domain_report,
        "unseen_metrics": unseen_report,
        "generalization_gap": generalization_gap,
    }


# ==============================================================================
# Plotting & Reliability Diagram Utilities
# ==============================================================================


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """Plot a 2x2 confusion matrix heatmap for Real vs. Fake classification."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real (0)", "Fake (1)"],
        yticklabels=["Real (0)", "Fake (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig


def plot_roc_and_pr_curves(
    report: EvaluationReport,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot side-by-side ROC and Precision-Recall curves from an EvaluationReport."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    if report.fpr_curve.size > 0 and report.tpr_curve.size > 0:
        axes[0].plot(
            report.fpr_curve,
            report.tpr_curve,
            label=f"ROC-AUC = {report.roc_auc:.4f} (EER = {report.equal_error_rate:.4f})",
            linewidth=2,
        )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    axes[0].set_xlabel("False Positive Rate (FRR)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("Receiver Operating Characteristic (ROC)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    if report.recall_curve.size > 0 and report.precision_curve.size > 0:
        axes[1].plot(
            report.recall_curve,
            report.precision_curve,
            label=f"PR-AUC = {report.pr_auc:.4f}",
            color="darkorange",
            linewidth=2,
        )
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig


def plot_reliability_diagram(
    report: EvaluationReport,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot probability calibration reliability diagram alongside ECE & Brier Score."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")

    mask = report.bin_counts > 0
    if np.any(mask):
        ax.plot(
            report.bin_confidences[mask],
            report.bin_accuracies[mask],
            marker="o",
            linewidth=2,
            color="crimson",
            label=f"Model (ECE={report.expected_calibration_error:.4f}, Brier={report.brier_score:.4f})",
        )
    ax.set_xlabel("Mean Predicted Probability P(Fake)")
    ax.set_ylabel("Empirical Fraction of Positives (Fake)")
    ax.set_title("Reliability Diagram (Confidence Calibration)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig


def plot_robustness_curves(
    robustness_results: Dict[str, pd.DataFrame],
    metric: str = "roc_auc",
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot degradation severity vs. performance metric across all robustness tests."""
    n_plots = len(robustness_results)
    if n_plots == 0:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.set_title("No Robustness Results Available")
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150)
        return fig

    nrows = 2 if n_plots > 3 else 1
    ncols = math.ceil(n_plots / nrows)
    fig, axes_raw = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows))
    axes_list = list(np.atleast_1d(axes_raw).ravel())

    for ax, (_, df) in zip(axes_list, robustness_results.items()):
        if df.empty:
            ax.set_visible(False)
            continue
        y_col = metric if (metric in df.columns and not df[metric].isna().all()) else "accuracy"
        ax.plot(df["level"], df[y_col], marker="o", linewidth=2)
        ax.set_title(df["degradation"].iloc[0])
        ax.set_xlabel(df["parameter"].iloc[0])
        ax.set_ylabel(y_col.upper())
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    for unused_ax in axes_list[n_plots:]:
        unused_ax.set_visible(False)

    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
