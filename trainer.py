"""
DeepfakeGuard-X: Reproducible Training Engine with Consistency Regularization
and Checkpoint Resumption.

Features:
- Deterministic seeding across Python, NumPy, and PyTorch (CPU & CUDA).
- Automatic device resolution and mixed-precision (AMP) acceleration on CUDA.
- Configurable classification losses: 2-Class Cross-Entropy (with class weights),
  Binary Cross-Entropy with Logits, and Binary Focal Loss.
- Dual-view Consistency Regularization (Symmetric KL Divergence or MSE) between
  clean and post-processed/degraded views of the same input.
- AdamW / Adam / SGD optimizers with CosineAnnealingLR, ReduceLROnPlateau, or StepLR.
- Early stopping, best-checkpoint saving, checkpoint resumption, and YAML config snapshots.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from evaluation import compute_classification_metrics
from model import DeepfakeDetector, ModelOutput, save_checkpoint

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Select computation device based on configuration preference and hardware availability."""
    pref = str(device_pref).lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested in config, but no GPU is available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(pref)


class BinaryFocalLoss(nn.Module):
    """
    Binary Focal Loss for addressing hard manipulation examples and class imbalance.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * ((1.0 - p_t).pow(self.gamma))
        loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_consistency_loss(
    probs_2c_clean: torch.Tensor,
    probs_2c_degraded: torch.Tensor,
    loss_type: str = "kl",
) -> torch.Tensor:
    """
    Compute consistency regularization loss between predicted probability distributions
    on clean and degraded views of the same input sample.

    Args:
        probs_2c_clean: Softmax probabilities [P(Real), P(Fake)] on clean input, shape (B, 2).
        probs_2c_degraded: Softmax probabilities [P(Real), P(Fake)] on degraded input, shape (B, 2).
        loss_type: 'kl' for symmetric Kullback-Leibler divergence, or 'mse' for mean squared error.
    """
    p = torch.clamp(probs_2c_clean, min=1e-7, max=1.0 - 1e-7)
    q = torch.clamp(probs_2c_degraded, min=1e-7, max=1.0 - 1e-7)

    if loss_type.lower() == "mse":
        return F.mse_loss(p, q, reduction="mean")

    # Symmetric KL divergence: 0.5 * (KL(p || q) + KL(q || p))
    kl_pq = torch.sum(p * (torch.log(p) - torch.log(q)), dim=1).mean()
    kl_qp = torch.sum(q * (torch.log(q) - torch.log(p)), dim=1).mean()
    return 0.5 * (kl_pq + kl_qp)


@dataclass
class TrainingHistory:
    """Container for per-epoch training and validation metrics."""

    epochs: List[int] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    train_consistency_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    val_f1: List[float] = field(default_factory=list)
    val_roc_auc: List[float] = field(default_factory=list)
    val_eer: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_metric: float = float("nan")
    best_checkpoint_path: Optional[str] = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert training history to a pandas DataFrame."""
        return pd.DataFrame(
            {
                "epoch": self.epochs,
                "train_loss": self.train_loss,
                "train_consistency_loss": self.train_consistency_loss,
                "train_acc": self.train_acc,
                "val_loss": self.val_loss,
                "val_acc": self.val_acc,
                "val_f1": self.val_f1,
                "val_roc_auc": self.val_roc_auc,
                "val_eer": self.val_eer,
                "lr": self.learning_rates,
            }
        )

    def save(self, output_dir: Union[str, Path]) -> Tuple[Path, Path]:
        """Export training history as both CSV and strict RFC-8259 JSON files."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        csv_path = out / "training_history.csv"
        json_path = out / "training_history.json"

        df = self.to_dataframe()
        df.to_csv(csv_path, index=False)

        def _clean_json(val: Any) -> Any:
            if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
                return None
            if isinstance(val, dict):
                return {k: _clean_json(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_clean_json(v) for v in val]
            return val

        payload = _clean_json(
            {
                "best_epoch": self.best_epoch,
                "best_metric": self.best_metric,
                "best_checkpoint_path": self.best_checkpoint_path,
                "history": df.to_dict(orient="records"),
            }
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        return csv_path, json_path


class DeepfakeTrainer:
    """
    Configurable training and validation engine for DeepfakeGuard-X / SFR-Net.
    """

    def __init__(
        self,
        model: DeepfakeDetector,
        config: Dict[str, Any],
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.config = config
        proj_cfg = config.get("project", {})
        train_cfg = config.get("training", {})
        eval_cfg = config.get("evaluation", {})
        cons_cfg = train_cfg.get("consistency_regularization", {})

        self.seed = int(proj_cfg.get("seed", 42))
        seed_everything(self.seed)

        self.device = (
            torch.device(device)
            if device is not None
            else resolve_device(proj_cfg.get("device", "auto"))
        )
        self.model = model.to(self.device)

        self.epochs = int(train_cfg.get("epochs", 20))
        self.lr = float(train_cfg.get("learning_rate", 1e-4))
        self.weight_decay = float(train_cfg.get("weight_decay", 1e-4))
        self.grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0) or 0.0)
        self.threshold = float(eval_cfg.get("classification_threshold", 0.5))

        self.loss_type = str(train_cfg.get("loss_type", "cross_entropy")).lower()
        self.consistency_enabled = bool(cons_cfg.get("enabled", False))
        self.consistency_weight = float(cons_cfg.get("weight", 0.5))
        self.consistency_loss_type = str(cons_cfg.get("loss_type", "kl")).lower()

        self.use_amp = bool(train_cfg.get("mixed_precision", True)) and (
            self.device.type == "cuda"
        )
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if self.use_amp
            else torch.amp.GradScaler(enabled=False)
        )

        self.criterion = self._build_criterion(train_cfg)
        self.optimizer = self._build_optimizer(train_cfg)
        self.scheduler = self._build_scheduler(train_cfg)

        es_cfg = train_cfg.get("early_stopping", {})
        self.es_enabled = bool(es_cfg.get("enabled", True))
        self.es_patience = int(es_cfg.get("patience", 5))
        self.es_monitor = str(es_cfg.get("monitor", "val_loss"))
        self.es_mode = str(es_cfg.get("mode", "min")).lower()

        self.checkpoint_dir = Path(proj_cfg.get("checkpoint_dir", "checkpoints"))
        self.output_dir = Path(proj_cfg.get("output_dir", "outputs"))

    def _build_criterion(self, train_cfg: Dict[str, Any]) -> nn.Module:
        if self.loss_type == "cross_entropy":
            cw = train_cfg.get("class_weights", [1.0, 1.0])
            weight_tensor = torch.tensor(
                [float(cw[0]), float(cw[1])], dtype=torch.float32, device=self.device
            )
            return nn.CrossEntropyLoss(weight=weight_tensor)
        if self.loss_type == "focal":
            return BinaryFocalLoss(
                alpha=float(train_cfg.get("focal_alpha", 0.25)),
                gamma=float(train_cfg.get("focal_gamma", 2.0)),
            )
        if self.loss_type == "bce":
            pos_weight_val = float(train_cfg.get("pos_weight", 1.0))
            pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=self.device)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    def _compute_classification_loss(
        self, model_out: ModelOutput, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute classification loss using either 2-class logits or binary logit."""
        if self.loss_type == "cross_entropy" and model_out.logits_2c is not None:
            class_indices = targets.view(-1).long()
            return self.criterion(model_out.logits_2c, class_indices)
        if targets.ndim == 1:
            targets = targets.unsqueeze(1)
        return self.criterion(model_out.logits, targets.float())

    def _build_optimizer(self, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
        opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
        params = [p for p in self.model.parameters() if p.requires_grad]
        if opt_name == "adamw":
            return torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        if opt_name == "adam":
            return torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        if opt_name == "sgd":
            return torch.optim.SGD(
                params, lr=self.lr, momentum=0.9, weight_decay=self.weight_decay
            )
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    def _build_scheduler(self, train_cfg: Dict[str, Any]) -> Optional[Any]:
        sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
        if sched_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, self.epochs), eta_min=self.lr * 0.01
            )
        if sched_name == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=2
            )
        if sched_name == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=max(1, self.epochs // 3), gamma=0.5
            )
        if sched_name == "none":
            return None
        raise ValueError(f"Unsupported scheduler: {sched_name}")

    def train_one_epoch(self, train_loader: DataLoader) -> Tuple[float, float, float]:
        """
        Run one training epoch and return (mean_total_loss, mean_consistency_loss, train_accuracy).
        """
        self.model.train()
        running_loss = 0.0
        running_cons_loss = 0.0
        total_samples = 0
        correct = 0

        for batch in train_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True).float()
            if targets.ndim == 1:
                targets = targets.unsqueeze(1)

            use_dual_view = "image_degraded" in batch and self.consistency_enabled

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                out_clean = self.model(images, return_dict=True)
                assert isinstance(out_clean, ModelOutput)
                cls_loss_clean = self._compute_classification_loss(out_clean, targets)

                if use_dual_view:
                    images_deg = batch["image_degraded"].to(self.device, non_blocking=True)
                    out_deg = self.model(images_deg, return_dict=True)
                    assert isinstance(out_deg, ModelOutput)
                    cls_loss_deg = self._compute_classification_loss(out_deg, targets)
                    assert out_clean.probs_2c is not None and out_deg.probs_2c is not None
                    cons_loss = compute_consistency_loss(
                        out_clean.probs_2c,
                        out_deg.probs_2c,
                        loss_type=self.consistency_loss_type,
                    )
                    loss = 0.5 * (cls_loss_clean + cls_loss_deg) + self.consistency_weight * cons_loss
                    cons_val = float(cons_loss.item())
                else:
                    loss = cls_loss_clean
                    cons_val = 0.0

            self.scaler.scale(loss).backward()
            if self.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = images.size(0)
            running_loss += float(loss.item()) * batch_size
            running_cons_loss += cons_val * batch_size
            total_samples += batch_size

            probs = out_clean.probabilities.detach()
            preds = (probs >= self.threshold).float()
            correct += int((preds == targets).sum().item())

        mean_loss = running_loss / max(1, total_samples)
        mean_cons = running_cons_loss / max(1, total_samples)
        train_acc = correct / max(1, total_samples)
        return mean_loss, mean_cons, train_acc

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Run validation loop and compute loss, accuracy, F1, ROC-AUC, and EER."""
        self.model.eval()
        running_loss = 0.0
        total_samples = 0
        all_targets: List[int] = []
        all_probs: List[float] = []

        for batch in val_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True).float()
            if targets.ndim == 1:
                targets = targets.unsqueeze(1)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                out = self.model(images, return_dict=True)
                assert isinstance(out, ModelOutput)
                loss = self._compute_classification_loss(out, targets)

            batch_size = images.size(0)
            running_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            probs = out.probabilities.detach().cpu().numpy().ravel()
            lbls = targets.detach().cpu().numpy().ravel()

            all_probs.extend(probs.tolist())
            all_targets.extend([int(round(v)) for v in lbls.tolist()])

        val_loss = running_loss / max(1, total_samples)
        report = compute_classification_metrics(
            y_true=all_targets, y_prob=all_probs, threshold=self.threshold
        )

        return {
            "val_loss": val_loss,
            "val_acc": report.accuracy,
            "val_f1": report.f1_score,
            "val_roc_auc": report.roc_auc,
            "val_eer": report.equal_error_rate,
        }

    def _is_improvement(self, current: float, best: float) -> bool:
        if np.isnan(current):
            return False
        if np.isnan(best) or np.isinf(best):
            return True
        if self.es_mode == "min":
            return current < (best - 1e-5)
        return current > (best + 1e-5)

    def resume_from_checkpoint(self, checkpoint_path: Union[str, Path]) -> int:
        """
        Safely restore model, optimizer, and scheduler state from a saved checkpoint
        using `weights_only=True`. Returns the next epoch index to execute.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {path}")

        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise ValueError(f"Invalid resume checkpoint format: {path}")

        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if (
            self.scheduler is not None
            and "scheduler_state_dict" in ckpt
            and ckpt["scheduler_state_dict"] is not None
            and hasattr(self.scheduler, "load_state_dict")
        ):
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        self._resumed_metrics = ckpt.get("metrics", {}) if isinstance(ckpt.get("metrics"), dict) else {}
        last_epoch = int(ckpt.get("epoch", 0))
        logger.info("Resumed training state from %s (completed epoch %d)", path, last_epoch)
        return last_epoch + 1

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        resume_from: Optional[Union[str, Path]] = None,
    ) -> TrainingHistory:
        """
        Execute the full training and validation pipeline with checkpointing, config saving,
        optional checkpoint resumption, and early stopping.
        """
        num_epochs = int(epochs) if epochs is not None else self.epochs
        if num_epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {num_epochs}")

        # Sync cosine scheduler T_max when caller overrides epochs on a fresh run
        if (
            resume_from is None
            and isinstance(self.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
            and self.scheduler.T_max != num_epochs
        ):
            self.scheduler.T_max = max(1, num_epochs)

        history = TrainingHistory()
        best_metric = float("inf") if self.es_mode == "min" else float("-inf")
        epochs_without_improvement = 0

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        best_ckpt_path = self.checkpoint_dir / "best_model.pt"
        last_ckpt_path = self.checkpoint_dir / "last_model.pt"

        start_epoch = 1
        self._resumed_metrics: Dict[str, Any] = {}
        if resume_from is not None:
            start_epoch = self.resume_from_checkpoint(resume_from)
            # Restore prior best metric if available so resuming does not overwrite a superior checkpoint
            prev_val = self._resumed_metrics.get(self.es_monitor)
            if prev_val is not None and not np.isnan(float(prev_val)):
                best_metric = float(prev_val)
                history.best_epoch = max(1, start_epoch - 1)
                history.best_metric = best_metric
                history.best_checkpoint_path = (
                    str(best_ckpt_path) if best_ckpt_path.exists() else str(resume_from)
                )
            elif best_ckpt_path.exists():
                history.best_checkpoint_path = str(best_ckpt_path)
            else:
                history.best_checkpoint_path = str(resume_from)

        # Save complete training configuration snapshot alongside experiment outputs
        config_snapshot_path = self.output_dir / "config_snapshot.yaml"
        with open(config_snapshot_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.config, f, sort_keys=False)

        if start_epoch > num_epochs:
            logger.info(
                "Checkpoint already completed epoch %d (>= target epochs %d); skipping additional epochs.",
                start_epoch - 1,
                num_epochs,
            )
            history.save(self.output_dir)
            return history

        for epoch in range(start_epoch, num_epochs + 1):
            t0 = time.time()
            train_loss, train_cons_loss, train_acc = self.train_one_epoch(train_loader)
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            if val_loader is not None and len(val_loader) > 0:
                val_metrics = self.validate(val_loader)
                val_loss = val_metrics["val_loss"]
                val_acc = val_metrics["val_acc"]
                val_f1 = val_metrics["val_f1"]
                val_auc = val_metrics["val_roc_auc"]
                val_eer = val_metrics["val_eer"]
            else:
                val_loss = train_loss
                val_acc = train_acc
                val_f1 = float("nan")
                val_auc = float("nan")
                val_eer = float("nan")
                val_metrics = {"val_loss": val_loss, "val_acc": val_acc}

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            history.epochs.append(epoch)
            history.train_loss.append(round(train_loss, 5))
            history.train_consistency_loss.append(round(train_cons_loss, 5))
            history.train_acc.append(round(train_acc, 4))
            history.val_loss.append(round(val_loss, 5))
            history.val_acc.append(round(val_acc, 4))
            history.val_f1.append(round(val_f1, 4) if not np.isnan(val_f1) else float("nan"))
            history.val_roc_auc.append(round(val_auc, 4) if not np.isnan(val_auc) else float("nan"))
            history.val_eer.append(round(val_eer, 4) if not np.isnan(val_eer) else float("nan"))
            history.learning_rates.append(current_lr)

            monitored_value = float(val_metrics.get(self.es_monitor, float("nan")))
            if np.isnan(monitored_value):
                # Safe fallback: only substitute sign-aligned val_loss if no valid metric was ever recorded
                if np.isinf(best_metric) or np.isnan(best_metric):
                    monitored_value = -val_loss if self.es_mode == "max" else val_loss

            save_checkpoint(
                model=self.model,
                checkpoint_path=last_ckpt_path,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                metrics=val_metrics,
                config=self.config,
            )

            if self._is_improvement(monitored_value, best_metric):
                best_metric = monitored_value
                epochs_without_improvement = 0
                history.best_epoch = epoch
                history.best_metric = float(best_metric)
                history.best_checkpoint_path = str(best_ckpt_path)

                save_checkpoint(
                    model=self.model,
                    checkpoint_path=best_ckpt_path,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    metrics=val_metrics,
                    config=self.config,
                )
            else:
                epochs_without_improvement += 1

            elapsed = time.time() - t0
            logger.info(
                "Epoch [%d/%d] (%.1fs) | train_loss=%.4f (cons=%.4f), train_acc=%.4f | "
                "val_loss=%.4f, val_acc=%.4f, val_auc=%.4f",
                epoch,
                num_epochs,
                elapsed,
                train_loss,
                train_cons_loss,
                train_acc,
                val_loss,
                val_acc,
                val_auc,
            )

            if self.es_enabled and epochs_without_improvement >= self.es_patience:
                logger.info(
                    "Early stopping triggered at epoch %d (patience=%d).",
                    epoch,
                    self.es_patience,
                )
                break

        history.save(self.output_dir)
        return history
