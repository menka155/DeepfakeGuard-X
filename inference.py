"""
DeepfakeGuard-X: Inference Engine, Spatial Grad-CAM, 2D DCT Frequency Explainability,
Uncertainty Abstention, and Video Aggregation Pipeline.

Provides:
- Spatial Grad-CAM visual heatmaps and overlays.
- 2D DCT Frequency-domain spectrum visualization and low/mid/high band attribution.
- Real/Fake logits, calibrated softmax probabilities, predictive Shannon entropy,
  and confidence/entropy-based abstention ('UNCERTAIN').
- Frame-sampled video inference with processing time tracking and temporal aggregation.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image

from model import DeepfakeDetector, ModelOutput, load_checkpoint
from preprocessing import (
    ImagePreprocessor,
    VideoProcessor,
    extract_frequency_representation,
    load_config,
)
from trainer import resolve_device

logger = logging.getLogger(__name__)

EXPLAINABILITY_DISCLAIMER = (
    "DISCLAIMER: Spatial Grad-CAM heatmaps and 2D DCT frequency visualizations reflect "
    "regions and spectral bands that influenced the model's internal activations. They are "
    "scientific interpretability aids and do NOT constitute definitive forensic proof of manipulation."
)


# ==============================================================================
# 1. Spatial Grad-CAM & Frequency Spectrum Explainability
# ==============================================================================


class GradCAMExplainer:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) for SFR-Net / DeepfakeDetector.
    Computes spatial importance heatmaps from the target convolutional layer.
    """

    def __init__(
        self, model: DeepfakeDetector, target_layer: Optional[torch.nn.Module] = None
    ) -> None:
        self.model = model
        self.target_layer = target_layer or model.get_gradcam_target_layer()
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

    def _save_activation(self, module: torch.nn.Module, inp: Any, out: torch.Tensor) -> None:
        self._activations = out.detach()

    def _save_gradient(self, module: torch.nn.Module, grad_input: Any, grad_output: Any) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_size: Tuple[int, int] = (224, 224),
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute normalized Grad-CAM activation heatmap in [0.0, 1.0] of shape `target_size` (H, W).

        Args:
            input_tensor: Normalized input image tensor of shape (3, H, W) or (1, 3, H, W).
            target_size: Target (H, W) spatial output resolution.
            target_class: Class index to attribute (0 = Real, 1 = Fake). When None, attributes
                          to the model's predicted class (argmax of 2-class logits).
        """
        was_training = self.model.training
        self.model.eval()

        device = next(self.model.parameters()).device
        x = input_tensor.unsqueeze(0) if input_tensor.ndim == 3 else input_tensor
        x = x.to(device).clone().detach().requires_grad_(True)

        self._activations = None
        self._gradients = None
        fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

        try:
            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                out = self.model(x, return_dict=True)
                assert isinstance(out, ModelOutput)
                if out.logits_2c is not None:
                    if target_class is None:
                        cls_idx = int(torch.argmax(out.logits_2c[0]).item())
                    else:
                        cls_idx = int(target_class)
                    score = out.logits_2c[:, cls_idx].sum()
                else:
                    score = out.logits[:, 0].sum()
                score.backward()

            if self._activations is None or self._gradients is None:
                return np.zeros(target_size, dtype=np.float32)

            weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * self._activations, dim=1, keepdim=False)
            cam = torch.relu(cam)[0]

            cam_np = cam.cpu().numpy().astype(np.float64)
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            cam_range = cam_max - cam_min
            if cam_range > 0.0 and math.isfinite(cam_range):
                cam_np = (cam_np - cam_min) / cam_range
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            resized_cam = cv2.resize(
                cam_np.astype(np.float32),
                (int(target_size[1]), int(target_size[0])),
                interpolation=cv2.INTER_LINEAR,
            )
            return np.clip(resized_cam, 0.0, 1.0)
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self._activations = None
            self._gradients = None
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

    @staticmethod
    def overlay_heatmap(
        rgb_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Blend a normalized [0, 1] heatmap onto an RGB uint8 image."""
        h, w = rgb_image.shape[:2]
        if heatmap.shape[:2] != (h, w):
            heatmap = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        heatmap_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

        alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
        blended = (
            (1.0 - alpha_clamped) * rgb_image.astype(np.float32)
            + alpha_clamped * colored_rgb.astype(np.float32)
        )
        return np.clip(blended, 0, 255).astype(np.uint8)

    def save_explanation(
        self,
        face_crop_rgb: np.ndarray,
        heatmap: np.ndarray,
        overlay_rgb: np.ndarray,
        output_path: Union[str, Path],
        frequency_rgb: Optional[np.ndarray] = None,
    ) -> Path:
        """Save side-by-side comparison of Face Crop, Raw Heatmap, Grad-CAM Overlay, and DCT Spectrum."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        h, w = face_crop_rgb.shape[:2]
        heatmap_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        heatmap_rgb = cv2.cvtColor(
            cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
        )
        if heatmap_rgb.shape[:2] != (h, w):
            heatmap_rgb = cv2.resize(heatmap_rgb, (w, h))

        panels = [face_crop_rgb, heatmap_rgb, overlay_rgb]
        if frequency_rgb is not None:
            freq_resized = (
                cv2.resize(frequency_rgb, (w, h))
                if frequency_rgb.shape[:2] != (h, w)
                else frequency_rgb
            )
            panels.append(freq_resized)

        combined_rgb = np.concatenate(panels, axis=1)
        combined_bgr = cv2.cvtColor(combined_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out), combined_bgr)
        return out


def generate_frequency_visualization(
    face_crop_rgb: np.ndarray,
    active_bands: Sequence[str] = ("low", "mid", "high"),
    radial_cutoffs: Tuple[float, float] = (0.25, 0.60),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Compute 2D DCT spectral visualization (RGB colormapped image with radial band contours)
    and band energy distribution for frequency-branch explainability.

    Returns:
        Tuple of (frequency_viz_rgb uint8 (H, W, 3), band_energy_stats dict).
    """
    norm_spec, band_stats = extract_frequency_representation(
        face_crop_rgb,
        active_bands=active_bands,
        radial_cutoffs=radial_cutoffs,
        log_scale=True,
    )
    spec_min, spec_max = float(norm_spec.min()), float(norm_spec.max())
    if spec_max - spec_min > 1e-8:
        scaled = (norm_spec - spec_min) / (spec_max - spec_min)
    else:
        scaled = np.zeros_like(norm_spec)

    spec_u8 = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    viz_bgr = cv2.applyColorMap(spec_u8, cv2.COLORMAP_INFERNO)
    viz_rgb = cv2.cvtColor(viz_bgr, cv2.COLOR_BGR2RGB)

    # Draw subtle quarter-circle indicators for r_low and r_high radial cutoffs from DC origin (0, 0)
    h, w = viz_rgb.shape[:2]
    diag = math.sqrt(h * h + w * w)
    for cutoff in radial_cutoffs:
        radius_px = int(round(cutoff * diag))
        cv2.circle(viz_rgb, (0, 0), radius_px, (220, 255, 220), 1, lineType=cv2.LINE_AA)

    return viz_rgb, band_stats


# ==============================================================================
# 2. Structured Inference Results & Uncertainty Evaluation
# ==============================================================================


@dataclass
class ImagePredictionResult:
    """Result container for single-image or single-frame deepfake inference."""

    prediction_label: str                     # "FAKE", "REAL", or "UNCERTAIN"
    fake_probability: float                   # P(Fake) in [0.0, 1.0]
    confidence_score: float                   # Decision confidence in [0.5, 1.0]
    threshold: float                          # Classification threshold used
    face_detected: bool                       # Whether a face was positively detected
    face_bbox: Optional[Tuple[int, int, int, int]]
    face_crop_rgb: np.ndarray                 # Cropped face RGB uint8
    real_probability: float = 0.0             # P(Real) = 1 - P(Fake)
    real_logit: float = 0.0                   # Raw/scaled real-class logit z_0
    fake_logit: float = 0.0                   # Raw/scaled fake-class logit z_1
    predictive_entropy: float = 0.0           # Normalized Shannon entropy in [0.0, 1.0]
    is_uncertain: bool = False                # True when abstention criteria triggered
    raw_binary_label: str = "REAL"            # Underlying binary decision ("FAKE" or "REAL")
    gradcam_heatmap: Optional[np.ndarray] = None
    gradcam_overlay_rgb: Optional[np.ndarray] = None
    frequency_viz_rgb: Optional[np.ndarray] = None
    frequency_band_stats: Dict[str, float] = field(default_factory=dict)
    fusion_weights: Optional[Tuple[float, float]] = None  # (spatial_weight, freq_weight)
    is_checkpoint_loaded: bool = False
    disclaimer: str = EXPLAINABILITY_DISCLAIMER


@dataclass
class FramePredictionResult:
    """Prediction result for a single sampled video frame."""

    frame_index: int
    timestamp_sec: float
    face_detected: bool
    fake_probability: float
    prediction_label: str
    confidence_score: float
    face_crop_rgb: np.ndarray
    predictive_entropy: float = 0.0
    is_uncertain: bool = False
    gradcam_overlay_rgb: Optional[np.ndarray] = None
    frequency_viz_rgb: Optional[np.ndarray] = None


@dataclass
class VideoPredictionResult:
    """Result container for video-level deepfake inference and temporal aggregation."""

    video_path: str
    prediction_label: str                     # "FAKE", "REAL", "UNCERTAIN", or "NO_FACE_DETECTED"
    fake_probability: float                   # Aggregated P(Fake) in [0.0, 1.0]
    confidence_score: float                   # Aggregated decision confidence
    aggregation_strategy: str                 # Strategy used ("mean", "median", "top_k", etc.)
    threshold: float
    total_sampled_frames: int
    frames_with_faces: int
    frame_results: List[FramePredictionResult] = field(default_factory=list)
    real_probability: float = 0.0
    predictive_entropy: float = 0.0
    is_uncertain: bool = False
    raw_binary_label: str = "REAL"
    processing_time_sec: float = 0.0
    is_checkpoint_loaded: bool = False
    disclaimer: str = EXPLAINABILITY_DISCLAIMER


def aggregate_frame_probabilities(
    probabilities: Sequence[float],
    strategy: str = "mean",
    threshold: float = 0.5,
    top_k_ratio: float = 0.25,
) -> float:
    """
    Aggregate frame-level manipulation probabilities into a single video-level score.
    """
    probs = np.asarray(probabilities, dtype=float).ravel()
    if probs.size == 0:
        return 0.0

    strat = strategy.lower()
    if strat == "mean":
        return float(np.mean(probs))
    if strat == "median":
        return float(np.median(probs))
    if strat == "max":
        return float(np.max(probs))
    if strat == "top_k":
        k = max(1, int(np.ceil(probs.size * float(np.clip(top_k_ratio, 0.05, 1.0)))))
        top_vals = np.sort(probs)[-k:]
        return float(np.mean(top_vals))
    if strat == "threshold_vote":
        return float(np.mean(probs >= threshold))

    raise ValueError(
        f"Unsupported video aggregation strategy '{strategy}'. "
        f"Supported: ('mean', 'median', 'top_k', 'max', 'threshold_vote')"
    )


def compute_decision_confidence(fake_prob: float, threshold: float = 0.5) -> Tuple[str, float]:
    """
    Convert manipulation probability `fake_prob` and `threshold` into
    (binary_label, calibrated_confidence_in_[0.5, 1.0]).
    """
    prob = float(np.clip(fake_prob, 0.0, 1.0))
    thresh = float(np.clip(threshold, 1e-4, 1.0 - 1e-4))

    if prob >= thresh:
        label = "FAKE"
        conf = 0.5 + 0.5 * ((prob - thresh) / (1.0 - thresh))
    else:
        label = "REAL"
        conf = 0.5 + 0.5 * ((thresh - prob) / thresh)

    return label, round(float(np.clip(conf, 0.5, 1.0)), 4)


def compute_scalar_entropy(fake_prob: float) -> float:
    """Compute normalized binary Shannon entropy H(p) / ln(2) in [0.0, 1.0]."""
    p1 = float(np.clip(fake_prob, 1e-7, 1.0 - 1e-7))
    p0 = 1.0 - p1
    ent = -(p0 * math.log(p0) + p1 * math.log(p1)) / math.log(2.0)
    return round(float(np.clip(ent, 0.0, 1.0)), 4)


def evaluate_abstention(
    confidence: float,
    entropy: float,
    min_confidence: float = 0.55,
    max_entropy: float = 0.95,
    enabled: bool = True,
) -> bool:
    """Return True if prediction uncertainty exceeds acceptable bounds and should abstain."""
    if not enabled:
        return False
    return bool(confidence < min_confidence or entropy > max_entropy)


# ==============================================================================
# 3. Unified Deepfake Inference Engine
# ==============================================================================


class DeepfakeInferenceEngine:
    """
    End-to-end inference engine for single images and videos with Spatial Grad-CAM,
    2D DCT Frequency visualization, and uncertainty estimation.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        strict_checkpoint: bool = False,
    ) -> None:
        self.config = config or load_config()
        proj_cfg = self.config.get("project", {})
        eval_cfg = self.config.get("evaluation", {})
        inf_cfg = self.config.get("inference", {})
        exp_cfg = inf_cfg.get("explainability", {})
        unc_cfg = self.config.get("model", {}).get("uncertainty", {})

        self.device = (
            torch.device(device)
            if device is not None
            else resolve_device(proj_cfg.get("device", "auto"))
        )
        self.threshold = float(eval_cfg.get("classification_threshold", 0.5))
        self.aggregation_strategy = str(inf_cfg.get("video_aggregation", "mean"))
        self.top_k_ratio = float(inf_cfg.get("top_k_ratio", 0.25))
        self.heatmap_alpha = float(exp_cfg.get("alpha", 0.45))

        self.abstention_enabled = bool(unc_cfg.get("abstention_enabled", False))
        self.min_confidence = float(unc_cfg.get("min_confidence", 0.55))
        self.max_entropy = float(unc_cfg.get("max_entropy", 0.95))

        self.preprocessor = ImagePreprocessor.from_config(self.config)
        self.video_processor = VideoProcessor.from_config(self.config)

        ckpt_to_load = checkpoint_path or self.config.get("model", {}).get("checkpoint_path", "")
        self.is_checkpoint_loaded = False

        if ckpt_to_load and Path(ckpt_to_load).is_file():
            self.model, self.checkpoint_metadata = load_checkpoint(
                ckpt_to_load, device=self.device
            )
            self.is_checkpoint_loaded = True
            logger.info("Loaded trained checkpoint from %s", ckpt_to_load)
        else:
            if strict_checkpoint:
                raise FileNotFoundError(
                    f"Required model checkpoint file not found at: '{ckpt_to_load}'"
                )
            m_cfg = dict(self.config.get("model", {}))
            m_cfg["pretrained"] = False
            self.model = DeepfakeDetector.from_config({"model": m_cfg}).to(self.device)
            self.model.eval()
            self.checkpoint_metadata = {}
            logger.warning(
                "No trained checkpoint found at '%s'. Model is running with uncalibrated weights.",
                ckpt_to_load,
            )

        self.explainer = GradCAMExplainer(self.model)

    def predict_image(
        self,
        source: Union[str, Path, np.ndarray, Image.Image],
        generate_gradcam: bool = True,
        generate_frequency_map: bool = True,
        threshold: Optional[float] = None,
        allow_abstention: Optional[bool] = None,
    ) -> ImagePredictionResult:
        """
        Run deepfake detection, uncertainty estimation, Grad-CAM, and 2D DCT spectral
        explainability on a single image.
        """
        thresh = float(threshold) if threshold is not None else self.threshold
        use_abstention = (
            self.abstention_enabled if allow_abstention is None else bool(allow_abstention)
        )
        tensor, face_res = self.preprocessor.process(source, detect_face=True)

        self.model.eval()
        with torch.no_grad():
            x = tensor.unsqueeze(0).to(self.device)
            out = self.model(x, return_dict=True)
            assert isinstance(out, ModelOutput)

            fake_prob = float(out.probabilities.item())
            real_prob = 1.0 - fake_prob
            if out.logits_2c is not None:
                real_logit = float(out.logits_2c[0, 0].item())
                fake_logit = float(out.logits_2c[0, 1].item())
            else:
                real_logit = 0.0
                fake_logit = float(out.logits.item())

            entropy = (
                float(out.predictive_entropy.item())
                if out.predictive_entropy is not None
                else compute_scalar_entropy(fake_prob)
            )
            f_weights: Optional[Tuple[float, float]] = None
            if out.fusion_weights is not None:
                w_np = out.fusion_weights[0].detach().cpu().numpy()
                f_weights = (round(float(w_np[0]), 4), round(float(w_np[1]), 4))

        raw_label, confidence = compute_decision_confidence(fake_prob, threshold=thresh)
        is_uncertain = evaluate_abstention(
            confidence=confidence,
            entropy=entropy,
            min_confidence=self.min_confidence,
            max_entropy=self.max_entropy,
            enabled=use_abstention,
        )
        final_label = "UNCERTAIN" if (use_abstention and is_uncertain) else raw_label

        heatmap: Optional[np.ndarray] = None
        overlay: Optional[np.ndarray] = None
        if generate_gradcam:
            h, w = face_res.face_crop.shape[:2]
            heatmap = self.explainer.generate_heatmap(tensor, target_size=(h, w))
            overlay = self.explainer.overlay_heatmap(
                face_res.face_crop, heatmap, alpha=self.heatmap_alpha
            )

        freq_viz: Optional[np.ndarray] = None
        band_stats: Dict[str, float] = {}
        if generate_frequency_map:
            freq_viz, band_stats = generate_frequency_visualization(
                face_res.face_crop,
                active_bands=self.model.active_bands,
                radial_cutoffs=self.model.radial_cutoffs,
            )

        return ImagePredictionResult(
            prediction_label=final_label,
            fake_probability=round(fake_prob, 4),
            real_probability=round(real_prob, 4),
            real_logit=round(real_logit, 4),
            fake_logit=round(fake_logit, 4),
            confidence_score=confidence,
            predictive_entropy=round(entropy, 4),
            is_uncertain=is_uncertain,
            raw_binary_label=raw_label,
            threshold=thresh,
            face_detected=face_res.face_detected,
            face_bbox=face_res.bbox,
            face_crop_rgb=face_res.face_crop,
            gradcam_heatmap=heatmap,
            gradcam_overlay_rgb=overlay,
            frequency_viz_rgb=freq_viz,
            frequency_band_stats=band_stats,
            fusion_weights=f_weights,
            is_checkpoint_loaded=self.is_checkpoint_loaded,
        )

    def predict_video(
        self,
        video_path: Union[str, Path],
        num_frames: Optional[int] = None,
        aggregation_strategy: Optional[str] = None,
        threshold: Optional[float] = None,
        generate_gradcam: bool = True,
        require_detected_faces: bool = False,
        allow_abstention: Optional[bool] = None,
        batch_size: int = 16,
    ) -> VideoPredictionResult:
        """
        Run frame-level deepfake detection across sampled video frames (using batched inference)
        and aggregate into a video-level prediction with runtime measurement.
        """
        t_start = time.perf_counter()
        thresh = float(threshold) if threshold is not None else self.threshold
        strat = str(aggregation_strategy or self.aggregation_strategy)
        use_abstention = (
            self.abstention_enabled if allow_abstention is None else bool(allow_abstention)
        )

        # Pass num_frames per call without mutating shared video_processor state
        sampled_frames = self.video_processor.process_video(
            video_path, detect_face=True, num_frames=num_frames
        )

        tensors: List[torch.Tensor] = [
            sf.tensor if sf.tensor is not None else self.preprocessor.to_tensor(sf.face_result.face_crop)
            for sf in sampled_frames
        ]

        # Batched forward pass across all sampled frames for speed
        raw_probs: List[float] = []
        raw_entropies: List[float] = []
        step = max(1, int(batch_size))
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(tensors), step):
                batch_tensor = torch.stack(tensors[i : i + step], dim=0).to(self.device)
                out = self.model(batch_tensor, return_dict=True)
                assert isinstance(out, ModelOutput)
                probs_np = out.probabilities.detach().cpu().numpy().ravel()
                if out.predictive_entropy is not None:
                    ent_np = out.predictive_entropy.detach().cpu().numpy().ravel()
                else:
                    ent_np = np.array([compute_scalar_entropy(float(p)) for p in probs_np])
                raw_probs.extend(float(p) for p in probs_np)
                raw_entropies.extend(float(e) for e in ent_np)

        frame_results: List[FramePredictionResult] = []
        exact_face_probs: List[float] = []
        for sf, tensor, f_prob, f_ent in zip(sampled_frames, tensors, raw_probs, raw_entropies):
            f_label, f_conf = compute_decision_confidence(f_prob, threshold=thresh)
            f_unc = evaluate_abstention(
                f_conf,
                f_ent,
                min_confidence=self.min_confidence,
                max_entropy=self.max_entropy,
                enabled=use_abstention,
            )

            overlay: Optional[np.ndarray] = None
            freq_viz: Optional[np.ndarray] = None
            if generate_gradcam:
                h, w = sf.face_result.face_crop.shape[:2]
                hmap = self.explainer.generate_heatmap(tensor, target_size=(h, w))
                overlay = self.explainer.overlay_heatmap(
                    sf.face_result.face_crop, hmap, alpha=self.heatmap_alpha
                )
                freq_viz, _ = generate_frequency_visualization(
                    sf.face_result.face_crop,
                    active_bands=self.model.active_bands,
                    radial_cutoffs=self.model.radial_cutoffs,
                )

            if sf.face_result.face_detected:
                exact_face_probs.append(f_prob)

            frame_results.append(
                FramePredictionResult(
                    frame_index=sf.frame_index,
                    timestamp_sec=sf.timestamp_sec,
                    face_detected=sf.face_result.face_detected,
                    fake_probability=round(f_prob, 4),
                    prediction_label="UNCERTAIN" if (use_abstention and f_unc) else f_label,
                    confidence_score=f_conf,
                    predictive_entropy=round(f_ent, 4),
                    is_uncertain=f_unc,
                    face_crop_rgb=sf.face_result.face_crop,
                    gradcam_overlay_rgb=overlay,
                    frequency_viz_rgb=freq_viz,
                )
            )

        frames_with_faces = len(exact_face_probs)
        elapsed_sec = round(time.perf_counter() - t_start, 4)

        if frames_with_faces == 0 and require_detected_faces:
            return VideoPredictionResult(
                video_path=str(video_path),
                prediction_label="NO_FACE_DETECTED",
                fake_probability=0.0,
                real_probability=0.0,
                confidence_score=0.0,
                predictive_entropy=1.0,
                is_uncertain=True,
                raw_binary_label="NO_FACE_DETECTED",
                aggregation_strategy=strat,
                threshold=thresh,
                total_sampled_frames=len(frame_results),
                frames_with_faces=0,
                frame_results=frame_results,
                processing_time_sec=elapsed_sec,
                is_checkpoint_loaded=self.is_checkpoint_loaded,
            )

        probs_to_aggregate = exact_face_probs if frames_with_faces > 0 else raw_probs

        video_prob = aggregate_frame_probabilities(
            probs_to_aggregate,
            strategy=strat,
            threshold=thresh,
            top_k_ratio=self.top_k_ratio,
        )
        video_label, video_conf = compute_decision_confidence(video_prob, threshold=thresh)
        video_ent = compute_scalar_entropy(video_prob)
        video_unc = evaluate_abstention(
            video_conf,
            video_ent,
            min_confidence=self.min_confidence,
            max_entropy=self.max_entropy,
            enabled=use_abstention,
        )

        return VideoPredictionResult(
            video_path=str(video_path),
            prediction_label="UNCERTAIN" if (use_abstention and video_unc) else video_label,
            fake_probability=round(video_prob, 4),
            real_probability=round(1.0 - video_prob, 4),
            confidence_score=video_conf,
            predictive_entropy=video_ent,
            is_uncertain=video_unc,
            raw_binary_label=video_label,
            aggregation_strategy=strat,
            threshold=thresh,
            total_sampled_frames=len(frame_results),
            frames_with_faces=frames_with_faces,
            frame_results=frame_results,
            processing_time_sec=elapsed_sec,
            is_checkpoint_loaded=self.is_checkpoint_loaded,
        )
