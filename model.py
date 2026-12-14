"""
DeepfakeGuard-X: Spatial-Frequency Robustness Network (SFR-Net) & Baseline Architectures.

Implements:
1. Spatial Feature Branch: Configurable CNN backbones (ResNet-18/50, EfficientNet-B0, LightweightCNN).
2. Frequency Feature Branch: Differentiable 2D Discrete Cosine Transform (DCT-II) with configurable
   low-, mid-, and high-frequency band masks, log-magnitude compression, and CNN feature extraction.
3. Feature Fusion Module: Configurable 'concat', learnable 'weighted', and cross-branch 'attention' fusion.
4. 2-Class Classification Head with Temperature Scaling, Softmax Probabilities, and Predictive Entropy.
5. Research Baselines Factory (Baselines A, B, C, D, and proposed SFR-Net).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

logger = logging.getLogger(__name__)

SUPPORTED_BACKBONES = ("lightweight_cnn", "resnet18", "resnet50", "efficientnet_b0")
SUPPORTED_BRANCH_MODES = ("both", "spatial_only", "frequency_only")
SUPPORTED_FUSION_TYPES = ("concat", "weighted", "attention")
SUPPORTED_MODEL_VARIANTS = (
    "sfr_net",
    "baseline_a_resnet",
    "baseline_b_efficientnet",
    "baseline_c_frequency",
    "baseline_d_fusion_no_rob",
)


@dataclass
class ModelOutput:
    """Structured output from SFR-Net / DeepfakeDetector forward pass."""

    logits: torch.Tensor                               # Shape (B, 1) effective logit (z_fake - z_real) / T
    probabilities: torch.Tensor                        # Shape (B, 1) calibrated P(Fake) in [0.0, 1.0]
    features: torch.Tensor                             # Shape (B, D) penultimate fused feature embeddings
    logits_2c: Optional[torch.Tensor] = None           # Shape (B, 2) [z_real, z_fake]
    probs_2c: Optional[torch.Tensor] = None            # Shape (B, 2) [P(Real), P(Fake)]
    predictive_entropy: Optional[torch.Tensor] = None  # Shape (B, 1) normalized Shannon entropy in [0, 1]
    spatial_features: Optional[torch.Tensor] = None    # Shape (B, D_s) spatial branch features
    frequency_features: Optional[torch.Tensor] = None  # Shape (B, D_f) frequency branch features
    fusion_weights: Optional[torch.Tensor] = None      # Branch importance weights when applicable


class ConvBlock(nn.Module):
    """Standard Convolutional + BatchNorm + LeakyReLU block with optional residual shortcut."""

    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv(x) + self.shortcut(x))
        return self.pool(out)


class LightweightCNNBackbone(nn.Module):
    """
    Compact residual CNN backbone for spatial facial representation extraction
    under constrained GPU/CPU compute budgets.
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.block1 = ConvBlock(32, 64, pool=True)
        self.block2 = ConvBlock(64, 128, pool=True)
        self.block3 = ConvBlock(128, 256, pool=True)
        self.block4 = ConvBlock(256, 384, pool=False)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_features = 384

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.forward_features(x)
        pooled = self.global_pool(feat_map)
        return torch.flatten(pooled, 1)


# ==============================================================================
# Phase 4: 2D DCT Frequency Branch & Band Masking
# ==============================================================================


class DifferentiableDCT2D(nn.Module):
    """
    Differentiable 2D Discrete Cosine Transform (DCT-II) layer with configurable
    low-, mid-, and high-frequency radial band filtering and log-magnitude normalization.
    """

    def __init__(
        self,
        active_bands: Sequence[str] = ("low", "mid", "high"),
        radial_cutoffs: Tuple[float, float] = (0.25, 0.60),
        log_scale: bool = True,
    ) -> None:
        super().__init__()
        self.active_bands = tuple(b.lower() for b in active_bands)
        if not self.active_bands or not set(self.active_bands).issubset({"low", "mid", "high"}):
            raise ValueError(f"active_bands must be a non-empty subset of ('low', 'mid', 'high'), got {active_bands}")
        self.radial_cutoffs = (float(radial_cutoffs[0]), float(radial_cutoffs[1]))
        if not (0.0 < self.radial_cutoffs[0] < self.radial_cutoffs[1] < 1.0):
            raise ValueError(f"radial_cutoffs must satisfy 0 < r_low < r_high < 1, got {radial_cutoffs}")
        self.log_scale = bool(log_scale)

        # Luminance conversion weights (ITU-R BT.601)
        self.register_buffer(
            "rgb_weights",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self._cached_size: Tuple[int, int] = (0, 0)
        self.register_buffer("_dct_mat_h", torch.empty(0), persistent=False)
        self.register_buffer("_dct_mat_w", torch.empty(0), persistent=False)
        self.register_buffer("_band_mask", torch.empty(0), persistent=False)

    @staticmethod
    def _build_dct_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Construct orthonormal 1D DCT-II transformation matrix of shape (n, n)."""
        k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
        i = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)
        mat = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
        scale = torch.full((n, 1), math.sqrt(2.0 / n), device=device, dtype=dtype)
        scale[0, 0] = math.sqrt(1.0 / n)
        return scale * mat

    def _build_radial_mask(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build 2D radial mask selecting the configured frequency bands."""
        u = torch.linspace(0.0, 1.0, steps=h, device=device, dtype=dtype).unsqueeze(1)
        v = torch.linspace(0.0, 1.0, steps=w, device=device, dtype=dtype).unsqueeze(0)
        radius = torch.sqrt(u * u + v * v) / math.sqrt(2.0)

        r_low, r_high = self.radial_cutoffs
        mask = torch.zeros((h, w), device=device, dtype=dtype)
        if "low" in self.active_bands:
            mask = mask + (radius <= r_low).to(dtype)
        if "mid" in self.active_bands:
            mask = mask + ((radius > r_low) & (radius <= r_high)).to(dtype)
        if "high" in self.active_bands:
            mask = mask + (radius > r_high).to(dtype)
        return torch.clamp(mask, 0.0, 1.0).unsqueeze(0).unsqueeze(0)

    def _ensure_caches(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> None:
        if (
            self._cached_size != (h, w)
            or self._dct_mat_h.device != device
            or self._dct_mat_h.dtype != dtype
        ):
            self._dct_mat_h = self._build_dct_matrix(h, device, dtype)
            self._dct_mat_w = self._build_dct_matrix(w, device, dtype).t().contiguous()
            self._band_mask = self._build_radial_mask(h, w, device, dtype)
            self._cached_size = (h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Transform RGB batch (B, 3, H, W) into normalized 2D DCT frequency tensor (B, 1, H, W).
        Executes in float32 internally to prevent FP16 overflow under CUDA mixed precision.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {x.shape}")
        b, c, h, w = x.shape
        orig_dtype = x.dtype

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            self._ensure_caches(h, w, x.device, torch.float32)

            if c == 3:
                gray = (x_fp32 * self.rgb_weights.to(dtype=torch.float32)).sum(dim=1, keepdim=True)
            else:
                gray = x_fp32[:, :1, :, :]

            # 2D DCT via separable matrix multiplication: C_H @ gray @ C_W^T
            dct_2d = torch.matmul(torch.matmul(self._dct_mat_h, gray), self._dct_mat_w)
            masked_dct = dct_2d * self._band_mask

            mag = torch.abs(masked_dct)
            if self.log_scale:
                mag = torch.log1p(mag)

            # Per-sample standardization across frequency plane
            mean = mag.mean(dim=(2, 3), keepdim=True)
            std = mag.std(dim=(2, 3), keepdim=True)
            normalized = (mag - mean) / (std + 1e-6)

        return normalized.to(dtype=orig_dtype)


class FrequencyFeatureBranch(nn.Module):
    """
    Lightweight CNN branch operating on the 2D DCT frequency representation.
    """

    def __init__(
        self,
        out_dim: int = 128,
        active_bands: Sequence[str] = ("low", "mid", "high"),
        radial_cutoffs: Tuple[float, float] = (0.25, 0.60),
        log_scale: bool = True,
    ) -> None:
        super().__init__()
        self.out_features = int(out_dim)
        self.dct_layer = DifferentiableDCT2D(
            active_bands=active_bands,
            radial_cutoffs=radial_cutoffs,
            log_scale=log_scale,
        )
        self.encoder = nn.Sequential(
            ConvBlock(1, 32, pool=True),
            ConvBlock(32, 64, pool=True),
            ConvBlock(64, self.out_features, pool=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """Return the intermediate (B, 1, H, W) masked log-DCT spectrum."""
        return self.dct_layer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 1D frequency feature vector of shape (B, out_features)."""
        spec = self.dct_layer(x)
        feat = self.encoder(spec)
        return torch.flatten(feat, 1)


# ==============================================================================
# Phase 5: Spatial-Frequency Feature Fusion Module
# ==============================================================================


class SpatialFrequencyFusion(nn.Module):
    """
    Combines spatial embeddings f_s and frequency embeddings f_f using a configurable
    fusion mechanism:
      - 'concat': Concatenation + Linear projection + BatchNorm + ReLU
      - 'weighted': Learnable softmax-normalized scalar branch weights
      - 'attention': Cross-branch sample-adaptive channel attention gating
    """

    def __init__(
        self,
        spatial_dim: int,
        freq_dim: int,
        fused_dim: int = 256,
        fusion_type: str = "attention",
    ) -> None:
        super().__init__()
        self.fusion_type = fusion_type.lower()
        if self.fusion_type not in SUPPORTED_FUSION_TYPES:
            raise ValueError(
                f"Unsupported fusion_type '{fusion_type}'. Supported: {SUPPORTED_FUSION_TYPES}"
            )
        self.fused_dim = int(fused_dim)

        self.spatial_proj = nn.Sequential(
            nn.Linear(spatial_dim, self.fused_dim, bias=False),
            nn.BatchNorm1d(self.fused_dim),
            nn.ReLU(inplace=True),
        )
        self.freq_proj = nn.Sequential(
            nn.Linear(freq_dim, self.fused_dim, bias=False),
            nn.BatchNorm1d(self.fused_dim),
            nn.ReLU(inplace=True),
        )

        if self.fusion_type == "concat":
            self.concat_fusion = nn.Sequential(
                nn.Linear(self.fused_dim * 2, self.fused_dim, bias=False),
                nn.BatchNorm1d(self.fused_dim),
                nn.ReLU(inplace=True),
            )
        elif self.fusion_type == "weighted":
            # Learnable branch logits initialized equally [0.0, 0.0] -> softmax = [0.5, 0.5]
            self.branch_logits = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        elif self.fusion_type == "attention":
            bottleneck = max(32, self.fused_dim // 4)
            self.attention_gate = nn.Sequential(
                nn.Linear(self.fused_dim * 2, bottleneck),
                nn.ReLU(inplace=True),
                nn.Linear(bottleneck, self.fused_dim),
                nn.Sigmoid(),
            )

    def forward(
        self, f_spatial: torch.Tensor, f_freq: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Fuse spatial and frequency features.

        Returns:
            Tuple of (fused_embedding of shape (B, fused_dim), branch_weights_summary).
        """
        proj_s = self.spatial_proj(f_spatial)
        proj_f = self.freq_proj(f_freq)

        if self.fusion_type == "concat":
            combined = torch.cat([proj_s, proj_f], dim=1)
            fused = self.concat_fusion(combined)
            weights = torch.full((proj_s.size(0), 2), 0.5, device=proj_s.device, dtype=proj_s.dtype)
            return fused, weights

        if self.fusion_type == "weighted":
            alpha = F.softmax(self.branch_logits, dim=0)
            fused = alpha[0] * proj_s + alpha[1] * proj_f
            weights = alpha.unsqueeze(0).expand(proj_s.size(0), 2)
            return fused, weights

        # Cross-branch gated attention fusion
        gate = self.attention_gate(torch.cat([proj_s, proj_f], dim=1))
        fused = gate * proj_s + (1.0 - gate) * proj_f
        mean_gate = gate.mean(dim=1, keepdim=True)
        weights = torch.cat([mean_gate, 1.0 - mean_gate], dim=1)
        return fused, weights


# ==============================================================================
# SFR-Net / DeepfakeDetector Unified Architecture
# ==============================================================================


class DeepfakeDetector(nn.Module):
    """
    Spatial-Frequency Robustness Network (SFR-Net) & Modular Deepfake Detector.

    Supports three operating modes (`branch_mode`):
        - 'both': Full spatial + 2D DCT frequency fusion (SFR-Net / Baseline D).
        - 'spatial_only': RGB spatial backbone only (Baselines A & B).
        - 'frequency_only': 2D DCT frequency branch only (Baseline C).

    Convention:
        Class 0 -> Real / Authentic
        Class 1 -> Manipulated / Deepfake
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.3,
        hidden_dim: int = 256,
        freeze_backbone: bool = False,
        branch_mode: str = "both",
        fusion_type: str = "attention",
        freq_dim: int = 128,
        active_bands: Sequence[str] = ("low", "mid", "high"),
        radial_cutoffs: Tuple[float, float] = (0.25, 0.60),
        freq_log_scale: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()
        if self.backbone_name not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Supported: {SUPPORTED_BACKBONES}"
            )
        self.branch_mode = branch_mode.lower()
        if self.branch_mode not in SUPPORTED_BRANCH_MODES:
            raise ValueError(
                f"Unsupported branch_mode '{branch_mode}'. Supported: {SUPPORTED_BRANCH_MODES}"
            )
        self.fusion_type = fusion_type.lower()
        if self.fusion_type not in SUPPORTED_FUSION_TYPES:
            raise ValueError(
                f"Unsupported fusion_type '{fusion_type}'. Supported: {SUPPORTED_FUSION_TYPES}"
            )

        self.pretrained = bool(pretrained)
        self.dropout_rate = float(dropout)
        self.hidden_dim = int(hidden_dim)
        self.freeze_backbone = bool(freeze_backbone)
        self.freq_dim = int(freq_dim)
        self.active_bands = tuple(active_bands)
        self.radial_cutoffs = (float(radial_cutoffs[0]), float(radial_cutoffs[1]))
        self.freq_log_scale = bool(freq_log_scale)

        # Learnable or configurable positive temperature parameter for calibration
        init_temp = max(1e-3, float(temperature))
        self.log_temperature = nn.Parameter(
            torch.tensor([math.log(init_temp)], dtype=torch.float32), requires_grad=False
        )

        # 1. Build Spatial Branch only when branch_mode uses spatial features
        if self.branch_mode in ("both", "spatial_only"):
            self.backbone, self.spatial_feature_dim, self._gradcam_layer = self._build_backbone(
                self.backbone_name, self.pretrained
            )
            if self.freeze_backbone:
                for param in self.backbone.parameters():
                    param.requires_grad = False
        else:
            self.backbone = None
            self.spatial_feature_dim = 0
            self._gradcam_layer = None

        # 2. Build Frequency Branch only when branch_mode uses frequency features
        if self.branch_mode in ("both", "frequency_only"):
            self.frequency_branch = FrequencyFeatureBranch(
                out_dim=self.freq_dim,
                active_bands=self.active_bands,
                radial_cutoffs=self.radial_cutoffs,
                log_scale=self.freq_log_scale,
            )
        else:
            self.frequency_branch = None

        # 3. Build Fusion or Single-Branch Projection
        if self.branch_mode == "both":
            self.fusion = SpatialFrequencyFusion(
                spatial_dim=self.spatial_feature_dim,
                freq_dim=self.freq_dim,
                fused_dim=self.hidden_dim,
                fusion_type=self.fusion_type,
            )
            self.feature_dim = self.hidden_dim
            self.single_branch_proj = nn.Identity()
        elif self.branch_mode == "spatial_only":
            self.fusion = None
            self.single_branch_proj = nn.Sequential(
                nn.Dropout(p=self.dropout_rate),
                nn.Linear(self.spatial_feature_dim, self.hidden_dim),
                nn.BatchNorm1d(self.hidden_dim),
                nn.ReLU(inplace=True),
            )
            self.feature_dim = self.hidden_dim
        else:  # frequency_only
            self.fusion = None
            self.single_branch_proj = nn.Sequential(
                nn.Dropout(p=self.dropout_rate),
                nn.Linear(self.freq_dim, self.hidden_dim),
                nn.BatchNorm1d(self.hidden_dim),
                nn.ReLU(inplace=True),
            )
            self.feature_dim = self.hidden_dim
            # Point Grad-CAM to the last conv block of the frequency encoder
            assert self.frequency_branch is not None
            self._gradcam_layer = self.frequency_branch.encoder[2]

        # 4. 2-Class Classification Head producing [logit_real, logit_fake]
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate * 0.5),
            nn.Linear(self.hidden_dim, 2),
        )

    @property
    def temperature(self) -> float:
        """Current positive temperature scaling scalar T."""
        return float(torch.exp(self.log_temperature).item())

    def set_temperature(self, temp: float) -> None:
        """Set calibration temperature scalar T > 0."""
        if temp <= 0.0:
            raise ValueError(f"Temperature must be > 0, got {temp}")
        with torch.no_grad():
            self.log_temperature.fill_(math.log(float(temp)))

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "DeepfakeDetector":
        """Instantiate DeepfakeDetector / SFR-Net from configuration dictionary."""
        m_cfg = config.get("model", {})
        variant = str(m_cfg.get("variant", "")).lower()
        if variant in SUPPORTED_MODEL_VARIANTS and variant != "sfr_net":
            return build_model_variant(variant, config)

        freq_cfg = m_cfg.get("frequency", {})
        cutoffs = freq_cfg.get("radial_cutoffs", [0.25, 0.60])
        return cls(
            backbone_name=m_cfg.get("backbone", "resnet18"),
            pretrained=m_cfg.get("pretrained", True),
            dropout=m_cfg.get("dropout", 0.3),
            hidden_dim=m_cfg.get("hidden_dim", 256),
            freeze_backbone=m_cfg.get("freeze_backbone", False),
            branch_mode=m_cfg.get("branch_mode", "both"),
            fusion_type=m_cfg.get("fusion_type", "attention"),
            freq_dim=freq_cfg.get("feature_dim", 128),
            active_bands=freq_cfg.get("active_bands", ["low", "mid", "high"]),
            radial_cutoffs=(float(cutoffs[0]), float(cutoffs[1])),
            freq_log_scale=freq_cfg.get("log_scale", True),
            temperature=m_cfg.get("temperature", 1.0),
        )

    def _build_backbone(
        self, name: str, pretrained: bool
    ) -> Tuple[nn.Module, int, nn.Module]:
        """Construct spatial feature extractor, returning (module, feature_dim, gradcam_layer)."""
        if name == "lightweight_cnn":
            net = LightweightCNNBackbone()
            return net, net.out_features, net.block4

        if name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            try:
                base = models.resnet18(weights=weights)
            except Exception as exc:
                logger.warning("Could not load pretrained resnet18 weights (%s); random init.", exc)
                base = models.resnet18(weights=None)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            return base, feat_dim, base.layer4[-1]

        if name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            try:
                base = models.resnet50(weights=weights)
            except Exception as exc:
                logger.warning("Could not load pretrained resnet50 weights (%s); random init.", exc)
                base = models.resnet50(weights=None)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            return base, feat_dim, base.layer4[-1]

        if name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            try:
                base = models.efficientnet_b0(weights=weights)
            except Exception as exc:
                logger.warning("Could not load pretrained efficientnet_b0 weights (%s); random init.", exc)
                base = models.efficientnet_b0(weights=None)
            feat_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
            return base, feat_dim, base.features[-1]

        raise ValueError(f"Unknown backbone: {name}")

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return target convolutional layer for Grad-CAM activation mapping."""
        assert self._gradcam_layer is not None
        return self._gradcam_layer

    def _encode_branches(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Compute fused features along with individual spatial/frequency embeddings and weights.
        """
        if self.branch_mode == "spatial_only":
            f_s = self.backbone(x)
            fused = self.single_branch_proj(f_s)
            return fused, f_s, None, None

        if self.branch_mode == "frequency_only":
            f_f = self.frequency_branch(x)
            fused = self.single_branch_proj(f_f)
            return fused, None, f_f, None

        f_s = self.backbone(x)
        f_f = self.frequency_branch(x)
        assert self.fusion is not None
        fused, weights = self.fusion(f_s, f_f)
        return fused, f_s, f_f, weights

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract penultimate fused feature embeddings of shape (B, hidden_dim)."""
        fused, _, _, _ = self._encode_branches(x)
        return fused

    @staticmethod
    def compute_predictive_entropy(probs_2c: torch.Tensor) -> torch.Tensor:
        """
        Compute normalized binary Shannon entropy H(p) / ln(2) in [0.0, 1.0] of shape (B, 1).
        0.0 indicates complete certainty; 1.0 indicates maximum uncertainty (p = [0.5, 0.5]).
        """
        clamped = torch.clamp(probs_2c, min=1e-7, max=1.0 - 1e-7)
        entropy = -torch.sum(clamped * torch.log(clamped), dim=1, keepdim=True)
        normalized_entropy = entropy / math.log(2.0)
        return torch.clamp(normalized_entropy, 0.0, 1.0)

    def forward(
        self, x: torch.Tensor, return_dict: bool = False
    ) -> Union[torch.Tensor, ModelOutput]:
        """
        Forward pass through spatial/frequency branches, fusion module, and classifier head.

        Args:
            x: Normalized RGB input tensor of shape (B, 3, H, W).
            return_dict: If True, returns rich ModelOutput dataclass.
                         If False, returns effective binary logit (z_fake - z_real) / T of shape (B, 1).
        """
        fused, f_s, f_f, fusion_weights = self._encode_branches(x)
        raw_logits_2c = self.classifier(fused)
        temp = torch.exp(self.log_temperature).clamp(min=1e-3, max=100.0)
        scaled_logits_2c = raw_logits_2c / temp

        # Effective scalar logit for class 1 (Fake): z_1 - z_0
        # Note: sigmoid(z_1 - z_0) is mathematically identical to softmax([z_0, z_1])[1]
        binary_logit = (scaled_logits_2c[:, 1:2] - scaled_logits_2c[:, 0:1])

        if return_dict:
            probs_2c = F.softmax(scaled_logits_2c, dim=1)
            prob_fake = probs_2c[:, 1:2]
            entropy = self.compute_predictive_entropy(probs_2c)
            return ModelOutput(
                logits=binary_logit,
                probabilities=prob_fake,
                features=fused,
                logits_2c=scaled_logits_2c,
                probs_2c=probs_2c,
                predictive_entropy=entropy,
                spatial_features=f_s,
                frequency_features=f_f,
                fusion_weights=fusion_weights,
            )

        return binary_logit

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute calibrated manipulation probabilities P(Fake) in [0.0, 1.0] of shape (B, 1)."""
        out = self.forward(x, return_dict=True)
        assert isinstance(out, ModelOutput)
        return out.probabilities

    def calibrate_temperature(
        self, val_loader: Any, device: Union[str, torch.device] = "cpu", max_iter: int = 50
    ) -> float:
        """
        Optimize post-hoc temperature scaling scalar T on validation set logits
        by minimizing Negative Log-Likelihood (Cross-Entropy).
        """
        self.eval()
        self.to(device)
        all_logits_2c: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []

        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, dict):
                    images = batch["image"].to(device)
                    labels = batch["label"].to(device).long().view(-1)
                else:
                    images = batch[0].to(device)
                    labels = batch[1].to(device).long().view(-1)
                fused, _, _, _ = self._encode_branches(images)
                raw_2c = self.classifier(fused)
                all_logits_2c.append(raw_2c)
                all_labels.append(labels)

        if not all_logits_2c:
            return self.temperature

        logits_cat = torch.cat(all_logits_2c, dim=0)
        labels_cat = torch.cat(all_labels, dim=0)
        if torch.unique(labels_cat).numel() < 2:
            logger.warning("Skipping temperature calibration: validation set has fewer than 2 classes.")
            return self.temperature

        self.log_temperature.requires_grad_(True)
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            t = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
            loss = F.cross_entropy(logits_cat / t, labels_cat)
            loss.backward()
            return loss

        optimizer.step(_closure)
        with torch.no_grad():
            self.log_temperature.clamp_(min=math.log(0.05), max=math.log(20.0))
        self.log_temperature.requires_grad_(False)
        return self.temperature

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total number of (trainable) parameters in the model."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


# Alias for research clarity
SFRNet = DeepfakeDetector


# ==============================================================================
# Phase 6: Research Baselines Factory (Baselines A, B, C, D & SFR-Net)
# ==============================================================================


def build_model_variant(variant_name: str, config: Optional[Dict[str, Any]] = None) -> DeepfakeDetector:
    """
    Construct a specific research baseline or the proposed SFR-Net model under consistent
    hyperparameter conventions:
      - 'baseline_a_resnet': Standard ResNet-18 RGB classifier (spatial_only).
      - 'baseline_b_efficientnet': Standard EfficientNet-B0 RGB classifier (spatial_only).
      - 'baseline_c_frequency': 2D DCT Frequency-only classifier (frequency_only).
      - 'baseline_d_fusion_no_rob': Spatial-Frequency fusion (both branches).
      - 'sfr_net': Proposed Spatial-Frequency Robustness Network (both branches).
    """
    cfg = config or {}
    m_cfg = cfg.get("model", {})
    freq_cfg = m_cfg.get("frequency", {})
    cutoffs = freq_cfg.get("radial_cutoffs", [0.25, 0.60])

    common_kwargs = {
        "pretrained": bool(m_cfg.get("pretrained", True)),
        "dropout": float(m_cfg.get("dropout", 0.3)),
        "hidden_dim": int(m_cfg.get("hidden_dim", 256)),
        "freeze_backbone": bool(m_cfg.get("freeze_backbone", False)),
        "freq_dim": int(freq_cfg.get("feature_dim", 128)),
        "active_bands": freq_cfg.get("active_bands", ["low", "mid", "high"]),
        "radial_cutoffs": (float(cutoffs[0]), float(cutoffs[1])),
        "freq_log_scale": bool(freq_cfg.get("log_scale", True)),
        "temperature": float(m_cfg.get("temperature", 1.0)),
    }

    v = variant_name.lower()
    if v == "baseline_a_resnet":
        return DeepfakeDetector(
            backbone_name="resnet18",
            branch_mode="spatial_only",
            fusion_type="concat",
            **common_kwargs,
        )
    if v == "baseline_b_efficientnet":
        return DeepfakeDetector(
            backbone_name="efficientnet_b0",
            branch_mode="spatial_only",
            fusion_type="concat",
            **common_kwargs,
        )
    if v == "baseline_c_frequency":
        return DeepfakeDetector(
            backbone_name="lightweight_cnn",
            branch_mode="frequency_only",
            fusion_type="concat",
            **common_kwargs,
        )
    if v in ("baseline_d_fusion_no_rob", "sfr_net"):
        return DeepfakeDetector(
            backbone_name=m_cfg.get("backbone", "resnet18"),
            branch_mode=m_cfg.get("branch_mode", "both"),
            fusion_type=m_cfg.get("fusion_type", "attention"),
            **common_kwargs,
        )

    raise ValueError(
        f"Unknown model variant '{variant_name}'. Supported: {SUPPORTED_MODEL_VARIANTS}"
    )


# ==============================================================================
# Checkpoint Serialization
# ==============================================================================


def _to_safe_primitives(obj: Any) -> Any:
    """
    Convert nested metadata structures into pure Python primitives (str, int, float,
    bool, None, list, dict) so saved checkpoints load cleanly with `weights_only=True`.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_safe_primitives(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_safe_primitives(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _to_safe_primitives(obj.tolist())
        except Exception:
            pass
    return str(obj)


def save_checkpoint(
    model: DeepfakeDetector,
    checkpoint_path: Union[str, Path],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save model state, SFR-Net architecture configuration, optimizer state, and metrics."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "backbone_name": str(model.backbone_name),
        "branch_mode": str(model.branch_mode),
        "fusion_type": str(model.fusion_type),
        "dropout": float(model.dropout_rate),
        "hidden_dim": int(model.hidden_dim),
        "freq_dim": int(model.freq_dim),
        "active_bands": [str(b) for b in model.active_bands],
        "radial_cutoffs": [float(c) for c in model.radial_cutoffs],
        "freq_log_scale": bool(model.freq_log_scale),
        "temperature": float(model.temperature),
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "metrics": _to_safe_primitives(metrics or {}),
        "config": _to_safe_primitives(config or {}),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = _to_safe_primitives(scheduler.state_dict())

    torch.save(payload, path)
    logger.info("Saved model checkpoint to %s (epoch %d)", path, epoch)
    return path


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> Tuple[DeepfakeDetector, Dict[str, Any]]:
    """
    Safely load a saved SFR-Net / DeepfakeDetector model and its metadata from disk
    using `weights_only=True` to prevent arbitrary pickle code execution.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    if not path.is_file():
        raise ValueError(f"Checkpoint path is not a file: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint format (missing 'model_state_dict'): {path}")

    backbone_name = str(checkpoint.get("backbone_name", "resnet18"))
    branch_mode = str(checkpoint.get("branch_mode", "both"))
    fusion_type = str(checkpoint.get("fusion_type", "attention"))
    dropout = float(checkpoint.get("dropout", 0.3))
    hidden_dim = int(checkpoint.get("hidden_dim", 256))
    freq_dim = int(checkpoint.get("freq_dim", 128))
    active_bands = list(checkpoint.get("active_bands", ["low", "mid", "high"]))
    radial_cutoffs = tuple(checkpoint.get("radial_cutoffs", [0.25, 0.60]))
    freq_log_scale = bool(checkpoint.get("freq_log_scale", True))
    temperature = float(checkpoint.get("temperature", 1.0))

    model = DeepfakeDetector(
        backbone_name=backbone_name,
        pretrained=False,
        dropout=dropout,
        hidden_dim=hidden_dim,
        branch_mode=branch_mode,
        fusion_type=fusion_type,
        freq_dim=freq_dim,
        active_bands=active_bands,
        radial_cutoffs=(float(radial_cutoffs[0]), float(radial_cutoffs[1])),
        freq_log_scale=freq_log_scale,
        temperature=temperature,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    model.to(device)
    model.eval()

    metadata = {
        "epoch": int(checkpoint.get("epoch", 0)),
        "metrics": checkpoint.get("metrics", {}),
        "backbone_name": backbone_name,
        "branch_mode": branch_mode,
        "fusion_type": fusion_type,
        "active_bands": active_bands,
        "temperature": model.temperature,
        "config": checkpoint.get("config", {}),
        "optimizer_state_dict": checkpoint.get("optimizer_state_dict"),
        "scheduler_state_dict": checkpoint.get("scheduler_state_dict"),
    }
    return model, metadata
