"""
Optional Local Pretrained Modern-AI / Diffusion Detector for DeepfakeGuard-X.

Provides a lightweight, safetensors-only wrapper around a locally cached Hugging Face
image classifier (default: ``Ateeqq/ai-vs-human-image-detector``) to complement
SFR-Net on modern diffusion portraits and AI-generated avatars.

Design guarantees:
- Zero impact on core SFR-Net when disabled or when ``transformers`` is absent.
- Security-first loading: strictly ``use_safetensors=True`` and ``trust_remote_code=False``.
- Graceful fallback: returns ``None`` with a clear error message if unavailable offline.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_PRETRAINED_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"

_FAKE_LABEL_TOKENS = ("fake", "ai", "artificial", "deepfake", "synthetic", "generated", "spoof")
_REAL_LABEL_TOKENS = ("real", "hum", "human", "authentic", "realism", "genuine")


@dataclass
class PretrainedPrediction:
    """Structured probability output from the local pretrained AI-image detector."""

    model_id: str
    fake_probability: float
    real_probability: float
    raw_label_scores: Dict[str, float]


def resolve_fake_index(id2label: Dict[int, str]) -> int:
    """Identify the synthetic/AI class index from a Hugging Face ``id2label`` mapping."""
    if not id2label:
        raise ValueError("Model id2label mapping is empty.")
    normalized = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    for idx, name in normalized.items():
        if any(tok in name for tok in _FAKE_LABEL_TOKENS):
            return idx
    if len(normalized) == 2:
        for idx, name in normalized.items():
            if any(tok in name for tok in _REAL_LABEL_TOKENS):
                other = [k for k in normalized if k != idx]
                return other[0]
    raise ValueError(f"Could not identify fake/AI class in id2label={id2label!r}")


def combine_ensemble_probabilities(
    sfr_fake_prob: float,
    pretrained_fake_prob: float,
    ensemble_weight: float = 0.5,
    threshold: float = 0.5,
    allow_abstention: bool = True,
    min_confidence: float = 0.55,
    max_entropy: float = 0.95,
    fusion_strategy: str = "weighted_average",
) -> Dict[str, object]:
    """
    Combine SFR-Net and pretrained modern-AI fake probabilities cleanly.

    Args:
        sfr_fake_prob: SFR-Net ``P(Fake)`` in ``[0, 1]``.
        pretrained_fake_prob: Pretrained detector ``P(Fake)`` in ``[0, 1]``.
        ensemble_weight: Weight assigned to the pretrained modern-AI detector in ``[0, 1]``
            when ``fusion_strategy == "weighted_average"``.
        threshold: Binary classification cutoff in ``(0, 1)``.
        allow_abstention: If True, return ``"UNCERTAIN"`` when confidence is low or entropy is high.
        min_confidence: Minimum confidence required to avoid abstention.
        max_entropy: Maximum normalized Shannon entropy allowed before abstention.
        fusion_strategy: ``"weighted_average"`` or ``"specialist_max"``. ``"specialist_max"``
            takes ``max(p_sfr, p_pretrained)`` so complementary GAN and modern-AI/avatar
            specialists do not dilute each other into ~50% ``UNCERTAIN`` predictions.

    Returns:
        Dictionary with ``fake_probability``, ``real_probability``, ``confidence_score``,
        ``predictive_entropy``, ``raw_binary_label``, ``prediction_label``, and ``is_uncertain``.
    """
    w = float(min(max(ensemble_weight, 0.0), 1.0))
    p_sfr = float(min(max(sfr_fake_prob, 0.0), 1.0))
    p_pre = float(min(max(pretrained_fake_prob, 0.0), 1.0))

    if fusion_strategy == "specialist_max":
        p_fake = max(p_sfr, p_pre)
    elif fusion_strategy == "weighted_average":
        p_fake = float(min(max((1.0 - w) * p_sfr + w * p_pre, 0.0), 1.0))
    else:
        raise ValueError(f"Unsupported fusion_strategy: {fusion_strategy!r}")
    p_real = 1.0 - p_fake
    confidence = max(p_fake, p_real)

    eps = 1e-12
    pf_c = min(max(p_fake, eps), 1.0 - eps)
    pr_c = 1.0 - pf_c
    entropy = float(-(pf_c * math.log(pf_c) + pr_c * math.log(pr_c)) / math.log(2.0))
    entropy = float(min(max(entropy, 0.0), 1.0))

    raw_label = "FAKE" if p_fake >= threshold else "REAL"
    is_uncertain = bool(allow_abstention and (confidence < min_confidence or entropy > max_entropy))
    verdict = "UNCERTAIN" if is_uncertain else raw_label

    return {
        "fake_probability": p_fake,
        "real_probability": p_real,
        "confidence_score": confidence,
        "predictive_entropy": entropy,
        "raw_binary_label": raw_label,
        "prediction_label": verdict,
        "is_uncertain": is_uncertain,
    }


class PretrainedAIDetector:
    """
    Safe local wrapper around a Hugging Face ``AutoModelForImageClassification``
    detector using ``safetensors`` weights.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_PRETRAINED_MODEL_ID,
        device: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise ImportError(
                "Pretrained modern-AI ensemble requires `transformers` and `safetensors`. "
                "Install them with: pip install transformers safetensors"
            ) from exc

        self.model_id = model_id
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = AutoImageProcessor.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        self.model = AutoModelForImageClassification.from_pretrained(
            model_id,
            use_safetensors=True,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        self.model.to(self.device)
        self.model.eval()
        self.fake_idx = resolve_fake_index(self.model.config.id2label)
        logger.info(
            "Loaded pretrained modern-AI detector '%s' on %s (fake_idx=%d, id2label=%s)",
            model_id,
            self.device,
            self.fake_idx,
            self.model.config.id2label,
        )

    def predict_rgb(self, rgb_image: np.ndarray) -> PretrainedPrediction:
        """Run inference on an RGB ``uint8`` numpy array ``(H, W, 3)``."""
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H, W, 3), got {rgb_image.shape}")

        pil_img = Image.fromarray(rgb_image.astype(np.uint8), mode="RGB")
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self._torch.no_grad():
            logits = self.model(**inputs).logits
            probs = self._torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()

        id2label = self.model.config.id2label
        raw_scores = {str(id2label[i]): float(p) for i, p in enumerate(probs)}
        p_fake = float(probs[self.fake_idx])
        p_real = float(max(0.0, min(1.0, 1.0 - p_fake)))
        return PretrainedPrediction(
            model_id=self.model_id,
            fake_probability=p_fake,
            real_probability=p_real,
            raw_label_scores=raw_scores,
        )


def is_pretrained_cached(model_id: str = DEFAULT_PRETRAINED_MODEL_ID) -> Tuple[bool, Optional[str]]:
    """Check whether ``model_id`` is already available in the local Hugging Face cache."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=model_id, filename="model.safetensors")
        return (isinstance(cached, str), cached if isinstance(cached, str) else None)
    except Exception:
        return False, None
