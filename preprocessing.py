"""
DeepfakeGuard-X: Input Processing, Face Preprocessing, 2D DCT Frequency Analysis,
and Perceptual Hashing Module.

Provides consistent image and video preprocessing for both training and inference:
- Configuration loading and schema validation
- Robust image loading and validation
- Configurable video frame sampling (uniform, target FPS, first-N)
- Face detection and margin-expanded cropping
- 2D Discrete Cosine Transform (DCT-II) and configurable low/mid/high radial band extraction
- Perceptual image hashing for near-duplicate leakage detection
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

logger = logging.getLogger(__name__)

VALID_FREQUENCY_BANDS = ("low", "mid", "high")
VALID_FACE_DETECTORS = ("haar", "dnn", "none")
VALID_VIDEO_STRATEGIES = ("uniform", "fps", "first_n")


def load_config(config_path: Union[str, Path] = "config/config.yaml") -> Dict[str, Any]:
    """Load and validate YAML configuration file into a dictionary."""
    path = Path(config_path)
    if not path.exists():
        # Only fall back to package-relative default when the default relative path was requested
        if str(config_path) == "config/config.yaml":
            alt_path = Path(__file__).resolve().parent / "config" / "config.yaml"
            if alt_path.exists():
                path = alt_path
            else:
                raise FileNotFoundError(f"Configuration file not found at: {config_path}")
        else:
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    validate_config(config)
    return config


def validate_config(config: Dict[str, Any]) -> None:
    """Validate required sections and parameter ranges in the configuration dictionary."""
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a dictionary.")

    for required_section in ("project", "preprocessing", "model", "training", "evaluation"):
        if required_section not in config or not isinstance(config[required_section], dict):
            raise ValueError(f"Configuration is missing required section: '{required_section}'")

    img_size = int(config["preprocessing"].get("image_size", 224))
    if img_size < 32:
        raise ValueError(f"preprocessing.image_size must be >= 32, got {img_size}")

    fd_cfg = config["preprocessing"].get("face_detector", {})
    if fd_cfg:
        fd_method = str(fd_cfg.get("method", "haar")).lower()
        if fd_method not in VALID_FACE_DETECTORS:
            raise ValueError(
                f"preprocessing.face_detector.method must be one of {VALID_FACE_DETECTORS}, got '{fd_method}'"
            )

    vid_cfg = config["preprocessing"].get("video", {})
    if vid_cfg:
        v_strat = str(vid_cfg.get("sampling_strategy", "uniform")).lower()
        if v_strat not in VALID_VIDEO_STRATEGIES:
            raise ValueError(
                f"preprocessing.video.sampling_strategy must be one of {VALID_VIDEO_STRATEGIES}, got '{v_strat}'"
            )

    thresh = float(config["evaluation"].get("classification_threshold", 0.5))
    if not (0.0 < thresh < 1.0):
        raise ValueError(f"evaluation.classification_threshold must be in (0, 1), got {thresh}")

    m_cfg = config.get("model", {})
    dropout = float(m_cfg.get("dropout", 0.3))
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"model.dropout must be in [0.0, 1.0), got {dropout}")

    unc_cfg = m_cfg.get("uncertainty", {})
    if unc_cfg:
        min_conf = float(unc_cfg.get("min_confidence", 0.55))
        max_ent = float(unc_cfg.get("max_entropy", 0.95))
        if not (0.5 <= min_conf <= 1.0):
            raise ValueError(f"model.uncertainty.min_confidence must be in [0.5, 1.0], got {min_conf}")
        if not (0.0 < max_ent <= 1.0):
            raise ValueError(f"model.uncertainty.max_entropy must be in (0.0, 1.0], got {max_ent}")

    freq_cfg = m_cfg.get("frequency", {})
    if freq_cfg:
        bands = freq_cfg.get("active_bands", ["low", "mid", "high"])
        if not bands or not set(bands).issubset(set(VALID_FREQUENCY_BANDS)):
            raise ValueError(
                f"model.frequency.active_bands must be a non-empty subset of {VALID_FREQUENCY_BANDS}, got {bands}"
            )
        cutoffs = freq_cfg.get("radial_cutoffs", [0.25, 0.60])
        if len(cutoffs) != 2 or not (0.0 < float(cutoffs[0]) < float(cutoffs[1]) < 1.0):
            raise ValueError(
                f"model.frequency.radial_cutoffs must satisfy 0 < r_low < r_high < 1, got {cutoffs}"
            )

    t_cfg = config.get("training", {})
    if int(t_cfg.get("epochs", 1)) < 1:
        raise ValueError(f"training.epochs must be >= 1, got {t_cfg.get('epochs')}")
    if int(t_cfg.get("batch_size", 16)) < 1:
        raise ValueError(f"training.batch_size must be >= 1, got {t_cfg.get('batch_size')}")
    if float(t_cfg.get("learning_rate", 1e-4)) <= 0.0:
        raise ValueError(f"training.learning_rate must be > 0, got {t_cfg.get('learning_rate')}")

    split_ratios = config.get("dataset", {}).get("split_ratios", {})
    if split_ratios:
        r_sum = sum(float(split_ratios.get(k, 0.0)) for k in ("train", "val", "test"))
        if not np.isclose(r_sum, 1.0, atol=1e-3):
            raise ValueError(f"dataset.split_ratios must sum to 1.0, got {r_sum:.4f}")



# ==============================================================================
# 2D Discrete Cosine Transform (DCT) & Configurable Band Filtering
# ==============================================================================


def rgb_to_grayscale(rgb_image: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image (H, W, 3) to float32 grayscale luminance in [0, 1]."""
    validate_rgb_array(rgb_image)
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    return gray.astype(np.float32) / 255.0


def compute_2d_dct(gray_image: np.ndarray) -> np.ndarray:
    """
    Compute the 2D Discrete Cosine Transform (DCT-II) of a 2D grayscale float32 image.
    """
    if gray_image.ndim != 2:
        raise ValueError(f"compute_2d_dct expects a 2D grayscale array, got shape {gray_image.shape}")
    h, w = gray_image.shape
    # OpenCV cv2.dct requires even dimensions; pad by 1 pixel if odd and slice back
    pad_h = h % 2
    pad_w = w % 2
    work = gray_image.astype(np.float32)
    if pad_h or pad_w:
        work = np.pad(work, ((0, pad_h), (0, pad_w)), mode="reflect")
    dct_coeff = cv2.dct(work)
    return dct_coeff[:h, :w]


def build_frequency_band_masks(
    height: int,
    width: int,
    radial_cutoffs: Tuple[float, float] = (0.25, 0.60),
) -> Dict[str, np.ndarray]:
    """
    Construct disjoint 2D radial frequency masks for 'low', 'mid', and 'high' bands.
    Normalized radial coordinate r(u, v) = sqrt((u/H)^2 + (v/W)^2) / sqrt(2) in [0, 1].
    """
    r_low, r_high = float(radial_cutoffs[0]), float(radial_cutoffs[1])
    if not (0.0 < r_low < r_high < 1.0):
        raise ValueError(f"radial_cutoffs must satisfy 0 < r_low < r_high < 1, got {radial_cutoffs}")

    u = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    v = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    radius = np.sqrt(u**2 + v**2) / np.sqrt(2.0)

    low_mask = (radius <= r_low).astype(np.float32)
    mid_mask = ((radius > r_low) & (radius <= r_high)).astype(np.float32)
    high_mask = (radius > r_high).astype(np.float32)

    return {"low": low_mask, "mid": mid_mask, "high": high_mask}


def extract_frequency_representation(
    rgb_image: np.ndarray,
    active_bands: Sequence[str] = ("low", "mid", "high"),
    radial_cutoffs: Tuple[float, float] = (0.25, 0.60),
    log_scale: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extract normalized 2D DCT frequency representation and per-band energy ratios
    from an RGB image without assuming manipulation is limited to high frequencies.

    Returns:
        Tuple of:
          - normalized_spectrum: 2D float32 array of shape (H, W) with zero mean and unit std.
          - band_stats: dict with 'low_energy_ratio', 'mid_energy_ratio', 'high_energy_ratio'.
    """
    gray = rgb_to_grayscale(rgb_image)
    dct_map = compute_2d_dct(gray)
    mag = np.abs(dct_map)
    if log_scale:
        mag = np.log1p(mag)

    h, w = mag.shape
    masks = build_frequency_band_masks(h, w, radial_cutoffs=radial_cutoffs)

    total_energy = float(np.sum(mag**2)) + 1e-8
    band_stats = {
        "low_energy_ratio": round(float(np.sum((mag * masks["low"]) ** 2) / total_energy), 4),
        "mid_energy_ratio": round(float(np.sum((mag * masks["mid"]) ** 2) / total_energy), 4),
        "high_energy_ratio": round(float(np.sum((mag * masks["high"]) ** 2) / total_energy), 4),
    }

    combined_mask = np.zeros((h, w), dtype=np.float32)
    for band in active_bands:
        b_key = band.lower()
        if b_key not in masks:
            raise ValueError(f"Unknown frequency band '{band}'. Valid: {VALID_FREQUENCY_BANDS}")
        combined_mask += masks[b_key]
    combined_mask = np.clip(combined_mask, 0.0, 1.0)

    filtered = mag * combined_mask
    mean_val = float(np.mean(filtered))
    std_val = float(np.std(filtered))
    normalized = (filtered - mean_val) / (std_val + 1e-6)
    return normalized.astype(np.float32), band_stats


def compute_perceptual_hash(rgb_image: np.ndarray, hash_size: int = 8) -> str:
    """
    Compute a 64-bit average perceptual hash (aHash) hex string of an RGB image
    for detecting near-duplicate images across dataset splits.
    """
    validate_rgb_array(rgb_image)
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    avg = float(resized.mean())
    bits = (resized >= avg).astype(np.uint8).flatten()
    bit_str = "".join(str(int(b)) for b in bits)
    return f"{int(bit_str, 2):0{hash_size * hash_size // 4}x}"


# ==============================================================================
# Face Detection & Image / Video Preprocessing
# ==============================================================================


@dataclass
class FaceDetectionResult:
    """Container for face detection and cropping output on a single image/frame."""

    face_crop: np.ndarray
    bbox: Optional[Tuple[int, int, int, int]]
    confidence: float
    face_detected: bool
    original_shape: Tuple[int, int]


@dataclass
class SampledFrame:
    """Container for an extracted and preprocessed video frame."""

    frame_index: int
    timestamp_sec: float
    original_rgb: np.ndarray
    face_result: FaceDetectionResult
    tensor: Optional[torch.Tensor] = None


class FaceDetector:
    """
    Modular face detector supporting OpenCV Haar Cascade and DNN detectors.
    Includes configurable bounding-box margin expansion to preserve deepfake
    blending boundaries around the jawline, cheeks, and forehead.
    """

    def __init__(
        self,
        method: str = "haar",
        confidence_threshold: float = 0.5,
        margin_ratio: float = 0.25,
        min_face_size: Tuple[int, int] = (40, 40),
        fallback_to_center_crop: bool = True,
    ) -> None:
        self.method = method.lower()
        if self.method not in VALID_FACE_DETECTORS:
            raise ValueError(
                f"Unsupported face detector method '{method}'. Supported: {VALID_FACE_DETECTORS}"
            )
        self.confidence_threshold = float(confidence_threshold)
        self.margin_ratio = float(margin_ratio)
        self.min_face_size = (int(min_face_size[0]), int(min_face_size[1]))
        self.fallback_to_center_crop = bool(fallback_to_center_crop)

        self._cascade_path: Optional[str] = None
        self._haar_cascade: Optional[cv2.CascadeClassifier] = None
        if self.method in ("haar", "dnn"):
            if self.method == "dnn":
                logger.warning(
                    "OpenCV DNN face detector weights are not bundled; falling back to Haar cascade."
                )
            candidate_paths = [
                "/usr/share/opencv5/haarcascades/haarcascade_frontalface_default.xml",
                "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
                "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
            ]
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                candidate_paths.insert(0, cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

            for cp in candidate_paths:
                if cp and Path(cp).exists():
                    self._cascade_path = cp
                    break

    def _ensure_cascade_loaded(self) -> Optional[cv2.CascadeClassifier]:
        if self._haar_cascade is None and self._cascade_path:
            self._haar_cascade = cv2.CascadeClassifier(self._cascade_path)
        return self._haar_cascade

    def __getstate__(self) -> Dict[str, Any]:
        """Custom pickler excluding unpicklable C++ cv2.CascadeClassifier object."""
        state = self.__dict__.copy()
        state["_haar_cascade"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Custom unpickler restoring FaceDetector state across worker processes."""
        self.__dict__.update(state)
        self._haar_cascade = None

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "FaceDetector":
        """Instantiate FaceDetector from centralized configuration dictionary."""
        fd_cfg = config.get("preprocessing", {}).get("face_detector", {})
        min_size = fd_cfg.get("min_face_size", [40, 40])
        return cls(
            method=fd_cfg.get("method", "haar"),
            confidence_threshold=fd_cfg.get("confidence_threshold", 0.5),
            margin_ratio=fd_cfg.get("margin_ratio", 0.25),
            min_face_size=(min_size[0], min_size[1]),
            fallback_to_center_crop=fd_cfg.get("fallback_to_center_crop", True),
        )

    def _expand_bbox(
        self, x: int, y: int, w: int, h: int, img_w: int, img_h: int
    ) -> Tuple[int, int, int, int]:
        """Expand bounding box by margin_ratio while clamping to image boundaries."""
        margin_x = int(w * self.margin_ratio)
        margin_y = int(h * self.margin_ratio)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(img_w, x + w + margin_x)
        y2 = min(img_h, y + h + margin_y)
        return x1, y1, x2, y2

    @staticmethod
    def _center_square_crop(rgb_image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Extract central square crop from an RGB image."""
        h, w = rgb_image.shape[:2]
        side = min(h, w)
        y1 = (h - side) // 2
        x1 = (w - side) // 2
        y2 = y1 + side
        x2 = x1 + side
        return rgb_image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)

    def detect_and_crop(self, rgb_image: np.ndarray) -> FaceDetectionResult:
        """
        Detect the primary face in an RGB image and return the margin-expanded crop.
        """
        validate_rgb_array(rgb_image)
        img_h, img_w = rgb_image.shape[:2]

        if self.method == "none":
            crop, bbox = self._center_square_crop(rgb_image)
            return FaceDetectionResult(
                face_crop=crop,
                bbox=bbox,
                confidence=1.0,
                face_detected=True,
                original_shape=(img_h, img_w),
            )

        best_bbox: Optional[Tuple[int, int, int, int]] = None
        best_conf: float = 0.0

        cascade = self._ensure_cascade_loaded()
        if cascade is not None and not cascade.empty():
            gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
            gray = cv2.equalizeHist(gray)

            faces, _, level_weights = cascade.detectMultiScale3(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=self.min_face_size,
                outputRejectLevels=True,
            )

            if len(faces) > 0:
                areas = [w * h for (_, _, w, h) in faces]
                weights = (
                    [float(w) for w in level_weights.flatten()]
                    if level_weights is not None and len(level_weights) > 0
                    else [1.0] * len(faces)
                )
                confidences = [
                    min(1.0, max(0.1, 1.0 / (1.0 + np.exp(-0.5 * wt)))) for wt in weights
                ]
                valid_indices = [
                    idx for idx, conf in enumerate(confidences) if conf >= self.confidence_threshold
                ]
                if valid_indices:
                    best_idx = max(valid_indices, key=lambda idx: areas[idx])
                    x, y, w, h = [int(v) for v in faces[best_idx]]
                    best_bbox = self._expand_bbox(x, y, w, h, img_w, img_h)
                    best_conf = float(confidences[best_idx])

        if best_bbox is not None:
            x1, y1, x2, y2 = best_bbox
            face_crop = rgb_image[y1:y2, x1:x2].copy()
            if face_crop.size > 0:
                return FaceDetectionResult(
                    face_crop=face_crop,
                    bbox=best_bbox,
                    confidence=best_conf,
                    face_detected=True,
                    original_shape=(img_h, img_w),
                )

        if self.fallback_to_center_crop:
            crop, bbox = self._center_square_crop(rgb_image)
            return FaceDetectionResult(
                face_crop=crop,
                bbox=bbox,
                confidence=0.0,
                face_detected=False,
                original_shape=(img_h, img_w),
            )

        raise ValueError("No face detected in the input image and fallback_to_center_crop is False.")


def validate_rgb_array(image: Any) -> None:
    """Validate that an input is a valid non-empty 3-channel RGB numpy array."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image (H, W, 3), got shape {image.shape}")
    if image.shape[0] < 8 or image.shape[1] < 8:
        raise ValueError(f"Image dimensions too small: {image.shape[:2]} (minimum 8x8)")
    if image.size == 0 or not np.isfinite(image).all():
        raise ValueError("Image contains empty or non-finite pixel values.")


def load_rgb_image(source: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    """
    Load and validate an image from a file path, PIL Image, or numpy array into RGB uint8 format.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Image file is empty (0 bytes): {path}")

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            try:
                with Image.open(path) as pil_img:
                    rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
            except Image.DecompressionBombError as exc:
                raise ValueError(f"Image exceeds safe pixel limit (decompression bomb): {path}") from exc
            except Exception as exc:
                raise ValueError(f"Corrupted or unsupported image file: {path}") from exc
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(source, Image.Image):
        rgb = np.array(source.convert("RGB"), dtype=np.uint8)
    elif isinstance(source, np.ndarray):
        if source.size == 0 or (
            np.issubdtype(source.dtype, np.floating) and not np.isfinite(source).all()
        ):
            raise ValueError("Image array contains empty or non-finite (NaN/Inf) pixel values.")
        if source.ndim == 2:
            rgb = cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        elif source.ndim == 3 and source.shape[2] == 4:
            rgb = cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
        elif source.ndim == 3 and source.shape[2] == 3:
            rgb = source.copy()
        else:
            raise ValueError(f"Unsupported array shape for image: {source.shape}")

        if rgb.dtype != np.uint8:
            if np.issubdtype(rgb.dtype, np.floating):
                if rgb.max() <= 1.0 and rgb.min() >= 0.0:
                    rgb = (rgb * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    rgb = rgb.clip(0, 255).astype(np.uint8)
            else:
                rgb = rgb.clip(0, 255).astype(np.uint8)
    else:
        raise TypeError(f"Unsupported image input type: {type(source).__name__}")

    validate_rgb_array(rgb)
    return rgb


class ImagePreprocessor:
    """
    Unified image preprocessing pipeline for training and inference.
    Performs face detection, cropping, resizing, and tensor normalization.
    """

    def __init__(
        self,
        image_size: int = 224,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        face_detector: Optional[FaceDetector] = None,
    ) -> None:
        self.image_size = int(image_size)
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.face_detector = face_detector or FaceDetector()

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ImagePreprocessor":
        """Create ImagePreprocessor from configuration dictionary."""
        prep_cfg = config.get("preprocessing", {})
        norm_cfg = prep_cfg.get("normalization", {})
        detector = FaceDetector.from_config(config)
        return cls(
            image_size=prep_cfg.get("image_size", 224),
            mean=tuple(norm_cfg.get("mean", [0.485, 0.456, 0.406])),
            std=tuple(norm_cfg.get("std", [0.229, 0.224, 0.225])),
            face_detector=detector,
        )

    def resize_image(self, rgb_image: np.ndarray) -> np.ndarray:
        """Resize RGB image to (image_size, image_size) with appropriate interpolation."""
        validate_rgb_array(rgb_image)
        h, w = rgb_image.shape[:2]
        if h == self.image_size and w == self.image_size:
            return rgb_image.copy()
        interp = cv2.INTER_AREA if (h > self.image_size or w > self.image_size) else cv2.INTER_LINEAR
        return cv2.resize(rgb_image, (self.image_size, self.image_size), interpolation=interp)

    def to_tensor(self, rgb_image: np.ndarray) -> torch.Tensor:
        """Convert resized RGB uint8 image (H, W, 3) to normalized float32 tensor (3, H, W)."""
        resized = self.resize_image(rgb_image)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(chw)).float()

    def denormalize(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert normalized tensor (3, H, W) back to RGB uint8 numpy image (H, W, 3)."""
        if tensor.ndim == 4:
            tensor = tensor[0]
        arr = tensor.detach().cpu().numpy()
        hwc = np.transpose(arr, (1, 2, 0))
        rgb = (hwc * self.std + self.mean) * 255.0
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def process(
        self,
        source: Union[str, Path, np.ndarray, Image.Image],
        detect_face: bool = True,
    ) -> Tuple[torch.Tensor, FaceDetectionResult]:
        """Full preprocessing pipeline: load -> detect/crop face -> resize -> normalize tensor."""
        rgb = load_rgb_image(source)
        if detect_face:
            face_result = self.face_detector.detect_and_crop(rgb)
        else:
            face_result = FaceDetectionResult(
                face_crop=rgb,
                bbox=(0, 0, rgb.shape[1], rgb.shape[0]),
                confidence=1.0,
                face_detected=True,
                original_shape=rgb.shape[:2],
            )

        face_result.face_crop = self.resize_image(face_result.face_crop)
        tensor = self.to_tensor(face_result.face_crop)
        return tensor, face_result


class VideoProcessor:
    """
    Efficient video frame extractor and preprocessor.
    Samples frames selectively according to configured sampling strategy.
    """

    def __init__(
        self,
        preprocessor: Optional[ImagePreprocessor] = None,
        num_frames: int = 16,
        sampling_strategy: str = "uniform",
        sample_fps: float = 2.0,
    ) -> None:
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.num_frames = max(1, int(num_frames))
        self.sampling_strategy = sampling_strategy.lower()
        if self.sampling_strategy not in VALID_VIDEO_STRATEGIES:
            raise ValueError(
                f"Unsupported video sampling_strategy '{sampling_strategy}'. "
                f"Supported: {VALID_VIDEO_STRATEGIES}"
            )
        self.sample_fps = float(sample_fps)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "VideoProcessor":
        """Instantiate VideoProcessor from configuration dictionary."""
        vid_cfg = config.get("preprocessing", {}).get("video", {})
        preprocessor = ImagePreprocessor.from_config(config)
        return cls(
            preprocessor=preprocessor,
            num_frames=vid_cfg.get("num_frames", 16),
            sampling_strategy=vid_cfg.get("sampling_strategy", "uniform"),
            sample_fps=vid_cfg.get("sample_fps", 2.0),
        )

    def compute_frame_indices(
        self, total_frames: int, video_fps: float, num_frames: Optional[int] = None
    ) -> List[int]:
        """Compute list of frame indices to extract based on sampling strategy."""
        if total_frames <= 0:
            return []

        target_n = max(1, int(num_frames)) if num_frames is not None else self.num_frames

        if self.sampling_strategy == "first_n":
            count = min(total_frames, target_n)
            return list(range(count))

        if self.sampling_strategy == "fps" and video_fps > 0 and self.sample_fps > 0:
            step = max(1, int(round(video_fps / self.sample_fps)))
            indices = list(range(0, total_frames, step))
            return indices[:target_n]

        if total_frames <= target_n:
            return list(range(total_frames))
        indices = np.linspace(0, total_frames - 1, num=target_n, dtype=int).tolist()
        seen = set()
        unique_indices = []
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                unique_indices.append(int(idx))
        return unique_indices

    def process_video(
        self,
        video_path: Union[str, Path],
        detect_face: bool = True,
        num_frames: Optional[int] = None,
    ) -> List[SampledFrame]:
        """Extract sampled frames from a video file, detect faces, and preprocess into tensors."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file does not exist: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Video file is empty (0 bytes): {path}")

        target_n = max(1, int(num_frames)) if num_frames is not None else self.num_frames

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = float(cap.get(cv2.CAP_PROP_FPS))
            if video_fps <= 0 or np.isnan(video_fps):
                video_fps = 30.0

            target_indices = self.compute_frame_indices(
                total_frames, video_fps, num_frames=target_n
            )
            sampled_frames: List[SampledFrame] = []

            if target_indices:
                last_read_idx = -1
                for frame_idx in target_indices:
                    # Skip redundant seek when next target is sequential
                    if frame_idx != last_read_idx + 1:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    success, bgr_frame = cap.read()
                    last_read_idx = frame_idx
                    if not success or bgr_frame is None or bgr_frame.size == 0:
                        continue
                    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                    tensor, face_res = self.preprocessor.process(rgb_frame, detect_face=detect_face)
                    timestamp = float(frame_idx) / video_fps
                    sampled_frames.append(
                        SampledFrame(
                            frame_index=int(frame_idx),
                            timestamp_sec=round(timestamp, 3),
                            original_rgb=rgb_frame,
                            face_result=face_res,
                            tensor=tensor,
                        )
                    )
            else:
                frame_idx = 0
                while len(sampled_frames) < target_n:
                    success, bgr_frame = cap.read()
                    if not success or bgr_frame is None or bgr_frame.size == 0:
                        break
                    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                    tensor, face_res = self.preprocessor.process(rgb_frame, detect_face=detect_face)
                    timestamp = float(frame_idx) / video_fps
                    sampled_frames.append(
                        SampledFrame(
                            frame_index=frame_idx,
                            timestamp_sec=round(timestamp, 3),
                            original_rgb=rgb_frame,
                            face_result=face_res,
                            tensor=tensor,
                        )
                    )
                    frame_idx += 1
        finally:
            cap.release()

        if not sampled_frames:
            raise ValueError(f"Could not extract any valid frames from video: {path}")

        return sampled_frames
