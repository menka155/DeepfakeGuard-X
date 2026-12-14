"""
DeepfakeGuard-X: Research-Demo Streamlit Interface for SFR-Net.

Features:
- Image & Video Upload with safe validation and EXIF orientation handling
- Configurable SFR-Net & Baseline Architecture selection (Spatial, Frequency, Fusion)
- Real/Fake Probabilities, Confidence Visualization, Predictive Entropy, and Uncertainty Abstention
- 4-Panel Explainability: Input + Face Box, Face Crop, Spatial Grad-CAM, and 2D DCT Frequency Spectrum
- Frame-Level Video Timeline, Processing Runtime, Interactive Grad-CAM / 2D DCT Gallery, and Aggregated Video-Level Prediction
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from inference import EXPLAINABILITY_DISCLAIMER, DeepfakeInferenceEngine
from model import SUPPORTED_BACKBONES, SUPPORTED_BRANCH_MODES, SUPPORTED_FUSION_TYPES
from preprocessing import load_config
from pretrained_detector import (
    DEFAULT_PRETRAINED_MODEL_ID,
    PretrainedAIDetector,
    combine_ensemble_probabilities,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ALLOWED_CHECKPOINT_EXTENSIONS = {".pt", ".pth"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DETECTION_MODES = (
    "SFR-Net + Modern AI Ensemble",
    "SFR-Net Only (Recommended — Custom Spatial-Frequency)",
    "Modern AI Detector Only (SigLIP)",
)


def _default_checkpoint_path(base_dir: Path = PROJECT_ROOT) -> str:
    """Return the best available default checkpoint path relative to project root."""
    candidates = [
        "outputs/checkpoints/best_model_upgraded.pt",
        "outputs/checkpoints/best_model.pt",
        "checkpoints/best_model.pt",
    ]
    for rel in candidates:
        if (base_dir / rel).is_file():
            return rel
    return candidates[0]


def _resolve_safe_checkpoint_path(
    raw_path: str,
    base_dir: Path = PROJECT_ROOT,
) -> Tuple[Optional[Path], Optional[str]]:
    """
    Validate and resolve a user-supplied checkpoint path.

    Returns:
        (resolved_file_path_or_None, error_message_or_None)
        - Empty input returns (None, None) for uncalibrated preview mode.
        - Missing file within workspace returns (None, None) so the UI shows a preview warning.
        - Invalid characters, path traversal outside workspace, unsupported extensions,
          or directory targets return (None, descriptive_error_message).
    """
    cleaned = raw_path.strip()
    if not cleaned:
        return None, None

    if "\x00" in cleaned:
        return None, "Checkpoint path contains invalid null byte characters."

    candidate = Path(cleaned)
    root_resolved = base_dir.resolve()
    resolved = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()

    if not resolved.is_relative_to(root_resolved):
        return (
            None,
            f"Checkpoint path must reside within the project directory (`{root_resolved}`).",
        )

    if resolved.suffix.lower() not in ALLOWED_CHECKPOINT_EXTENSIONS:
        return (
            None,
            f"Unsupported checkpoint extension `{resolved.suffix or '(none)'}`. "
            f"Expected one of: {sorted(ALLOWED_CHECKPOINT_EXTENSIONS)}.",
        )

    if resolved.is_dir():
        return None, f"Checkpoint path `{cleaned}` is a directory, not a model file."

    if not resolved.is_file():
        return None, None

    return resolved, None


def draw_bbox_on_image(rgb_image: np.ndarray, bbox: tuple | None, face_detected: bool) -> np.ndarray:
    """Draw detected face bounding box on a copy of the original RGB image."""
    canvas = rgb_image.copy()
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        color = (0, 220, 120) if face_detected else (255, 165, 0)
        thickness = max(2, int(min(canvas.shape[:2]) * 0.006))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
    return canvas


@st.cache_resource(show_spinner=False)
def get_inference_engine(
    backbone: str,
    branch_mode: str,
    fusion_type: str,
    active_bands: tuple,
    checkpoint_path: str,
    checkpoint_mtime: float,
    face_method: str,
) -> DeepfakeInferenceEngine:
    """Initialize and cache the DeepfakeInferenceEngine (cache keys include checkpoint mtime)."""
    _ = checkpoint_mtime  # Used strictly to invalidate cache when a checkpoint file is updated
    config = load_config("config/config.yaml")
    config["model"]["backbone"] = backbone
    config["model"]["branch_mode"] = branch_mode
    config["model"]["fusion_type"] = fusion_type
    config["model"]["frequency"]["active_bands"] = list(active_bands)
    config["model"]["checkpoint_path"] = checkpoint_path
    config["preprocessing"]["face_detector"]["method"] = face_method
    return DeepfakeInferenceEngine(
        config=config,
        checkpoint_path=checkpoint_path or None,
        strict_checkpoint=bool(checkpoint_path),
    )


@st.cache_resource(show_spinner=False)
def get_pretrained_detector(model_id: str = DEFAULT_PRETRAINED_MODEL_ID) -> PretrainedAIDetector:
    """Lazily load and cache the local safetensors modern-AI detector."""
    return PretrainedAIDetector(model_id=model_id)


def render_app() -> None:
    st.set_page_config(
        page_title="DeepfakeGuard-X | SFR-Net Research Demo",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ DeepfakeGuard-X: SFR-Net Research Interface")
    st.subheader(
        "Spatial-Frequency Robustness Network for Cross-Generator Deepfake Detection"
    )

    st.info(
        "**Scientific & Forensic Disclaimer:** Predictions, confidence scores, predictive entropy, "
        "Grad-CAM heatmaps, and 2D DCT frequency spectra are statistical model estimates. "
        "They do **not** constitute definitive forensic proof of authenticity or manipulation."
    )

    with st.sidebar:
        st.header("🤖 Detection Mode")
        detection_mode = st.selectbox(
            "Inference Mode",
            options=list(DETECTION_MODES),
            index=1,
            help=(
                "SFR-Net Only uses your upgraded multi-source spatial-frequency checkpoint with lowest false positives. "
                "Ensemble optionally adds the local pretrained SigLIP detector."
            ),
        )
        ensemble_weight = 0.50
        ensemble_strategy = "specialist_max"
        if detection_mode == DETECTION_MODES[0]:
            strategy_choice = st.selectbox(
                "Ensemble Strategy",
                options=["Specialist Max (Recommended)", "Weighted Average"],
                index=0,
                help=(
                    "Specialist Max takes max(SFR-Net, Modern AI) so GAN fakes and modern AI avatars "
                    "are both caught cleanly without canceling out into UNCERTAIN."
                ),
            )
            ensemble_strategy = (
                "specialist_max" if strategy_choice.startswith("Specialist") else "weighted_average"
            )
            if ensemble_strategy == "weighted_average":
                ensemble_weight = st.slider(
                    "Modern AI Weight (Ensemble)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.50,
                    step=0.05,
                    help="0.0 = 100% SFR-Net, 0.50 = balanced average, 1.0 = 100% Modern AI SigLIP.",
                )

        st.divider()
        st.header("🔬 SFR-Net Architecture")

        branch_mode = st.selectbox(
            "Feature Branch Mode",
            options=list(SUPPORTED_BRANCH_MODES),
            index=0,
            help="'both' combines RGB spatial features with 2D DCT frequency representations.",
        )

        backbone = st.selectbox(
            "Spatial CNN Backbone",
            options=list(SUPPORTED_BACKBONES),
            index=1,
        )

        fusion_type = st.selectbox(
            "Spatial-Frequency Fusion",
            options=list(SUPPORTED_FUSION_TYPES),
            index=2,
            help="Mechanism used to combine spatial and frequency embeddings.",
        )

        active_bands = st.multiselect(
            "Active 2D DCT Frequency Bands",
            options=["low", "mid", "high"],
            default=["low", "mid", "high"],
        )
        if not active_bands:
            active_bands = ["low", "mid", "high"]

        checkpoint_path = st.text_input(
            "Checkpoint Path (.pt)",
            value=_default_checkpoint_path(),
            help="Relative path within project directory (leave empty for uncalibrated architecture preview).",
        )

        st.divider()
        st.header("⚖️ Decision & Uncertainty")
        threshold = st.slider(
            "Classification Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        allow_abstention = st.checkbox(
            "Enable Uncertainty Abstention ('UNCERTAIN')",
            value=True,
            help="Return UNCERTAIN when predictive entropy is high or confidence is near the boundary.",
        )
        face_method = st.selectbox(
            "Face Detector",
            options=["haar", "none"],
            index=0,
        )

        st.divider()
        st.header("🎞️ Video Sampling")
        num_frames = st.slider("Sampled Frames per Video", 4, 48, 12, step=2)
        aggregation_strategy = st.selectbox(
            "Video Aggregation Strategy",
            options=["mean", "median", "top_k", "max", "threshold_vote"],
            index=0,
        )
        require_faces = st.checkbox("Require Positively Detected Faces", value=False)

    resolved_ckpt, ckpt_err = _resolve_safe_checkpoint_path(checkpoint_path)
    if ckpt_err is not None:
        st.error(f"**Invalid Checkpoint Path:** {ckpt_err}")
        return

    ckpt_str = str(resolved_ckpt) if resolved_ckpt is not None else ""
    ckpt_mtime = float(resolved_ckpt.stat().st_mtime) if resolved_ckpt is not None else 0.0

    try:
        engine = get_inference_engine(
            backbone=backbone,
            branch_mode=branch_mode,
            fusion_type=fusion_type,
            active_bands=tuple(active_bands),
            checkpoint_path=ckpt_str,
            checkpoint_mtime=ckpt_mtime,
            face_method=face_method,
        )
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        st.error(
            f"**Failed to load checkpoint `{checkpoint_path}`:** {exc}\n\n"
            "Ensure the file is a valid SFR-Net checkpoint saved with `save_checkpoint` "
            "(arbitrary pickle payloads are blocked for security), or clear the path to preview an architecture."
        )
        return

    if not engine.is_checkpoint_loaded:
        st.warning(
            f"**Uncalibrated Architecture Preview:** No trained checkpoint was found at `{checkpoint_path or '(empty)'}`. "
            f"SFR-Net (`{backbone}`, `{branch_mode}`, `{fusion_type}`) is initialized with untrained weights "
            "for software verification. Integrate your dataset and train a checkpoint for calibrated inference."
        )
    else:
        loaded_meta = engine.checkpoint_metadata
        loaded_epoch = loaded_meta.get("epoch")
        epoch_txt = f", epoch={loaded_epoch}" if loaded_epoch is not None else ""
        st.success(
            f"Loaded trained checkpoint from `{checkpoint_path}` "
            f"(`backbone={engine.model.backbone_name}`, `branch={engine.model.branch_mode}`, "
            f"`fusion={engine.model.fusion_type}`, `bands={list(engine.model.active_bands)}`, "
            f"`T={engine.model.temperature:.3f}`{epoch_txt})."
        )
        mismatches = []
        if backbone != engine.model.backbone_name:
            mismatches.append(f"backbone (`{backbone}` vs `{engine.model.backbone_name}`)")
        if branch_mode != engine.model.branch_mode:
            mismatches.append(f"branch (`{branch_mode}` vs `{engine.model.branch_mode}`)")
        if fusion_type != engine.model.fusion_type:
            mismatches.append(f"fusion (`{fusion_type}` vs `{engine.model.fusion_type}`)")
        if set(active_bands) != set(engine.model.active_bands):
            mismatches.append(f"bands (`{list(active_bands)}` vs `{list(engine.model.active_bands)}`)")
        if mismatches:
            st.info(
                "Sidebar architecture overrides ("
                + ", ".join(mismatches)
                + ") are ignored while a saved checkpoint is loaded. Clear the Checkpoint Path to preview custom architectures."
            )

    tab_img, tab_vid = st.tabs(["🖼️ Image Spatial-Frequency Analysis", "🎬 Video Frame-Aggregated Analysis"])

    # ==========================================================================
    # Tab 1: Image Analysis
    # ==========================================================================
    with tab_img:
        uploaded_img = st.file_uploader(
            "Upload a facial image (JPG, PNG, WEBP, BMP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="image_uploader",
        )

        if uploaded_img is not None:
            try:
                with Image.open(uploaded_img) as raw_pil:
                    pil_image = ImageOps.exif_transpose(raw_pil).convert("RGB")
                    rgb_array = np.array(pil_image, dtype=np.uint8)
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
                st.error(f"Could not decode uploaded image: {exc}")
                rgb_array = None

            if rgb_array is not None:
                try:
                    with st.spinner("Running face extraction, SFR-Net forward pass, Grad-CAM, and 2D DCT analysis..."):
                        result = engine.predict_image(
                            rgb_array,
                            generate_gradcam=True,
                            generate_frequency_map=True,
                            threshold=threshold,
                            allow_abstention=allow_abstention,
                        )
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(f"Image analysis failed: {exc}")
                    result = None

                if result is not None:
                    use_pretrained = detection_mode != DETECTION_MODES[1]
                    pretrained_pred = None
                    pretrained_err: Optional[str] = None
                    if use_pretrained:
                        try:
                            with st.spinner("Running local pretrained Modern AI detector (SigLIP)..."):
                                pre_detector = get_pretrained_detector(DEFAULT_PRETRAINED_MODEL_ID)
                                pretrained_pred = pre_detector.predict_rgb(rgb_array)
                        except Exception as exc:
                            pretrained_err = str(exc)

                    if pretrained_err is not None:
                        st.warning(
                            f"Pretrained Modern AI detector unavailable (`{pretrained_err}`). "
                            "Showing custom SFR-Net prediction."
                        )

                    if pretrained_pred is not None:
                        eff_strategy = (
                            "weighted_average" if detection_mode == DETECTION_MODES[2] else ensemble_strategy
                        )
                        eff_weight = 1.0 if detection_mode == DETECTION_MODES[2] else ensemble_weight
                        combined = combine_ensemble_probabilities(
                            sfr_fake_prob=result.fake_probability,
                            pretrained_fake_prob=pretrained_pred.fake_probability,
                            ensemble_weight=eff_weight,
                            threshold=threshold,
                            allow_abstention=allow_abstention,
                            fusion_strategy=eff_strategy,
                        )
                        disp_label = str(combined["prediction_label"])
                        disp_raw = str(combined["raw_binary_label"])
                        disp_pfake = float(combined["fake_probability"])
                        disp_preal = float(combined["real_probability"])
                        disp_conf = float(combined["confidence_score"])
                        disp_ent = float(combined["predictive_entropy"])
                        disp_unc = bool(combined["is_uncertain"])
                    else:
                        disp_label = result.prediction_label
                        disp_raw = result.raw_binary_label
                        disp_pfake = result.fake_probability
                        disp_preal = result.real_probability
                        disp_conf = result.confidence_score
                        disp_ent = result.predictive_entropy
                        disp_unc = result.is_uncertain

                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Prediction Verdict", disp_label)
                    c2.metric("P(Fake) / P(Real)", f"{disp_pfake:.1%} / {disp_preal:.1%}")
                    c3.metric("Decision Confidence", f"{disp_conf:.1%}")
                    c4.metric("Predictive Entropy H(p)", f"{disp_ent:.3f}")
                    c5.metric(
                        "Uncertainty Status",
                        "⚠️ UNCERTAIN" if disp_unc else "✅ CONFIDENT",
                    )

                    if pretrained_pred is not None:
                        m1, m2, m3 = st.columns(3)
                        m1.metric("SFR-Net P(Fake) (Spatial+DCT)", f"{result.fake_probability:.1%}")
                        m2.metric("Modern AI SigLIP P(Fake)", f"{pretrained_pred.fake_probability:.1%}")
                        if detection_mode == DETECTION_MODES[2]:
                            weight_lbl = "100% Modern AI"
                        elif ensemble_strategy == "specialist_max":
                            weight_lbl = "Specialist Max (GAN ∪ AI)"
                        else:
                            weight_lbl = (
                                f"{int(round((1.0 - ensemble_weight) * 100))}% SFR-Net / "
                                f"{int(round(ensemble_weight * 100))}% Modern AI"
                            )
                        m3.metric("Ensemble Strategy", weight_lbl)

                    if disp_unc:
                        st.warning(
                            f"**High Predictive Uncertainty Detected:** Entropy = `{disp_ent:.3f}`, "
                            f"Confidence = `{disp_conf:.1%}` (Underlying binary score: `{disp_raw}`). "
                            "The detector abstains from making an unsupported binary claim."
                        )

                    st.divider()
                    v1, v2, v3, v4 = st.columns(4)
                    with v1:
                        st.markdown("#### 1. Input & Face Detection")
                        st.image(
                            draw_bbox_on_image(rgb_array, result.face_bbox, result.face_detected),
                            width="stretch",
                        )
                    with v2:
                        st.markdown("#### 2. Aligned Face Crop")
                        st.image(result.face_crop_rgb, width="stretch")
                    with v3:
                        st.markdown("#### 3. Spatial Grad-CAM")
                        if result.gradcam_overlay_rgb is not None:
                            st.image(result.gradcam_overlay_rgb, width="stretch")
                        else:
                            st.caption("Grad-CAM overlay unavailable.")
                    with v4:
                        st.markdown("#### 4. 2D DCT Spectrum")
                        if result.frequency_viz_rgb is not None:
                            st.image(result.frequency_viz_rgb, width="stretch")
                        else:
                            st.caption("2D DCT spectrum unavailable.")

                    if result.frequency_band_stats:
                        st.markdown("##### Spectral Energy Distribution & Branch Diagnostics")
                        b_cols = st.columns(4)
                        b_cols[0].metric(
                            "Low-Band Energy Ratio",
                            f"{result.frequency_band_stats.get('low_energy_ratio', 0.0):.2%}",
                        )
                        b_cols[1].metric(
                            "Mid-Band Energy Ratio",
                            f"{result.frequency_band_stats.get('mid_energy_ratio', 0.0):.2%}",
                        )
                        b_cols[2].metric(
                            "High-Band Energy Ratio",
                            f"{result.frequency_band_stats.get('high_energy_ratio', 0.0):.2%}",
                        )
                        if result.fusion_weights is not None:
                            b_cols[3].metric(
                                "Branch Weights (Spatial / Freq)",
                                f"{result.fusion_weights[0]:.2f} / {result.fusion_weights[1]:.2f}",
                            )
                        else:
                            b_cols[3].metric(
                                "Logits [Real, Fake]",
                                f"[{result.real_logit:.2f}, {result.fake_logit:.2f}]",
                            )

                    st.caption(EXPLAINABILITY_DISCLAIMER)

    # ==========================================================================
    # Tab 2: Video Analysis
    # ==========================================================================
    with tab_vid:
        st.caption(
            "Note: Video analysis performs frame sampling, per-frame spatial-frequency classification, "
            "and temporal probability aggregation (no 3D temporal sequence model is assumed)."
        )
        uploaded_vid = st.file_uploader(
            "Upload a video file (MP4, AVI, MOV, MKV)",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader",
        )

        if uploaded_vid is not None:
            raw_suffix = Path(uploaded_vid.name).suffix.lower()
            suffix = raw_suffix if raw_suffix in ALLOWED_VIDEO_EXTENSIONS else ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_vid:
                tmp_vid.write(uploaded_vid.read())
                tmp_vid_path = Path(tmp_vid.name)

            try:
                with st.spinner(f"Sampling {num_frames} frames and running SFR-Net analysis..."):
                    vid_result = engine.predict_video(
                        video_path=tmp_vid_path,
                        num_frames=num_frames,
                        aggregation_strategy=aggregation_strategy,
                        threshold=threshold,
                        generate_gradcam=True,
                        require_detected_faces=require_faces,
                        allow_abstention=allow_abstention,
                    )

                vm1, vm2, vm3, vm4, vm5 = st.columns(5)
                vm1.metric("Video-Level Verdict", vid_result.prediction_label)
                vm2.metric(
                    f"Aggregated P(Fake) [{vid_result.aggregation_strategy}]",
                    f"{vid_result.fake_probability:.1%}",
                )
                vm3.metric(
                    "Confidence / Entropy",
                    f"{vid_result.confidence_score:.1%} / {vid_result.predictive_entropy:.2f}",
                )
                vm4.metric(
                    "Valid Face Detections",
                    f"{vid_result.frames_with_faces} / {vid_result.total_sampled_frames}",
                )
                vm5.metric("Processing Time", f"{vid_result.processing_time_sec:.2f}s")

                if vid_result.prediction_label == "NO_FACE_DETECTED":
                    st.error("No faces were positively detected in any sampled frame of this video.")
                else:
                    if vid_result.is_uncertain:
                        st.warning(
                            f"**High Video-Level Uncertainty Detected:** Entropy = `{vid_result.predictive_entropy:.3f}`, "
                            f"Confidence = `{vid_result.confidence_score:.1%}` "
                            f"(Underlying binary score: `{vid_result.raw_binary_label}`)."
                        )

                    st.divider()
                    st.markdown("#### Frame-Level Manipulation Probability & Entropy Timeline")
                    frame_df = pd.DataFrame(
                        [
                            {
                                "Frame Index": fr.frame_index,
                                "Timestamp (s)": fr.timestamp_sec,
                                "Face Detected": fr.face_detected,
                                "P(Fake)": fr.fake_probability,
                                "Entropy": fr.predictive_entropy,
                                "Uncertain": fr.is_uncertain,
                                "Frame Verdict": fr.prediction_label,
                                "Confidence": fr.confidence_score,
                            }
                            for fr in vid_result.frame_results
                        ]
                    )

                    st.line_chart(
                        frame_df.set_index("Timestamp (s)")[["P(Fake)", "Entropy"]],
                        height=260,
                    )
                    st.dataframe(frame_df, width="stretch", hide_index=True)

                    st.divider()
                    st.markdown("#### Sampled Frame Grad-CAM & 2D DCT Gallery")
                    gallery_mode = st.radio(
                        "Frame Gallery View",
                        options=[
                            "Spatial Grad-CAM Overlay",
                            "2D DCT Frequency Spectrum",
                            "Aligned Face Crop",
                        ],
                        horizontal=True,
                        key="video_gallery_mode",
                    )

                    cols_per_row = 4
                    frames_to_show = vid_result.frame_results[:8]
                    for i in range(0, len(frames_to_show), cols_per_row):
                        row_cols = st.columns(cols_per_row)
                        for col, fr in zip(row_cols, frames_to_show[i : i + cols_per_row]):
                            with col:
                                if gallery_mode == "2D DCT Frequency Spectrum" and fr.frequency_viz_rgb is not None:
                                    display_img = fr.frequency_viz_rgb
                                elif gallery_mode == "Spatial Grad-CAM Overlay" and fr.gradcam_overlay_rgb is not None:
                                    display_img = fr.gradcam_overlay_rgb
                                else:
                                    display_img = fr.face_crop_rgb
                                st.image(
                                    display_img,
                                    caption=(
                                        f"Frame #{fr.frame_index} ({fr.timestamp_sec:.1f}s) | "
                                        f"{fr.prediction_label} (P={fr.fake_probability:.2f}, H={fr.predictive_entropy:.2f})"
                                    ),
                                    width="stretch",
                                )

                    st.caption(EXPLAINABILITY_DISCLAIMER)
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"Could not process uploaded video: {exc}")
            finally:
                if tmp_vid_path.exists():
                    tmp_vid_path.unlink()


if __name__ == "__main__":
    render_app()

