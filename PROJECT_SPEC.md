# PROJECT SPECIFICATION: DeepfakeGuard-X
## Cross-Generator Deepfake Detection Under Compression and Post-Processing

---

## 1. Research Problem & Motivation

Empirical studies in facial forensics demonstrate that deep neural networks trained on standard deepfake benchmarks frequently overfit to **generator-specific artifacts** (such as specific upsampling checkerboard patterns or color-space discrepancies) rather than learning manipulation-invariant representations. Furthermore, real-world distribution channels subject media to lossy post-processing—including JPEG compression, H.264/H.265 video transcoding, Gaussian blur, sensor noise, resolution scaling, and color transformations—which attenuate high-frequency spatial cues.

### Central Research Question
> *Can a detector that combines complementary spatial and frequency-domain (2D DCT) representations with robustness-aware consistency training improve generalization to unseen manipulation generators and post-processing degradations without sacrificing clean in-domain performance?*

---

## 2. Proposed Architecture: Spatial-Frequency Robustness Network (SFR-Net)

**SFR-Net** is formulated as a testable scientific hypothesis evaluated against strict baselines and controlled ablations. It comprises five modular components:

1. **Spatial Feature Branch:**
   - Configurable CNN backbone (`resnet18`, `resnet50`, `efficientnet_b0`, or `lightweight_cnn`).
   - Extracts hierarchical spatial representations from aligned RGB facial crops with global average pooling to yield a spatial embedding $\mathbf{f}_s \in \mathbb{R}^{D_s}$.

2. **Frequency Feature Branch:**
   - Converts RGB face crops to luminance/grayscale and computes the 2D Discrete Cosine Transform (DCT-II).
   - Applies configurable radial band masks ($\mathcal{B}_{\text{low}}, \mathcal{B}_{\text{mid}}, \mathcal{B}_{\text{high}}$) without assuming that manipulation artifacts reside exclusively in high frequencies.
   - Applies logarithmic magnitude compression $\log(1 + |\mathbf{F}(u,v)|)$ and normalization, followed by a lightweight convolutional feature extractor to yield $\mathbf{f}_f \in \mathbb{R}^{D_f}$.

3. **Feature Fusion Module:**
   - Combines $\mathbf{f}_s$ and $\mathbf{f}_f$ via one of three configurable mechanisms:
     - `concat`: Direct feature concatenation with linear projection.
     - `weighted`: Learnable softmax-normalized scalar branch weights.
     - `attention`: Cross-branch squeeze-and-excitation / gated channel attention.

4. **2-Class Classification Head:**
   - Outputs numerically stable logits $\mathbf{z} = [z_{\text{real}}, z_{\text{fake}}] \in \mathbb{R}^2$, softmax probabilities $\mathbf{p} = \text{softmax}(\mathbf{z}/T)$, and manipulation score $P(\text{Fake}) = p_1$.

5. **Confidence, Calibration, and Uncertainty Abstention:**
   - Post-hoc temperature scaling ($T > 0$) for probability calibration.
   - Predictive Shannon entropy $H(\mathbf{p}) = -\sum_{c \in \{0, 1\}} p_c \log(p_c)$.
   - Configurable abstention mechanism returning `"UNCERTAIN"` when confidence falls below $\tau_{\text{conf}}$ or predictive entropy exceeds $\tau_{\text{ent}}$.

---

## 3. Research Baselines

All baselines share identical dataset splits, face preprocessing, optimization schedules, and evaluation protocols:
- **Baseline A (`baseline_a_resnet`):** Standard ResNet-18 RGB spatial classifier (`spatial_only`).
- **Baseline B (`baseline_b_efficientnet`):** Standard EfficientNet-B0 RGB spatial classifier (`spatial_only`).
- **Baseline C (`baseline_c_frequency`):** 2D DCT Frequency-only classifier (`frequency_only`).
- **Baseline D (`baseline_d_fusion_no_rob`):** Spatial-frequency fusion trained *without* robustness augmentations or consistency regularization.
- **Proposed (`sfr_net`):** Spatial-frequency fusion trained *with* robustness augmentations and clean-degraded consistency regularization.

---

## 4. Scope & Technical Requirements

- **Dataset Independence:** Zero hardcoded directory layouts, filenames, or generator assumptions. All data enters via a validated manifest schema (`filepath`, `label`, `subject_id`, `video_id`, `generator`, `dataset_source`, `split`).
- **Leakage Prevention:** Automated verification ensuring zero overlap of `video_id`, `subject_id`, exact filepaths, and perceptual image hashes across train, validation, and test splits.
- **Protocols A–E:** Built-in support for In-Domain (A), Leave-One-Generator-Out (B), Unseen-Generator Subset (C), Cross-Dataset (D), and Cross-Generator under Post-Processing (E).
- **Reproducibility:** Deterministic seeding, saved experiment manifests, checkpoint resumption, and complete JSON/CSV metric logging.

---

## 5. Non-Goals

- **No Fabricated Data or Claims:** This repository does not include synthetic training datasets or pre-populated experimental claims.
- **No Temporal Sequence Modeling Claim:** Video inference performs configurable frame sampling, per-frame spatial-frequency classification, and temporal score aggregation (`mean`, `median`, `top_k`, `threshold_vote`), rather than 3D-CNN or recurrent temporal sequence modeling.
- **No Standalone Legal/Forensic Proof Claim:** Model probabilities, Grad-CAM heatmaps, and DCT spectral maps are statistical research indicators, not definitive court-admissible forensic proof.
