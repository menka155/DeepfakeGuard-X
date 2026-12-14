# DeepfakeGuard-X
## Research-Grade Cross-Generator Deepfake Detection Under Compression and Post-Processing

**DeepfakeGuard-X** is a scientific machine learning framework designed to investigate cross-generator generalization and post-processing robustness in facial manipulation detection. It implements the **Spatial-Frequency Robustness Network (SFR-Net)** alongside four controlled baselines (Baselines A–D), five evaluation protocols (Protocols A–E), and a 10-part ablation suite.

---

## 1. Research Motivation & Problem Statement

Deepfake detectors trained on standard facial manipulation datasets frequently overfit to generator-specific artifacts rather than learning manipulation-invariant features. Consequently, detectors can fail when evaluated on:
- Previously unseen manipulation generators or synthesis pipelines.
- Lossy JPEG compression and H.264/video re-encoding.
- Gaussian blur, sensor noise, resolution degradation, and color/illumination shifts.

**Central Research Question:**
> *Can a detector combine complementary spatial (RGB) and frequency-domain (2D DCT) representations with robustness-aware consistency training to improve deepfake detection under unseen-generator and post-processing conditions without sacrificing clean-data accuracy?*

---

## 2. Proposed Architecture: SFR-Net & Baselines

1. **Spatial Feature Branch:** Configurable CNN backbones (`resnet18`, `resnet50`, `efficientnet_b0`, `lightweight_cnn`) with global average pooling.
2. **Frequency Feature Branch:** Differentiable 2D Discrete Cosine Transform (`DifferentiableDCT2D`) on luminance with configurable radial frequency bands (`low`, `mid`, `high`), logarithmic magnitude scaling, and a lightweight CNN encoder (`FrequencyFeatureBranch`).
3. **Feature Fusion (`SpatialFrequencyFusion`):** Configurable `concat`, learnable `weighted`, or cross-branch channel `attention` fusion.
4. **Classification, Calibration & Uncertainty:** 2-class logits $[z_{\text{real}}, z_{\text{fake}}]$, temperature scaling ($T > 0$), predictive Shannon entropy $H(\mathbf{p}) \in [0, 1]$, and uncertainty-based abstention (`"UNCERTAIN"`).
5. **Research Baselines:**
   - **Baseline A (`baseline_a_resnet`):** Standard ResNet-18 RGB classifier (`spatial_only`).
   - **Baseline B (`baseline_b_efficientnet`):** EfficientNet-B0 RGB classifier (`spatial_only`).
   - **Baseline C (`baseline_c_frequency`):** 2D DCT Frequency-only classifier (`frequency_only`).
   - **Baseline D (`baseline_d_fusion_no_rob`):** Spatial-frequency fusion without robustness-aware training.
   - **Proposed (`sfr_net`):** Spatial-frequency fusion with robustness augmentations and clean-degraded consistency regularization.

---

## 3. Repository Structure & Documentation

```text
DeepfakeGuard-X/
├── main.py                  # CLI orchestrator, ExperimentManager, Baselines & 10-way Ablations
├── preprocessing.py         # Image/video loading, face detection, 2D DCT, perceptual hashing
├── dataset.py               # Dataset adapters, Protocols A-E, leakage detection, augmentations
├── model.py                 # SFR-Net, DifferentiableDCT2D, Fusion modules, Baselines A-D
├── trainer.py               # AMP trainer, Cross-Entropy/Focal/BCE + Consistency Regularization
├── evaluation.py            # Accuracy/F1/AUC, FAR/FRR/EER/TPR@FPR, ECE/Brier, Robustness & Gen. Gap
├── inference.py             # Spatial Grad-CAM, 2D DCT spectral visualization, video aggregation
├── app.py                   # Streamlit research interface
├── config/
│   └── config.yaml          # Centralized configuration
├── experiments/             # Reproducible experiment manifests, config snapshots, and tables
├── tests/                   # Comprehensive unit test suite
├── PROJECT_SPEC.md          # Complete research specification & non-goals
├── INTERFACES.md            # Formal module and data contracts
├── METHODOLOGY.md           # Mathematical formulation, protocols, and metric definitions
├── EXPERIMENTS.md           # Experiment tracking format & result table templates
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 4. Installation/How To Run

```bash
cd DeepfakeGuard-X
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 5. Zero-Rewrite Dataset Integration Guide

Supply a CSV, JSON, or Parquet manifest file with the canonical columns (or map your custom column names in `config/config.yaml` under `dataset.*`):

```csv
filepath,label,video_id,subject_id,generator,dataset_source
/path/to/real/vid01_f01.jpg,0,vid01,subj01,real,corpus_A
/path/to/fake_A/vid02_f01.jpg,1,vid02,subj02,generator_A,corpus_A
/path/to/fake_B/vid03.mp4,1,vid03,subj03,generator_B,corpus_B
```

Alternatively, use `DirectoryDatasetAdapter` or subclass `BaseDatasetAdapter` in [`dataset.py`](dataset.py) (see [INTERFACES.md](INTERFACES.md)).

---

## 6. Training, Evaluation, Baselines & Ablations

```bash
# Train SFR-Net or a specific baseline variant
python main.py train --metadata /path/to/manifest.csv --variant sfr_net

# Run Baselines A, B, C, D vs. SFR-Net comparison
python main.py baselines --metadata /path/to/manifest.csv

# Run the 10-way Ablation Study Suite
python main.py ablation --metadata /path/to/manifest.csv

# Evaluate a saved checkpoint with full 6-condition robustness sweeps
python main.py evaluate --metadata /path/to/test.csv --checkpoint checkpoints/best_model.pt --robustness

# Single image or video prediction with Grad-CAM & 2D DCT spectral visualization
python main.py predict --input /path/to/sample.mp4 --checkpoint checkpoints/best_model.pt

# Launch Streamlit Research Interface
streamlit run app.py
```

---

## 7. Running Software Unit Tests

```bash
python -m pytest tests/ -v
```

---

## 8. Limitations & Scientific Integrity

- **No Fabricated Claims:** Unit tests validate software correctness on synthetic tensors; actual deepfake detection efficacy must be empirically validated after dataset integration.
- **Interpretability Disclaimer:** Spatial Grad-CAM heatmaps and 2D DCT spectral maps visualize internal neural network activations and do not constitute standalone forensic proof.
- **Video Pipeline Scope:** Video detection performs frame sampling, per-frame spatial-frequency classification, and temporal score aggregation rather than 3D spatiotemporal sequence modeling.
