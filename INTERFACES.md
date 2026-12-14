# INTERFACES SPECIFICATION: DeepfakeGuard-X

This document defines the software interfaces across the core modules of **DeepfakeGuard-X** to guarantee modularity and zero-rewrite dataset integration.

---

## 1. Dataset Adapter & Manifest Interface (`dataset.py`)

### 1.1 Canonical Manifest Schema
Every `BaseDatasetAdapter` produces a validated `pandas.DataFrame` conforming to the following schema:

| Column | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `filepath` | `str` | **Yes** | Relative or absolute path to the image or video file. |
| `label` | `int` | **Yes** | Binary ground truth: `0` = Real (Authentic), `1` = Fake (Manipulated). |
| `video_id` | `str` | **Yes** | Identifier of the source video to prevent frame leakage across splits. |
| `subject_id` | `str` | Optional* | Identifier of the human subject/identity (*required if identity-disjoint splitting is enabled). |
| `generator` | `str` | Optional* | Manipulation method identifier, e.g., `"real"`, `"faceswap"` (*required for Protocols B, C, E). |
| `dataset_source` | `str` | Optional* | Corpus identifier, e.g., `"corpus_A"` (*required for Protocol D cross-dataset evaluation). |
| `split` | `str` | Optional | Pre-assigned split tag (`"train"`, `"val"`, `"test"`) if using fixed dataset splits. |
| `degradation_info` | `str` | Optional | Optional metadata describing pre-applied compression or degradation level. |

### 1.2 Adapter Contract
```python
class BaseDatasetAdapter(abc.ABC):
    @abc.abstractmethod
    def _build_dataframe(self) -> pd.DataFrame:
        """Return manifest DataFrame with canonical column names."""

    def load_metadata(
        self,
        validate_files_exist: bool = False,
        require_generator: bool = False,
        require_subject_id: bool = False,
        require_dataset_source: bool = False,
    ) -> pd.DataFrame:
        """Load and validate schema, labels, and protocol-specific metadata columns."""
```

### 1.3 PyTorch Dataset Output Contract (`DeepfakeDataset.__getitem__`)
Returns a dictionary per sample:
```python
{
    "image": torch.Tensor,          # Clean/primary normalized tensor (3, H, W)
    "image_degraded": torch.Tensor, # Degraded view tensor (3, H, W) when consistency_mode=True
    "label": torch.Tensor,          # Float tensor (1,) with value 0.0 or 1.0
    "generator": str,
    "video_id": str,
    "subject_id": str,
    "dataset_source": str,
    "filepath": str,
}
```

---

## 2. Model & SFR-Net Interface (`model.py`)

### 2.1 Forward Output Contract (`ModelOutput`)
```python
@dataclass
class ModelOutput:
    logits: torch.Tensor              # (B, 1) binary logit (z_fake - z_real) for BCE compatibility
    logits_2c: torch.Tensor           # (B, 2) 2-class logits [z_real, z_fake]
    probabilities: torch.Tensor       # (B, 1) P(Fake) in [0.0, 1.0]
    probs_2c: torch.Tensor            # (B, 2) Softmax [P(Real), P(Fake)]
    predictive_entropy: torch.Tensor  # (B, 1) Normalized Shannon entropy in [0.0, 1.0]
    features: torch.Tensor            # (B, D_fused) fused feature representation
    spatial_features: Optional[torch.Tensor] = None
    frequency_features: Optional[torch.Tensor] = None
    fusion_weights: Optional[torch.Tensor] = None
```

### 2.2 Model Construction Interface
```python
def build_model_variant(
    variant_name: str,
    config: Dict[str, Any],
) -> DeepfakeDetector:
    """
    Supported variants:
      - 'baseline_a_resnet'
      - 'baseline_b_efficientnet'
      - 'baseline_c_frequency'
      - 'baseline_d_fusion_no_rob'
      - 'sfr_net'
    """
```

---

## 3. Training Interface (`trainer.py`)

```python
class DeepfakeTrainer:
    def __init__(
        self,
        model: DeepfakeDetector,
        config: Dict[str, Any],
        device: Optional[Union[str, torch.device]] = None,
    ) -> None: ...

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        resume_from: Optional[Union[str, Path]] = None,
    ) -> TrainingHistory: ...
```

---

## 4. Evaluation Interface (`evaluation.py`)

```python
def compute_classification_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
) -> EvaluationReport:
    """Computes Accuracy, Precision, Recall/Sensitivity, Specificity, F1, ROC-AUC, PR-AUC,
    FAR, FRR, EER, TPR@FPR=(1%, 5%, 10%), ECE, Brier Score, and Predictive Entropy."""
```

---

## 5. Inference & Explainability Interface (`inference.py`)

```python
class DeepfakeInferenceEngine:
    def predict_image(
        self,
        source: Union[str, Path, np.ndarray, Image.Image],
        generate_gradcam: bool = True,
        generate_frequency_map: bool = True,
        threshold: Optional[float] = None,
    ) -> ImagePredictionResult: ...

    def predict_video(
        self,
        video_path: Union[str, Path],
        num_frames: Optional[int] = None,
        aggregation_strategy: Optional[str] = None,
        threshold: Optional[float] = None,
        generate_gradcam: bool = True,
        require_detected_faces: bool = False,
    ) -> VideoPredictionResult: ...
```
