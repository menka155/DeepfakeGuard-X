"""
DeepfakeGuard-X: Dataset Integration Architecture, Leak Detection, Experimental Protocols A-E,
and Robustness-Aware Augmentation Framework.

Supports:
- Manifest schema: filepath, label, video_id, subject_id, generator, dataset_source, split, degradation_info.
- Strict metadata validation failing explicitly when required protocol columns are missing.
- Identity (subject_id), source-video (video_id), filepath, and perceptual-hash near-duplicate leakage detection.
- Experimental Protocols A (In-Domain), B (Leave-One-Generator-Out), C (Unseen-Generators),
  D (Cross-Dataset), and E (Cross-Generator under Compression & Post-Processing).
- Four training augmentation profiles ('none', 'standard', 'compression_only', 'combined_robustness')
  and dual-view (clean + degraded) output for consistency regularization.
"""

from __future__ import annotations

import abc
import logging
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

from preprocessing import (
    ImagePreprocessor,
    VideoProcessor,
    compute_perceptual_hash,
    load_rgb_image,
)

logger = logging.getLogger(__name__)

REQUIRED_METADATA_COLUMNS = ("filepath", "label", "video_id")
OPTIONAL_METADATA_COLUMNS = ("subject_id", "generator", "dataset_source", "split", "degradation_info")
SUPPORTED_AUGMENTATION_PROFILES = ("none", "standard", "compression_only", "combined_robustness")


# ==============================================================================
# 1. Dataset Adapter Interface & Implementations
# ==============================================================================


class BaseDatasetAdapter(abc.ABC):
    """
    Abstract base class for integrating any deepfake image or video dataset
    into DeepfakeGuard-X without modifying the core architecture.

    Canonical DataFrame columns:
        - `filepath` (str, required): Path to the image or video file.
        - `label` (int, required): Binary label (0 = Real, 1 = Manipulated/Fake).
        - `video_id` (str, required): Original video identifier to prevent frame leakage.
        - `subject_id` (str, optional): Subject/identity identifier to prevent identity leakage.
        - `generator` (str, optional): Manipulation generator identifier (required for Protocols B, C, E).
        - `dataset_source` (str, optional): Dataset corpus identifier (required for Protocol D).
        - `split` (str, optional): Pre-defined split assignment ('train', 'val', 'test').
        - `degradation_info` (str, optional): Metadata describing pre-existing compression/degradation.
    """

    def __init__(self, root_dir: Optional[Union[str, Path]] = None) -> None:
        self.root_dir = Path(root_dir) if root_dir else None

    @abc.abstractmethod
    def _build_dataframe(self) -> pd.DataFrame:
        """Construct and return the dataset manifest DataFrame."""
        raise NotImplementedError

    def resolve_path(self, filepath: Union[str, Path]) -> Path:
        """Resolve relative filepath against root_dir if configured."""
        p = Path(filepath)
        if not p.is_absolute() and self.root_dir is not None:
            return self.root_dir / p
        return p

    def load_metadata(
        self,
        validate_files_exist: bool = False,
        require_generator: bool = False,
        require_subject_id: bool = False,
        require_dataset_source: bool = False,
    ) -> pd.DataFrame:
        """
        Load, standardize, and validate the dataset metadata table.
        Fails clearly if required columns or protocol-specific metadata are missing.
        """
        df = self._build_dataframe().copy()
        self.validate_dataframe(
            df,
            validate_files_exist=validate_files_exist,
            require_generator=require_generator,
            require_subject_id=require_subject_id,
            require_dataset_source=require_dataset_source,
        )

        # Populate optional defaults strictly AFTER protocol validation passes
        if "generator" not in df.columns:
            df["generator"] = "unspecified"
        else:
            df["generator"] = df["generator"].fillna("unspecified").astype(str)

        if "subject_id" not in df.columns:
            df["subject_id"] = df["video_id"].astype(str)
        else:
            df["subject_id"] = df["subject_id"].fillna(df["video_id"]).astype(str)

        if "dataset_source" not in df.columns:
            df["dataset_source"] = "default_source"
        else:
            df["dataset_source"] = df["dataset_source"].fillna("default_source").astype(str)

        if "degradation_info" not in df.columns:
            df["degradation_info"] = "clean"
        else:
            df["degradation_info"] = df["degradation_info"].fillna("clean").astype(str)

        df["filepath"] = df["filepath"].astype(str)
        df["label"] = df["label"].astype(int)
        df["video_id"] = df["video_id"].astype(str)

        return df.reset_index(drop=True)

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        validate_files_exist: bool = False,
        require_generator: bool = False,
        require_subject_id: bool = False,
        require_dataset_source: bool = False,
    ) -> None:
        """Validate schema, label values, and protocol-specific metadata requirements."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}")
        if df.empty:
            raise ValueError("Dataset metadata DataFrame is empty.")

        missing = [col for col in REQUIRED_METADATA_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"Metadata DataFrame is missing required columns: {missing}. "
                f"Required columns are: {REQUIRED_METADATA_COLUMNS}"
            )

        if df[list(REQUIRED_METADATA_COLUMNS)].isnull().any().any():
            raise ValueError("Metadata DataFrame contains null/NaN values in required columns.")

        if (df["filepath"].astype(str).str.strip() == "").any():
            raise ValueError("Metadata column 'filepath' contains empty strings.")
        if (df["video_id"].astype(str).str.strip() == "").any():
            raise ValueError("Metadata column 'video_id' contains empty strings.")

        # Validate integer binary labels cleanly
        numeric_labels = pd.to_numeric(df["label"], errors="coerce")
        if numeric_labels.isnull().any() or not np.all(numeric_labels == numeric_labels.astype(int)):
            raise ValueError(
                "Binary labels must be integer values in {0, 1} (0=Real, 1=Fake)."
            )
        unique_labels = set(numeric_labels.astype(int).unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"Binary labels must be in {{0, 1}} (0=Real, 1=Fake). Found: {unique_labels}"
            )

        if require_generator:
            if "generator" not in df.columns or df["generator"].isnull().any():
                raise ValueError(
                    "Protocol requires valid 'generator' metadata column, but it is missing or contains nulls. "
                    "Generator identities are never fabricated or inferred without validation."
                )
            gen_clean = df["generator"].astype(str).str.strip()
            if (gen_clean == "").any() or (gen_clean.str.lower() == "unspecified").any():
                raise ValueError(
                    "Metadata column 'generator' contains empty or 'unspecified' values."
                )

        if require_subject_id:
            if "subject_id" not in df.columns or df["subject_id"].isnull().any():
                raise ValueError(
                    "Identity-isolated protocol requires 'subject_id' column, which is missing or null."
                )
            if (df["subject_id"].astype(str).str.strip() == "").any():
                raise ValueError("Metadata column 'subject_id' contains empty strings.")

        if require_dataset_source:
            if "dataset_source" not in df.columns or df["dataset_source"].isnull().any():
                raise ValueError(
                    "Cross-dataset Protocol D requires 'dataset_source' column, which is missing or null."
                )
            if (df["dataset_source"].astype(str).str.strip() == "").any():
                raise ValueError("Metadata column 'dataset_source' contains empty strings.")

        if validate_files_exist:
            for raw_path in df["filepath"]:
                p = Path(str(raw_path))
                resolved = p if p.exists() else self.resolve_path(str(raw_path))
                if not resolved.exists():
                    raise FileNotFoundError(
                        f"Dataset file listed in metadata does not exist: {resolved}"
                    )


class CustomDatasetAdapterTemplate(BaseDatasetAdapter):
    """
    TEMPLATE ADAPTER FOR FUTURE DATASET INTEGRATION.

    Subclass `BaseDatasetAdapter` and implement `_build_dataframe(self) -> pd.DataFrame`
    returning at minimum `filepath`, `label`, `video_id`, and (when available)
    `subject_id`, `generator`, `dataset_source`, `split`, and `degradation_info`.
    """

    def _build_dataframe(self) -> pd.DataFrame:
        raise NotImplementedError(
            "CustomDatasetAdapterTemplate is an empty template. "
            "To integrate your dataset, use MetadataDatasetAdapter with a CSV/JSON/Parquet manifest, "
            "DirectoryDatasetAdapter with an explicit folder mapping, or implement _build_dataframe()."
        )


class MetadataDatasetAdapter(BaseDatasetAdapter):
    """
    Manifest-based dataset adapter supporting CSV, JSON, Parquet, or in-memory DataFrames.
    Maps user-configured column names into the canonical DeepfakeGuard-X schema.
    """

    def __init__(
        self,
        metadata_source: Union[str, Path, pd.DataFrame],
        root_dir: Optional[Union[str, Path]] = None,
        path_column: str = "filepath",
        label_column: str = "label",
        video_column: str = "video_id",
        group_column: Optional[str] = None,
        subject_column: str = "subject_id",
        generator_column: str = "generator",
        source_column: str = "dataset_source",
        split_column: str = "split",
    ) -> None:
        super().__init__(root_dir=root_dir)
        self.metadata_source = metadata_source
        effective_video_col = group_column or video_column
        self.column_map = {
            path_column: "filepath",
            label_column: "label",
            effective_video_col: "video_id",
            subject_column: "subject_id",
            generator_column: "generator",
            source_column: "dataset_source",
            split_column: "split",
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MetadataDatasetAdapter":
        """Instantiate MetadataDatasetAdapter from centralized config dictionary."""
        d_cfg = config.get("dataset", {})
        metadata_path = d_cfg.get("metadata_path", "")
        if not metadata_path:
            raise ValueError(
                "No 'dataset.metadata_path' configured in config.yaml. "
                "Please supply the path to your dataset manifest CSV/JSON."
            )
        return cls(
            metadata_source=metadata_path,
            root_dir=d_cfg.get("root_dir") or None,
            path_column=d_cfg.get("path_column", "filepath"),
            label_column=d_cfg.get("label_column", "label"),
            video_column=d_cfg.get("video_column", d_cfg.get("group_column", "video_id")),
            subject_column=d_cfg.get("subject_column", "subject_id"),
            generator_column=d_cfg.get("generator_column", "generator"),
            source_column=d_cfg.get("source_column", "dataset_source"),
            split_column=d_cfg.get("split_column", "split"),
        )

    def _build_dataframe(self) -> pd.DataFrame:
        if isinstance(self.metadata_source, pd.DataFrame):
            raw_df = self.metadata_source.copy()
        else:
            path = Path(self.metadata_source)
            if not path.exists():
                raise FileNotFoundError(f"Metadata file not found: {path}")
            suffix = path.suffix.lower()
            if suffix == ".csv":
                raw_df = pd.read_csv(path)
            elif suffix == ".json":
                raw_df = pd.read_json(path)
            elif suffix in (".parquet", ".pq"):
                raw_df = pd.read_parquet(path)
            else:
                raise ValueError(f"Unsupported metadata file format: {suffix}")

        rename_dict = {
            src: dst for src, dst in self.column_map.items() if src in raw_df.columns and src != dst
        }
        if rename_dict:
            raw_df = raw_df.rename(columns=rename_dict)

        if "filepath" not in raw_df.columns or "label" not in raw_df.columns:
            raise ValueError(
                f"Manifest must contain at least 'filepath' and 'label' columns. Found: {list(raw_df.columns)}"
            )

        if "video_id" not in raw_df.columns:
            raise ValueError(
                "Manifest is missing required 'video_id' column needed to prevent source-video leakage."
            )

        if self.root_dir is not None:
            resolved_paths = []
            for p in raw_df["filepath"]:
                if pd.isna(p):
                    resolved_paths.append(p)
                else:
                    resolved_paths.append(str(self.resolve_path(str(p))))
            raw_df["filepath"] = resolved_paths

        return raw_df


class DirectoryDatasetAdapter(BaseDatasetAdapter):
    """
    Configurable directory-scanning adapter taking an explicit mapping of
    relative subdirectory -> (label, generator_name), avoiding hardcoded folder assumptions.
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".mp4", ".avi", ".mov", ".mkv"}

    def __init__(
        self,
        root_dir: Union[str, Path],
        source_mapping: Dict[str, Tuple[int, str]],
        dataset_source: str = "directory_corpus",
        group_by_parent_folder: bool = False,
        relative_paths: bool = False,
    ) -> None:
        super().__init__(root_dir=root_dir)
        self.source_mapping = source_mapping
        self.dataset_source = dataset_source
        self.group_by_parent_folder = group_by_parent_folder
        self.relative_paths = bool(relative_paths)

    def _build_dataframe(self) -> pd.DataFrame:
        if self.root_dir is None or not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset root directory does not exist: {self.root_dir}")

        root_resolved = self.root_dir.resolve()
        records: List[Dict[str, Any]] = []
        for rel_dir, (label, generator) in self.source_mapping.items():
            target_dir = (root_resolved / rel_dir).resolve()
            if not target_dir.is_relative_to(root_resolved):
                raise ValueError(
                    f"Path traversal detected in source_mapping key '{rel_dir}': escapes root_dir."
                )
            if not target_dir.exists():
                raise FileNotFoundError(f"Configured source directory not found: {target_dir}")

            for file_path in sorted(target_dir.rglob("*")):
                if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    base_group = (
                        file_path.parent.name
                        if self.group_by_parent_folder
                        else file_path.stem.split("_")[0]
                    )
                    video_id = f"{generator}_{base_group}"
                    stored_path = (
                        str(file_path.relative_to(root_resolved))
                        if self.relative_paths
                        else str(file_path.resolve())
                    )
                    records.append(
                        {
                            "filepath": stored_path,
                            "label": int(label),
                            "generator": str(generator),
                            "video_id": str(video_id),
                            "subject_id": str(base_group),
                            "dataset_source": str(self.dataset_source),
                            "degradation_info": "clean",
                        }
                    )
        if not records:
            raise ValueError(
                f"No supported image/video files found under {self.root_dir} for mapping {list(self.source_mapping.keys())}."
            )
        return pd.DataFrame(records)


# ==============================================================================
# 2. Leakage Detection & Experimental Split Protocols (Protocols A - E)
# ==============================================================================


def verify_no_group_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "video_id",
    check_subject_id: bool = False,
    check_near_duplicates: bool = False,
) -> Dict[str, int]:
    """
    Verify zero data leakage between train, val, and test DataFrames across:
      1. `group_col` (default `video_id` original video identifier)
      2. Exact `filepath` entries
      3. `subject_id` (when `check_subject_id=True`)
      4. Near-duplicate perceptual hashes (when `check_near_duplicates=True`)
    """
    splits = {"train": train_df, "val": val_df, "test": test_df}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]

    for s1, s2 in pairs:
        df1, df2 = splits[s1], splits[s2]
        if df1.empty or df2.empty:
            continue

        # 1. Group column check (video_id)
        g_overlap = set(df1[group_col]).intersection(set(df2[group_col]))
        if g_overlap:
            raise RuntimeError(
                f"Data leakage detected on '{group_col}' between {s1} and {s2}: "
                f"{len(g_overlap)} overlapping groups (e.g. {list(g_overlap)[:3]})."
            )

        # 2. Exact filepath check
        if "filepath" in df1.columns and "filepath" in df2.columns:
            fp_overlap = set(df1["filepath"]).intersection(set(df2["filepath"]))
            if fp_overlap:
                raise RuntimeError(
                    f"Exact filepath leakage detected between {s1} and {s2}: {len(fp_overlap)} files."
                )

        # 3. Subject identity leakage check
        if check_subject_id and "subject_id" in df1.columns and "subject_id" in df2.columns:
            subj_overlap = set(df1["subject_id"]).intersection(set(df2["subject_id"]))
            if subj_overlap:
                raise RuntimeError(
                    f"Subject identity ('subject_id') leakage detected between {s1} and {s2}: "
                    f"{len(subj_overlap)} overlapping identities."
                )

    # 4. Optional perceptual hash check for near-duplicate image leakage
    if check_near_duplicates:
        split_hashes: Dict[str, set] = {}
        for s_name, s_df in splits.items():
            hashes = set()
            for fp in s_df.get("filepath", []):
                p = Path(str(fp))
                if p.exists() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                    rgb = load_rgb_image(p)
                    hashes.add(compute_perceptual_hash(rgb))
            split_hashes[s_name] = hashes

        for s1, s2 in pairs:
            dup_hashes = split_hashes.get(s1, set()).intersection(split_hashes.get(s2, set()))
            if dup_hashes:
                raise RuntimeError(
                    f"Near-duplicate perceptual hash leakage detected between {s1} and {s2}: "
                    f"{len(dup_hashes)} colliding image hashes."
                )

    return {
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
    }


def create_leak_free_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_col: str = "video_id",
    seed: int = 42,
    check_subject_id: bool = False,
    check_near_duplicates: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Protocol A (In-Domain Leak-Free Split):
    Partition metadata into train, validation, and test DataFrames while strictly
    preventing group (`video_id` / `subject_id`) leakage across splits.
    """
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-3):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")

    effective_group = "subject_id" if (check_subject_id and "subject_id" in df.columns) else group_col
    unique_groups = df[effective_group].unique()
    if len(unique_groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct '{effective_group}' groups for leak-free splitting; "
            f"found {len(unique_groups)}."
        )

    gss_outer = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train_idx, temp_idx = next(gss_outer.split(df, df["label"], groups=df[effective_group]))

    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    temp_df = df.iloc[temp_idx].copy().reset_index(drop=True)

    relative_val_ratio = val_ratio / (val_ratio + test_ratio)
    gss_inner = GroupShuffleSplit(n_splits=1, train_size=relative_val_ratio, random_state=seed + 1)
    val_idx, test_idx = next(gss_inner.split(temp_df, temp_df["label"], groups=temp_df[effective_group]))

    val_df = temp_df.iloc[val_idx].copy().reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].copy().reset_index(drop=True)

    verify_no_group_leakage(
        train_df,
        val_df,
        test_df,
        group_col=group_col,
        check_subject_id=check_subject_id,
        check_near_duplicates=check_near_duplicates,
    )
    return {"train": train_df, "val": val_df, "test": test_df}


def create_cross_generator_splits(
    df: pd.DataFrame,
    train_generators: Sequence[str],
    unseen_generators: Sequence[str],
    group_col: str = "video_id",
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Protocol C (Train on Selected Generators, Evaluate on Unseen Generators):
    - Real samples (label == 0) are partitioned by `video_id` across train/val, in_domain_test,
      and unseen_test so no real video is ever shared across splits.
    - Fake samples (label == 1) from `train_generators` are partitioned by `video_id` into
      train, val, and in_domain_test.
    - Fake samples (label == 1) from `unseen_generators` are placed exclusively into `unseen_test`.
    """
    if "generator" not in df.columns or (df["generator"] == "unspecified").all():
        raise ValueError(
            "Cross-generator splitting requires validated 'generator' metadata. "
            "Cannot infer or fabricate generator labels."
        )

    train_gen_set = set(train_generators)
    unseen_gen_set = set(unseen_generators)
    if train_gen_set.intersection(unseen_gen_set):
        raise ValueError(
            f"train_generators and unseen_generators must be disjoint. "
            f"Overlap: {train_gen_set.intersection(unseen_gen_set)}"
        )

    real_df = df[df["label"] == 0].copy()
    in_fake_df = df[(df["label"] == 1) & (df["generator"].isin(train_gen_set))].copy()
    unseen_fake_df = df[(df["label"] == 1) & (df["generator"].isin(unseen_gen_set))].copy()

    if real_df.empty:
        raise ValueError("Dataset must contain real samples (label == 0) for cross-generator splitting.")
    if in_fake_df.empty:
        raise ValueError(f"No fake samples found for train_generators={train_generators}")
    if unseen_fake_df.empty:
        raise ValueError(f"No fake samples found for unseen_generators={unseen_generators}")

    real_splits = create_leak_free_splits(
        real_df, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, group_col=group_col, seed=seed
    )
    real_train_val = real_splits["train"]
    real_in_test = real_splits["val"]
    real_unseen_test = real_splits["test"]

    # Prevent real-vs-fake group leakage when manipulated videos share group_col with source reals
    real_tv_groups = set(real_train_val[group_col])
    real_in_test_groups = set(real_in_test[group_col])
    real_unseen_groups = set(real_unseen_test[group_col])

    shared_in_fake = in_fake_df[in_fake_df[group_col].isin(real_tv_groups | real_in_test_groups | real_unseen_groups)]
    disjoint_in_fake = in_fake_df[~in_fake_df[group_col].isin(real_tv_groups | real_in_test_groups | real_unseen_groups)]

    fake_tv_parts = [shared_in_fake[shared_in_fake[group_col].isin(real_tv_groups)]]
    fake_in_test_parts = [shared_in_fake[shared_in_fake[group_col].isin(real_in_test_groups)]]

    if not disjoint_in_fake.empty:
        if disjoint_in_fake[group_col].nunique() < 2:
            if not any(not p.empty for p in fake_in_test_parts):
                raise ValueError(
                    f"Need at least 2 distinct '{group_col}' groups in train_generators for splitting."
                )
            fake_tv_parts.append(disjoint_in_fake)
        else:
            gss_in = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            in_tv_idx, in_test_idx = next(
                gss_in.split(disjoint_in_fake, disjoint_in_fake["label"], groups=disjoint_in_fake[group_col])
            )
            fake_tv_parts.append(disjoint_in_fake.iloc[in_tv_idx].copy())
            fake_in_test_parts.append(disjoint_in_fake.iloc[in_test_idx].copy())

    fake_train_val = pd.concat(fake_tv_parts, ignore_index=True)
    fake_in_test = pd.concat(fake_in_test_parts, ignore_index=True)

    # Ensure unseen_fake_df does not leak groups assigned to train/val or in_domain_test
    reserved_non_unseen = set(real_train_val[group_col]) | set(fake_train_val[group_col]) | set(real_in_test[group_col]) | set(fake_in_test[group_col])
    unseen_fake_clean = unseen_fake_df[~unseen_fake_df[group_col].isin(reserved_non_unseen)].copy()
    if unseen_fake_clean.empty:
        raise ValueError(
            "All unseen_generator samples share group_col with train/in-domain splits; "
            "cannot form a leak-free unseen test set."
        )

    combined_tv = pd.concat([real_train_val, fake_train_val], ignore_index=True)
    if combined_tv[group_col].nunique() < 2:
        raise ValueError(
            f"Need at least 2 distinct '{group_col}' groups in train/val pool for splitting."
        )
    gss_tv = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed + 10)
    tr_idx, vl_idx = next(gss_tv.split(combined_tv, combined_tv["label"], groups=combined_tv[group_col]))

    train_split = combined_tv.iloc[tr_idx].copy().reset_index(drop=True)
    val_split = combined_tv.iloc[vl_idx].copy().reset_index(drop=True)
    in_domain_test = pd.concat([real_in_test, fake_in_test], ignore_index=True).reset_index(drop=True)
    unseen_test = pd.concat([real_unseen_test, unseen_fake_clean], ignore_index=True).reset_index(drop=True)

    verify_no_group_leakage(train_split, val_split, in_domain_test, group_col=group_col)
    verify_no_group_leakage(train_split, val_split, unseen_test, group_col=group_col)
    verify_no_group_leakage(in_domain_test, unseen_test, pd.DataFrame(), group_col=group_col)

    return {
        "train": train_split,
        "val": val_split,
        "in_domain_test": in_domain_test,
        "unseen_test": unseen_test,
    }


def create_leave_one_generator_out_splits(
    df: pd.DataFrame,
    group_col: str = "video_id",
    seed: int = 42,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Protocol B (Leave-One-Generator-Out / LOGO):
    For each manipulation generator G_k in the dataset (where label == 1), constructs a fold
    trained on all other generators {G_j : j != k} and evaluated on the held-out generator G_k.
    """
    fake_generators = sorted(df[df["label"] == 1]["generator"].unique().tolist())
    if len(fake_generators) < 2:
        raise ValueError(
            f"Protocol B (Leave-One-Generator-Out) requires at least 2 distinct fake generators; "
            f"found {fake_generators}."
        )

    folds: Dict[str, Dict[str, pd.DataFrame]] = {}
    for held_out_gen in fake_generators:
        train_gens = [g for g in fake_generators if g != held_out_gen]
        folds[held_out_gen] = create_cross_generator_splits(
            df,
            train_generators=train_gens,
            unseen_generators=[held_out_gen],
            group_col=group_col,
            seed=seed,
        )
    return folds


def create_cross_dataset_splits(
    df: pd.DataFrame,
    train_sources: Sequence[str],
    test_sources: Sequence[str],
    group_col: str = "video_id",
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Protocol D (Cross-Dataset Generalization):
    Train and validate on `train_sources` (e.g. Dataset Corpus A) and test on a
    completely disjoint `test_sources` (e.g. Dataset Corpus B).
    """
    if "dataset_source" not in df.columns:
        raise ValueError("Protocol D requires 'dataset_source' column in metadata DataFrame.")

    train_src_set = set(train_sources)
    test_src_set = set(test_sources)
    if train_src_set.intersection(test_src_set):
        raise ValueError(
            f"train_sources and test_sources must be disjoint. Overlap: {train_src_set.intersection(test_src_set)}"
        )

    source_df = df[df["dataset_source"].isin(train_src_set)].copy()
    target_df = df[df["dataset_source"].isin(test_src_set)].copy().reset_index(drop=True)

    if source_df.empty:
        raise ValueError(f"No samples found for train_sources={train_sources}")
    if target_df.empty:
        raise ValueError(f"No samples found for test_sources={test_sources}")
    if source_df[group_col].nunique() < 2:
        raise ValueError(
            f"Need at least 2 distinct '{group_col}' groups in train_sources for train/val splitting."
        )

    gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, vl_idx = next(gss.split(source_df, source_df["label"], groups=source_df[group_col]))

    train_df = source_df.iloc[tr_idx].copy().reset_index(drop=True)
    val_df = source_df.iloc[vl_idx].copy().reset_index(drop=True)

    verify_no_group_leakage(train_df, val_df, target_df, group_col=group_col)
    return {"train": train_df, "val": val_df, "test": target_df}


# ==============================================================================
# 3. Robust Feature Learning & Controlled Post-Processing Operations
# ==============================================================================


def apply_jpeg_compression(rgb_image: np.ndarray, quality: int = 50) -> np.ndarray:
    """Apply deterministic JPEG compression at a specified quality level [5, 100]."""
    q = int(np.clip(quality, 5, 100))
    if q >= 100:
        return rgb_image.copy()
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
    success, enc = cv2.imencode(".jpg", bgr, encode_param)
    if not success:
        return rgb_image.copy()
    dec_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec_bgr, cv2.COLOR_BGR2RGB)


def apply_gaussian_blur(rgb_image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Apply deterministic Gaussian blur with specified standard deviation sigma."""
    if sigma <= 0.0:
        return rgb_image.copy()
    ksize = max(3, int(2 * round(2.5 * sigma) + 1))
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(rgb_image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def apply_gaussian_noise(
    rgb_image: np.ndarray, std: float = 0.02, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Apply additive zero-mean Gaussian noise with standard deviation in normalized [0, 1] scale."""
    if std <= 0.0:
        return rgb_image.copy()
    gen = rng or np.random.default_rng(42)
    noise = gen.normal(loc=0.0, scale=std * 255.0, size=rgb_image.shape)
    noisy = np.clip(rgb_image.astype(np.float32) + noise, 0.0, 255.0)
    return noisy.astype(np.uint8)


def apply_resolution_degradation(rgb_image: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Downsample image by `scale` factor and upsample back to original resolution."""
    s = float(np.clip(scale, 0.1, 1.0))
    if s >= 1.0:
        return rgb_image.copy()
    h, w = rgb_image.shape[:2]
    small_w = max(8, int(round(w * s)))
    small_h = max(8, int(round(h * s)))
    down = cv2.resize(rgb_image, (small_w, small_h), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
    return up


def apply_color_transformation(rgb_image: np.ndarray, shift_strength: float = 0.2) -> np.ndarray:
    """
    Apply deterministic brightness, contrast, and saturation shift controlled by `shift_strength` in [0, 1].
    """
    s = float(np.clip(shift_strength, 0.0, 1.0))
    if s <= 0.0:
        return rgb_image.copy()
    # Adjust contrast by (1 - 0.5*s) and brightness by +25*s
    alpha = 1.0 - 0.4 * s
    beta = 25.0 * s
    adjusted = np.clip(rgb_image.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    return adjusted


def apply_image_sharpening(rgb_image: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Apply unsharp masking / sharpening filter with configurable `strength` in [0, 1]."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return rgb_image.copy()
    blurred = cv2.GaussianBlur(rgb_image, (5, 5), sigmaX=1.0)
    sharpened = cv2.addWeighted(rgb_image, 1.0 + s, blurred, -s, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_combined_degradation(rgb_image: np.ndarray, tier: int = 1) -> np.ndarray:
    """
    Apply compounded post-processing pipeline (Resolution scaling -> Blur -> Noise -> JPEG compression)
    at severity `tier` in {0, 1, 2, 3, 4} (0 = clean).
    """
    t = int(np.clip(tier, 0, 4))
    if t == 0:
        return rgb_image.copy()

    scales = [1.0, 0.85, 0.70, 0.55, 0.40]
    sigmas = [0.0, 0.4, 0.8, 1.2, 1.8]
    noises = [0.0, 0.008, 0.015, 0.025, 0.04]
    qualities = [100, 85, 70, 50, 35]

    out = apply_resolution_degradation(rgb_image, scale=scales[t])
    out = apply_gaussian_blur(out, sigma=sigmas[t])
    out = apply_gaussian_noise(out, std=noises[t])
    out = apply_jpeg_compression(out, quality=qualities[t])
    return out


def apply_video_compression_simulation(rgb_image: np.ndarray, crf_strength: float = 0.5) -> np.ndarray:
    """
    Simulate video frame compression artifacts (YUV420p chroma subsampling + DCT quantization).
    """
    strength = float(np.clip(crf_strength, 0.0, 1.0))
    if strength <= 0.0:
        return rgb_image.copy()

    h, w = rgb_image.shape[:2]
    ycrcb = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    half_w, half_h = max(4, w // 2), max(4, h // 2)
    cr_sub = cv2.resize(
        cv2.resize(cr, (half_w, half_h), interpolation=cv2.INTER_AREA),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    cb_sub = cv2.resize(
        cv2.resize(cb, (half_w, half_h), interpolation=cv2.INTER_AREA),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    merged = cv2.merge([y, cr_sub, cb_sub])
    reconstructed = cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB)

    quality = int(round(95 - strength * 70))
    return apply_jpeg_compression(reconstructed, quality=quality)


class RobustnessAugmenter:
    """
    Configurable robustness-aware augmentation pipeline supporting four training regimes:
      1. `profile="none"`: No augmentations applied.
      2. `profile="standard"`: Horizontal flips, slight cropping variations, mild color jitter.
      3. `profile="compression_only"`: Horizontal flips + multi-level JPEG compression.
      4. `profile="combined_robustness"`: Full robustness suite (JPEG compression, Gaussian blur,
         Gaussian noise, downsampling/upsampling, brightness/contrast/color jitter, sharpening,
         and cropping variations).

    Strictly disabled during validation and test evaluation.
    """

    def __init__(self, aug_config: Optional[Dict[str, Any]] = None) -> None:
        cfg = aug_config or {}
        self.enabled = bool(cfg.get("enabled_in_training", True))
        self.profile = str(cfg.get("profile", "combined_robustness")).lower()
        if self.profile not in SUPPORTED_AUGMENTATION_PROFILES:
            raise ValueError(
                f"Unsupported augmentation profile '{self.profile}'. "
                f"Supported: {SUPPORTED_AUGMENTATION_PROFILES}"
            )

        if not self.enabled or self.profile == "none":
            self.pipeline = None
            return

        hflip_p = float(cfg.get("horizontal_flip_prob", 0.5))
        crop_p = float(cfg.get("random_crop_prob", 0.3))
        crop_scale = tuple(cfg.get("random_crop_scale", [0.85, 1.0]))
        sharpen_p = float(cfg.get("sharpen_prob", 0.25))
        jpeg_cfg = cfg.get("jpeg_compression", {})
        blur_cfg = cfg.get("gaussian_blur", {})
        noise_cfg = cfg.get("gaussian_noise", {})
        resize_cfg = cfg.get("resize_degradation", {})
        color_cfg = cfg.get("color_jitter", {})

        transforms_list: List[Any] = []
        if hflip_p > 0:
            transforms_list.append(A.HorizontalFlip(p=hflip_p))

        if self.profile == "standard":
            color_p = float(color_cfg.get("prob", 0.4))
            if color_p > 0:
                transforms_list.append(
                    A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=color_p)
                )
        elif self.profile == "compression_only":
            jpeg_p = max(0.5, float(jpeg_cfg.get("prob", 0.7)))
            q_low = int(jpeg_cfg.get("quality_lower", 30))
            q_high = int(jpeg_cfg.get("quality_upper", 95))
            transforms_list.append(A.ImageCompression(quality_range=(q_low, q_high), p=jpeg_p))
        elif self.profile == "combined_robustness":
            jpeg_p = float(jpeg_cfg.get("prob", 0.5))
            if jpeg_p > 0:
                q_low = int(jpeg_cfg.get("quality_lower", 30))
                q_high = int(jpeg_cfg.get("quality_upper", 95))
                transforms_list.append(A.ImageCompression(quality_range=(q_low, q_high), p=jpeg_p))

            blur_p = float(blur_cfg.get("prob", 0.3))
            if blur_p > 0:
                b_limit = tuple(blur_cfg.get("blur_limit", [3, 7]))
                s_limit = tuple(blur_cfg.get("sigma_limit", [0.1, 2.0]))
                transforms_list.append(A.GaussianBlur(blur_limit=b_limit, sigma_limit=s_limit, p=blur_p))

            noise_p = float(noise_cfg.get("prob", 0.3))
            if noise_p > 0:
                std_range = tuple(noise_cfg.get("std_range", [0.01, 0.05]))
                transforms_list.append(A.GaussNoise(std_range=std_range, p=noise_p))

            resize_p = float(resize_cfg.get("prob", 0.3))
            if resize_p > 0:
                scale_range = tuple(resize_cfg.get("scale_range", [0.35, 0.85]))
                transforms_list.append(A.Downscale(scale_range=scale_range, p=resize_p))

            color_p = float(color_cfg.get("prob", 0.4))
            if color_p > 0:
                transforms_list.append(
                    A.ColorJitter(
                        brightness=float(color_cfg.get("brightness", 0.2)),
                        contrast=float(color_cfg.get("contrast", 0.2)),
                        saturation=float(color_cfg.get("saturation", 0.2)),
                        hue=float(color_cfg.get("hue", 0.1)),
                        p=color_p,
                    )
                )

            if sharpen_p > 0:
                transforms_list.append(A.Sharpen(alpha=(0.1, 0.4), lightness=(0.7, 1.3), p=sharpen_p))

        self.crop_prob = crop_p if self.profile in ("standard", "combined_robustness") else 0.0
        self.crop_scale = (float(crop_scale[0]), float(crop_scale[1]))
        self.pipeline = A.Compose(transforms_list) if transforms_list else None

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "RobustnessAugmenter":
        """Create RobustnessAugmenter from centralized configuration dictionary."""
        return cls(aug_config=config.get("augmentation", {}))

    def _apply_random_crop(self, rgb_image: np.ndarray) -> np.ndarray:
        """Apply slight random crop and resize back to original shape."""
        if self.crop_prob <= 0.0 or np.random.rand() > self.crop_prob:
            return rgb_image
        h, w = rgb_image.shape[:2]
        scale = float(np.random.uniform(self.crop_scale[0], self.crop_scale[1]))
        ch, cw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
        if ch >= h or cw >= w:
            return rgb_image
        y0 = int(np.random.randint(0, h - ch + 1))
        x0 = int(np.random.randint(0, w - cw + 1))
        cropped = rgb_image[y0 : y0 + ch, x0 : x0 + cw]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    def __call__(self, rgb_image: np.ndarray) -> np.ndarray:
        """Apply configured stochastic training augmentations to an RGB uint8 image."""
        if not self.enabled or self.profile == "none" or self.pipeline is None:
            return rgb_image
        img = self._apply_random_crop(rgb_image)
        return self.pipeline(image=img)["image"]


# ==============================================================================
# 4. PyTorch Dataset & DataLoader Factory
# ==============================================================================


class DeepfakeDataset(Dataset):
    """
    PyTorch Dataset for DeepfakeGuard-X supporting both image and video records.

    - Applies `RobustnessAugmenter` ONLY when `is_training=True`.
    - When `return_paired_views=True` during training, returns both a clean tensor (`image`)
      and a robustness-degraded tensor (`image_degraded`) of the same face crop to support
      consistency regularization.
    """

    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        preprocessor: Optional[ImagePreprocessor] = None,
        video_processor: Optional[VideoProcessor] = None,
        augmenter: Optional[RobustnessAugmenter] = None,
        is_training: bool = False,
        detect_face: bool = True,
        degradation_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        return_paired_views: bool = False,
    ) -> None:
        super().__init__()
        self.df = metadata_df.reset_index(drop=True)
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.video_processor = video_processor or VideoProcessor(
            preprocessor=self.preprocessor, num_frames=1
        )
        self.augmenter = augmenter
        self.is_training = bool(is_training)
        self.detect_face = bool(detect_face)
        self.degradation_fn = degradation_fn
        self.return_paired_views = bool(return_paired_views)

    def __len__(self) -> int:
        return len(self.df)

    def _load_face_crop(self, filepath: str) -> np.ndarray:
        """Load image or primary video frame and return resized RGB face crop."""
        path = Path(filepath)
        if path.suffix.lower() in self.VIDEO_EXTENSIONS:
            frames = self.video_processor.process_video(path, detect_face=self.detect_face)
            return frames[0].face_result.face_crop

        rgb = load_rgb_image(path)
        if self.detect_face:
            face_res = self.preprocessor.face_detector.detect_and_crop(rgb)
            return self.preprocessor.resize_image(face_res.face_crop)
        return self.preprocessor.resize_image(rgb)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.df.iloc[index]
        filepath = str(row["filepath"])
        label = int(row["label"])
        generator = str(row.get("generator", "unspecified"))
        video_id = str(row["video_id"])
        subject_id = str(row.get("subject_id", video_id))
        dataset_source = str(row.get("dataset_source", "default_source"))

        clean_crop = self._load_face_crop(filepath)

        if self.is_training and self.return_paired_views:
            # Dual-view mode for consistency regularization: clean view + degraded view
            degraded_crop = (
                self.augmenter(clean_crop.copy())
                if self.augmenter is not None
                else apply_combined_degradation(clean_crop, tier=2)
            )
            tensor_clean = self.preprocessor.to_tensor(clean_crop)
            tensor_deg = self.preprocessor.to_tensor(degraded_crop)
            item = {
                "image": tensor_clean,
                "image_degraded": tensor_deg,
                "label": torch.tensor([float(label)], dtype=torch.float32),
                "generator": generator,
                "video_id": video_id,
                "subject_id": subject_id,
                "dataset_source": dataset_source,
                "filepath": filepath,
            }
            return item

        face_crop = clean_crop
        if self.is_training and self.augmenter is not None:
            face_crop = self.augmenter(face_crop)

        if not self.is_training and self.degradation_fn is not None:
            face_crop = self.degradation_fn(face_crop)

        tensor = self.preprocessor.to_tensor(face_crop)
        target = torch.tensor([float(label)], dtype=torch.float32)

        return {
            "image": tensor,
            "label": target,
            "generator": generator,
            "video_id": video_id,
            "subject_id": subject_id,
            "dataset_source": dataset_source,
            "filepath": filepath,
        }


def _seed_dataloader_worker(worker_id: int) -> None:
    """Seed Python and NumPy RNGs uniquely per PyTorch DataLoader worker process."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
    detect_face: bool = True,
) -> Dict[str, DataLoader]:
    """
    Construct PyTorch DataLoaders for each split in `splits`.
    Guarantees that augmentations and dual-view consistency sampling are enabled
    ONLY on the 'train' split, and prevents BatchNorm1d failures on trailing size-1 batches.
    """
    preprocessor = ImagePreprocessor.from_config(config)
    augmenter = RobustnessAugmenter.from_config(config)

    t_cfg = config.get("training", {})
    d_cfg = config.get("dataset", {})
    cons_cfg = t_cfg.get("consistency_regularization", {})
    use_paired = bool(cons_cfg.get("enabled", False))

    batch_size = int(t_cfg.get("batch_size", 16))
    num_workers = int(d_cfg.get("num_workers", 0))
    pin_memory = bool(d_cfg.get("pin_memory", False)) and torch.cuda.is_available()
    seed = int(config.get("project", {}).get("seed", 42))

    loaders: Dict[str, DataLoader] = {}
    for split_name, split_df in splits.items():
        is_train = split_name == "train"
        dataset = DeepfakeDataset(
            metadata_df=split_df,
            preprocessor=preprocessor,
            augmenter=augmenter if is_train else None,
            is_training=is_train,
            detect_face=detect_face,
            return_paired_views=(is_train and use_paired),
        )
        # Drop trailing batch only if training and final batch would have size 1 (breaks BatchNorm1d)
        drop_last_train = is_train and len(dataset) > batch_size and (len(dataset) % batch_size == 1)
        generator = torch.Generator()
        generator.manual_seed(seed)

        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last_train,
            worker_init_fn=_seed_dataloader_worker if num_workers > 0 else None,
            generator=generator if is_train else None,
        )
    return loaders
