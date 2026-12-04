"""LoveDA dataset inspection, deterministic tile-level splitting, and PyTorch Dataset.

Official LoveDA mask encoding (NeurIPS 2021):
  Raw 0 -> No-Data (mapped to IGNORE_INDEX = 255, excluded from loss & all metrics)
  Raw 1 -> Background (mapped to 0)
  Raw 2 -> Building   (mapped to 1)
  Raw 3 -> Road       (mapped to 2)
  Raw 4 -> Water      (mapped to 3)
  Raw 5 -> Barren     (mapped to 4)
  Raw 6 -> Forest     (mapped to 5)
  Raw 7 -> Agriculture(mapped to 6)

Critical design rule:
  - Splits are created and saved to JSON at the ORIGINAL 1024x1024 tile level BEFORE
    any cropping, so windows from the same tile never leak across train_inner and val_inner.
  - Official Val is saved in a separate locked manifest and NOT used for hyperparameter
    tuning or architecture iteration during the pilot phase.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = 255
NUM_CLASSES = 7
CLASS_NAMES = (
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Forest",
    "Agriculture",
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def remap_loveda_mask(raw_mask: np.ndarray) -> np.ndarray:
    """Maps raw LoveDA mask {0..7} -> {255 (ignore), 0..6}. Raises on invalid codes."""
    raw = raw_mask.astype(np.int32)
    unique_vals = set(np.unique(raw).tolist())
    invalid = unique_vals - {0, 1, 2, 3, 4, 5, 6, 7}
    if invalid:
        raise ValueError(f"Unexpected raw LoveDA mask values: {sorted(invalid)}")
    mapped = np.full(raw.shape, IGNORE_INDEX, dtype=np.uint8)
    valid = raw > 0
    mapped[valid] = (raw[valid] - 1).astype(np.uint8)
    return mapped


def _discover_domain_pairs(split_dir: Path, domain: str) -> List[Dict[str, str]]:
    img_dir = split_dir / domain / "images_png"
    mask_dir = split_dir / domain / "masks_png"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Expected LoveDA directories missing: {img_dir} and/or {mask_dir}"
        )

    img_files = sorted(img_dir.glob("*.png"), key=lambda p: (len(p.stem), p.stem))
    records: List[Dict[str, str]] = []
    for img_path in img_files:
        mask_path = mask_dir / img_path.name
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for image {img_path}: expected {mask_path}")
        records.append(
            {
                "id": f"{domain.lower()}_{img_path.stem}",
                "domain": domain,
                "image": str(img_path),
                "mask": str(mask_path),
            }
        )
    return records


def inspect_loveda_root(data_root: Path) -> Dict[str, object]:
    """Verifies directory layout, pair counts, image shape, and raw mask value mapping."""
    data_root = Path(data_root)
    train_dir = data_root / "Train"
    val_dir = data_root / "Val"

    summary: Dict[str, object] = {
        "data_root": str(data_root),
        "train_exists": train_dir.is_dir(),
        "val_exists": val_dir.is_dir(),
    }
    if not train_dir.is_dir():
        return summary

    train_urban = _discover_domain_pairs(train_dir, "Urban")
    train_rural = _discover_domain_pairs(train_dir, "Rural")
    summary["train_urban_count"] = len(train_urban)
    summary["train_rural_count"] = len(train_rural)
    summary["train_total"] = len(train_urban) + len(train_rural)

    if val_dir.is_dir():
        val_urban = _discover_domain_pairs(val_dir, "Urban")
        val_rural = _discover_domain_pairs(val_dir, "Rural")
        summary["val_urban_count"] = len(val_urban)
        summary["val_rural_count"] = len(val_rural)
        summary["val_total"] = len(val_urban) + len(val_rural)

    # Verify one sample mask & image explicitly
    sample = train_urban[0]
    img = np.array(Image.open(sample["image"]))
    raw_mask = np.array(Image.open(sample["mask"]))
    mapped_mask = remap_loveda_mask(raw_mask)
    raw_vals, raw_counts = np.unique(raw_mask, return_counts=True)
    mapped_vals, mapped_counts = np.unique(mapped_mask, return_counts=True)
    summary["sample_check"] = {
        "sample_id": sample["id"],
        "image_shape": list(img.shape),
        "image_dtype": str(img.dtype),
        "mask_shape": list(raw_mask.shape),
        "mask_dtype": str(raw_mask.dtype),
        "raw_unique_counts": {int(k): int(v) for k, v in zip(raw_vals, raw_counts)},
        "mapped_unique_counts": {int(k): int(v) for k, v in zip(mapped_vals, mapped_counts)},
        "ignore_index": IGNORE_INDEX,
        "class_names": list(CLASS_NAMES),
    }
    return summary


def validate_split_payload(
    payload: Dict[str, object],
    require_official_val: bool = True,
    check_files_exist: bool = True,
) -> None:
    """Validates split integrity: non-empty splits, file existence, and strict mutual disjointness."""
    train_inner = payload.get("train_inner", [])
    val_inner = payload.get("val_inner", [])
    official_val = payload.get("official_val_locked", [])

    if not train_inner or not val_inner:
        raise ValueError("Split manifest has empty train_inner or val_inner.")
    if require_official_val and not official_val:
        raise ValueError(
            "Split manifest has empty official_val_locked. Ensure BOTH Train.zip and Val.zip "
            "are extracted before creating the split manifest (or delete stale manifest and regenerate)."
        )

    def _keys(recs: Sequence[Dict[str, str]]) -> set:
        return {str(Path(r["image"]).resolve()) for r in recs}

    train_ids = {r["id"] for r in train_inner}
    val_ids = {r["id"] for r in val_inner}
    overlap_inner = train_ids & val_ids
    if overlap_inner:
        raise ValueError(f"Tile overlap between train_inner and val_inner: {sorted(overlap_inner)[:5]}")

    train_paths = _keys(train_inner)
    val_paths = _keys(val_inner)
    off_paths = _keys(official_val)
    if train_paths & val_paths:
        raise ValueError("Image path overlap between train_inner and val_inner.")
    if (train_paths | val_paths) & off_paths:
        raise ValueError("Image path overlap between Train splits and official_val_locked.")

    if check_files_exist:
        for split_name, recs in (
            ("train_inner", train_inner),
            ("val_inner", val_inner),
            ("official_val_locked", official_val),
        ):
            for r in recs:
                if not Path(r["image"]).is_file() or not Path(r["mask"]).is_file():
                    raise FileNotFoundError(
                        f"Split '{split_name}' references missing file: {r['image']} / {r['mask']}"
                    )


def create_or_load_splits(
    data_root: Path,
    split_file: Path,
    val_ratio: float = 0.15,
    split_seed: int = 42,
    require_official_val: bool = True,
) -> Dict[str, object]:
    """Creates (or reloads & validates) deterministic tile-level splits from official LoveDA Train/Val.

    Official Train is partitioned stratified by domain (Urban/Rural) into:
      - train_inner (default 85%)
      - val_inner   (default 15%, used for pilot comparison & hyperparameter selection)
    Official Val is recorded separately as:
      - official_val_locked (held out until configuration is locked)

    By default, requires BOTH Train and Val directories to exist so a stale manifest
    with empty official_val_locked is never accidentally persisted.
    """
    split_file = Path(split_file)
    data_root = Path(data_root)
    resolved_root = str(data_root.resolve())

    if split_file.is_file():
        with split_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        saved_root = payload.get("data_root")
        if payload.get("path_base") == "data_root":
            root = Path(resolved_root)
            for split_name in ("train_inner", "val_inner", "official_val_locked"):
                for record in payload.get(split_name, []):
                    for field in ("image", "mask"):
                        relative = Path(record[field])
                        candidate = (root / relative).resolve()
                        if relative.is_absolute() or not candidate.is_relative_to(root):
                            raise ValueError(f"Invalid relative LoveDA path: {relative}")
                        record[field] = str(candidate)
            payload["data_root"] = resolved_root
        elif not saved_root or str(Path(saved_root).resolve()) != resolved_root:
            raise ValueError(
                f"Split manifest {split_file} belongs to data_root={saved_root!r}, "
                f"which conflicts with requested data_root={resolved_root!r}."
            )
        if int(payload.get("split_seed", -1)) != int(split_seed):
            raise ValueError(
                f"Split manifest {split_file} has split_seed={payload.get('split_seed')}, "
                f"which conflicts with requested split_seed={split_seed}."
            )
        if abs(float(payload.get("val_ratio", -1.0)) - float(val_ratio)) > 1e-9:
            raise ValueError(
                f"Split manifest {split_file} has val_ratio={payload.get('val_ratio')}, "
                f"which conflicts with requested val_ratio={val_ratio}."
            )
        # Guard against stale manifest missing official_val_locked when Val now exists
        if require_official_val and not payload.get("official_val_locked"):
            raise ValueError(
                f"Existing split file {split_file} has empty official_val_locked. "
                "Delete it and regenerate after extracting both Train.zip and Val.zip."
            )
        validate_split_payload(payload, require_official_val=require_official_val, check_files_exist=True)
        return payload

    if not (data_root / "Train").is_dir():
        raise FileNotFoundError(f"LoveDA Train directory missing under {data_root}")
    if require_official_val and not (data_root / "Val").is_dir():
        raise FileNotFoundError(
            f"LoveDA Val directory missing under {data_root}. Extract BOTH Train.zip and Val.zip "
            "before creating the split manifest so official_val_locked is populated."
        )

    train_urban = _discover_domain_pairs(data_root / "Train", "Urban")
    train_rural = _discover_domain_pairs(data_root / "Train", "Rural")

    rng = random.Random(split_seed)
    train_inner: List[Dict[str, str]] = []
    val_inner: List[Dict[str, str]] = []

    for domain_records in (train_urban, train_rural):
        shuffled = list(domain_records)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
        val_inner.extend(shuffled[:n_val])
        train_inner.extend(shuffled[n_val:])

    # Keep deterministic sorted order inside each split
    train_inner.sort(key=lambda r: r["id"])
    val_inner.sort(key=lambda r: r["id"])

    official_val_locked: List[Dict[str, str]] = []
    if (data_root / "Val").is_dir():
        official_val_locked = (
            _discover_domain_pairs(data_root / "Val", "Urban")
            + _discover_domain_pairs(data_root / "Val", "Rural")
        )
        official_val_locked.sort(key=lambda r: r["id"])

    payload = {
        "dataset": "LoveDA",
        "data_root": resolved_root,
        "split_granularity": "tile_level_1024x1024",
        "note": (
            "Stratified tile-level holdout from official LoveDA Train (no scene/district "
            "metadata in standard PNG release). All crops from a tile remain in the same split. "
            "Official Val is spatially independent per NeurIPS 2021 paper and kept locked."
        ),
        "split_seed": split_seed,
        "val_ratio": val_ratio,
        "official_expected_counts": {"train_total": 2522, "val_total": 1669},
        "counts": {
            "train_inner": len(train_inner),
            "val_inner": len(val_inner),
            "train_total": len(train_inner) + len(val_inner),
            "official_val_locked": len(official_val_locked),
        },
        "train_inner": train_inner,
        "val_inner": val_inner,
        "official_val_locked": official_val_locked,
    }
    validate_split_payload(payload, require_official_val=require_official_val, check_files_exist=True)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    with split_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


class LoveDATrainDataset(Dataset):
    """Random-crop training dataset operating strictly on pre-saved tile lists."""

    def __init__(
        self,
        records: Sequence[Dict[str, str]],
        crop_size: int = 448,
        scale_range: Tuple[float, float] = (0.75, 1.25),
    ) -> None:
        self.records = list(records)
        self.crop_size = int(crop_size)
        self.scale_range = scale_range

    def __len__(self) -> int:
        return len(self.records)

    def _random_scale_crop(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        nh = max(self.crop_size, int(round(h * scale)))
        nw = max(self.crop_size, int(round(w * scale)))

        if nh != h or nw != w:
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        top = random.randint(0, nh - self.crop_size)
        left = random.randint(0, nw - self.crop_size)
        img = img[top : top + self.crop_size, left : left + self.crop_size]
        mask = mask[top : top + self.crop_size, left : left + self.crop_size]
        return img, mask

    def _augment(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Random horizontal flip
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])
        # Random vertical flip
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[::-1, :, :])
            mask = np.ascontiguousarray(mask[::-1, :])
        # Random 90-degree rotation (valid for nadir remote sensing imagery)
        k = random.randint(0, 3)
        if k > 0:
            img = np.ascontiguousarray(np.rot90(img, k))
            mask = np.ascontiguousarray(np.rot90(mask, k))
        return img, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        rec = self.records[idx]
        img = np.array(Image.open(rec["image"]).convert("RGB"))
        raw_mask = np.array(Image.open(rec["mask"]))
        mask = remap_loveda_mask(raw_mask)

        img, mask = self._random_scale_crop(img, mask)
        img, mask = self._augment(img, mask)

        img_f = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1))
        mask_t = torch.from_numpy(mask.astype(np.int64))
        return img_t, mask_t, rec["id"]


class LoveDAEvalDataset(Dataset):
    """Full-tile evaluation dataset (returns full 1024x1024 normalized image + mapped mask)."""

    def __init__(self, records: Sequence[Dict[str, str]]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        rec = self.records[idx]
        img = np.array(Image.open(rec["image"]).convert("RGB"))
        raw_mask = np.array(Image.open(rec["mask"]))
        mask = remap_loveda_mask(raw_mask)

        img_f = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1))
        mask_t = torch.from_numpy(mask.astype(np.int64))
        return img_t, mask_t, rec["id"], rec["domain"]
