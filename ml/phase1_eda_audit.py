#!/usr/bin/env python3
# pyright: basic
"""Phase 1 EDA, image-integrity, duplicate, and leakage audit."""

import argparse
import itertools
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image, ImageFile
from scipy.stats import pearsonr
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = False
LOGGER = logging.getLogger("phase1_eda_audit")
IMAGE_COLUMNS = [
    "dataset",
    "item_id",
    "filename",
    "valid",
    "width",
    "height",
    "aspect_ratio",
    "mean_luma",
    "dhash_hex",
    "error",
]


class ImageRecord(TypedDict):
    dataset: str
    item_id: str
    filename: str
    valid: bool
    width: int
    height: int
    aspect_ratio: float
    mean_luma: float
    dhash_int: Optional[int]
    dhash_hex: Optional[str]
    error: Optional[str]


class UnionFind:
    """Disjoint-set structure for combining rescuer and visual duplicate groups."""

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def compute_image_stats(task: Tuple[str, str, str]) -> ImageRecord:
    """Validate a JPEG and return dimensions, luminance, and a 64-bit dHash."""
    dataset, item_id, filepath = task
    result: ImageRecord = {
        "dataset": dataset,
        "item_id": item_id,
        "filename": Path(filepath).name,
        "valid": False,
        "width": 0,
        "height": 0,
        "aspect_ratio": 0.0,
        "mean_luma": 0.0,
        "dhash_int": None,
        "dhash_hex": None,
        "error": None,
    }
    try:
        with Image.open(filepath) as image:
            if image.format != "JPEG":
                raise ValueError(f"Expected JPEG, got {image.format!r}")
            image.verify()
        with Image.open(filepath) as image:
            gray = image.convert("L")
            width, height = gray.size
            small = np.asarray(
                gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.uint8
            )
            dhash = 0
            for bit in (small[:, 1:] > small[:, :-1]).flat:
                dhash = (dhash << 1) | int(bit)
            result.update(
                {
                    "valid": True,
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / max(height, 1), 6),
                    "mean_luma": round(float(np.asarray(gray, dtype=np.float32).mean()), 4),
                    "dhash_int": dhash,
                    "dhash_hex": f"{dhash:016x}",
                }
            )
    except Exception as exc:
        # Isolate one damaged image while preserving the failure in the manifest.
        result["error"] = str(exc)[:240]
    return result


def _band_masks(max_hamming: int) -> List[int]:
    """Masks for radius floor(max_hamming / 4) queries in a 16-bit band."""
    radius = min(16, max_hamming // 4)
    masks: List[int] = []
    for distance in range(radius + 1):
        for positions in itertools.combinations(range(16), distance):
            mask = 0
            for position in positions:
                mask |= 1 << position
            masks.append(mask)
    return masks


def find_near_duplicates_banded(
    records: Sequence[ImageRecord], max_hamming: int
) -> Tuple[List[Tuple[int, int, int]], int]:
    """Find all pairs within the threshold using four 16-bit band indexes.

    Querying each band through radius floor(threshold / 4) is complete: for any
    pair within the threshold, at least one of the four bands is within that
    radius. Overfull buckets are intentionally skipped to avoid placeholder
    images producing quadratic work.
    """
    indexes: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(4)]
    hashes: Dict[int, int] = {}
    valid_indices = [
        idx
        for idx, record in enumerate(records)
        if record["valid"] and isinstance(record["dhash_int"], int)
    ]
    for idx in valid_indices:
        image_hash = records[idx]["dhash_int"]
        assert isinstance(image_hash, int)
        hashes[idx] = image_hash
        for band in range(4):
            indexes[band][(image_hash >> (band * 16)) & 0xFFFF].append(idx)

    masks = _band_masks(max_hamming)
    candidate_pairs: set[Tuple[int, int]] = set()
    skipped_buckets: set[Tuple[int, int]] = set()
    for idx in valid_indices:
        image_hash = hashes[idx]
        for band in range(4):
            key = (image_hash >> (band * 16)) & 0xFFFF
            index = indexes[band]
            for mask in masks:
                bucket_key = key ^ mask
                bucket = index.get(bucket_key, [])
                if len(bucket) > 500:
                    skipped_buckets.add((band, bucket_key))
                    continue
                for other_idx in bucket:
                    if other_idx < idx:
                        candidate_pairs.add((other_idx, idx))

    duplicate_pairs: List[Tuple[int, int, int]] = []
    for left, right in candidate_pairs:
        distance = (hashes[left] ^ hashes[right]).bit_count()
        if distance <= max_hamming:
            duplicate_pairs.append((left, right, distance))
    duplicate_pairs.sort()
    return duplicate_pairs, len(skipped_buckets)


def locate_dataset_paths(raw_dir: Path) -> Dict[str, Optional[Path]]:
    """Locate both competition datasets under arbitrary unzip nesting."""
    paths: Dict[str, Optional[Path]] = {
        "adoption_train_csv": None,
        "adoption_train_images": None,
        "adoption_train_sentiment": None,
        "paw_train_csv": None,
        "paw_train_images": None,
    }
    for csv_path in sorted(raw_dir.rglob("train.csv")):
        columns = set(pd.read_csv(csv_path, nrows=0).columns)
        if {"AdoptionSpeed", "PetID", "RescuerID"}.issubset(columns):
            dataset_dir = csv_path.parent.parent if csv_path.parent.name == "train" else csv_path.parent
            paths["adoption_train_csv"] = csv_path
            paths["adoption_train_images"] = dataset_dir / "train_images"
            paths["adoption_train_sentiment"] = dataset_dir / "train_sentiment"
        elif {"Pawpularity", "Id"}.issubset(columns):
            paths["paw_train_csv"] = csv_path
            paths["paw_train_images"] = csv_path.parent / "train"
    return paths


def _image_tasks(
    directory: Optional[Path], dataset: str, item_ids: set[str]
) -> Iterator[Tuple[str, str, str]]:
    if directory is None or not directory.is_dir():
        return
    for filepath in directory.iterdir():
        if not filepath.is_file() or filepath.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        if dataset == "adoption":
            stem = filepath.stem
            suffix = stem.rsplit("-", 1)
            item_id = suffix[0] if len(suffix) == 2 and suffix[1].isdigit() else stem
        else:
            item_id = filepath.stem
        if item_id in item_ids:
            yield dataset, item_id, str(filepath)


def _select_image_tasks(
    paths: Dict[str, Optional[Path]],
    adoption_ids: set[str],
    paw_ids: set[str],
    limit: int,
) -> List[Tuple[str, str, str]]:
    adoption_iter = iter(
        _image_tasks(paths["adoption_train_images"], "adoption", adoption_ids)
    )
    paw_iter = iter(_image_tasks(paths["paw_train_images"], "pawpularity", paw_ids))
    selected: List[Tuple[str, str, str]] = []
    iterators = [adoption_iter, paw_iter]
    exhausted = [False, False]
    turn = 0
    while not all(exhausted) and (limit == 0 or len(selected) < limit):
        index = turn % 2
        turn += 1
        if exhausted[index]:
            continue
        try:
            selected.append(next(iterators[index]))
        except StopIteration:
            exhausted[index] = True
    return selected


def _percentage(numerator: int, denominator: int) -> float:
    return round(numerator * 100.0 / denominator, 2) if denominator else 0.0


def _make_folds(
    frame: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    n_splits: int,
) -> pd.Series:
    if groups.nunique() < n_splits:
        raise ValueError(
            f"Need at least {n_splits} leakage groups; found {groups.nunique()}."
        )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=42
    )
    folds = pd.Series(-1, index=frame.index, dtype="int64")
    split_indices: Iterator[Tuple[NDArray[np.intp], NDArray[np.intp]]] = (
        splitter.split(frame, target, groups=groups)
    )
    for fold_idx, (_, validation_indices) in enumerate(split_indices):
        folds.iloc[validation_indices] = fold_idx
    if (folds < 0).any():
        raise AssertionError("Some rows were not assigned to a validation fold.")
    group_folds: Dict[str, int] = {}
    for group, fold in zip(groups.astype(str), folds):
        previous_fold = group_folds.setdefault(group, int(fold))
        if previous_fold != int(fold):
            raise AssertionError("A leakage group appears in more than one fold.")
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 EDA & Leakage Audit")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/phase1"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 4))
    parser.add_argument("--max-hamming", type=int, default=4)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum images to inspect across both datasets; 0 scans all images.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.n_splits < 2:
        parser.error("--n-splits must be at least 2")
    if not 0 <= args.max_hamming <= 64:
        parser.error("--max-hamming must be between 0 and 64")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    paths = locate_dataset_paths(args.raw_dir)
    LOGGER.info("Detected dataset paths: %s", paths)
    if paths["adoption_train_csv"] is None or paths["paw_train_csv"] is None:
        raise FileNotFoundError(
            f"Could not find both training CSV files under {args.raw_dir}."
        )

    adoption = pd.read_csv(
        paths["adoption_train_csv"],
        dtype={"PetID": "string", "RescuerID": "string"},
    )
    paw = pd.read_csv(paths["paw_train_csv"], dtype={"Id": "string"})
    required_adoption = {
        "PetID",
        "RescuerID",
        "AdoptionSpeed",
        "Type",
        "Description",
        "PhotoAmt",
        "Fee",
    }
    missing_adoption = required_adoption.difference(adoption.columns)
    if missing_adoption:
        raise ValueError(f"Adoption CSV missing columns: {sorted(missing_adoption)}")
    if not {"Id", "Pawpularity"}.issubset(paw.columns):
        raise ValueError("Pawpularity CSV must contain Id and Pawpularity columns.")
    if adoption["PetID"].isna().any() or paw["Id"].isna().any():
        raise ValueError("PetID and Pawpularity Id values must not be missing.")

    rescuer_counts = adoption["RescuerID"].value_counts()
    multi_pet_rescuers = rescuer_counts[rescuer_counts > 1]
    adoption_summary: Dict[str, object] = {
        "rows": int(len(adoption)),
        "unique_pets": int(adoption["PetID"].nunique()),
        "unique_rescuers": int(adoption["RescuerID"].nunique()),
        "adoption_speed_counts": {
            str(key): int(value)
            for key, value in adoption["AdoptionSpeed"].value_counts().sort_index().items()
        },
        "adoption_speed_pct": {
            str(key): round(float(value * 100), 2)
            for key, value in adoption["AdoptionSpeed"]
            .value_counts(normalize=True)
            .sort_index()
            .items()
        },
        "species_counts": {
            str(key): int(value) for key, value in adoption["Type"].value_counts().items()
        },
        "top_10_rescuers_pet_share_pct": _percentage(
            int(rescuer_counts.head(10).sum()), len(adoption)
        ),
        "top_50_rescuers_pet_share_pct": _percentage(
            int(rescuer_counts.head(50).sum()), len(adoption)
        ),
        "multi_pet_rescuers": int(len(multi_pet_rescuers)),
        "multi_pet_rescuers_pct": _percentage(
            int(len(multi_pet_rescuers)), int(rescuer_counts.count())
        ),
        "pets_from_multi_pet_rescuers_pct": _percentage(
            int(adoption["RescuerID"].isin(multi_pet_rescuers.index).sum()),
            len(adoption),
        ),
        "missing_descriptions_pct": round(
            float(
                (
                    adoption["Description"].isna()
                    | adoption["Description"].astype("string").str.strip().eq("")
                ).mean()
                * 100
            ),
            2,
        ),
        "zero_photo_pets": int((adoption["PhotoAmt"] == 0).sum()),
        "fee_greater_than_zero_pct": round(
            float((adoption["Fee"] > 0).mean() * 100), 2
        ),
    }
    sentiment_dir = paths["adoption_train_sentiment"]
    sentiment_ids: set[str] = (
        {filepath.stem for filepath in sentiment_dir.glob("*.json")}
        if sentiment_dir is not None and sentiment_dir.is_dir()
        else set()
    )
    adoption_summary["sentiment_json_coverage_pct"] = _percentage(
        int(adoption["PetID"].isin(sentiment_ids).sum()), len(adoption)
    )

    flag_columns = [column for column in paw.columns if column not in {"Id", "Pawpularity"}]
    if len(flag_columns) != 12:
        raise ValueError(
            f"Expected 12 Pawpularity composition flags; found {len(flag_columns)}."
        )
    flag_prevalence: Dict[str, float] = {}
    flag_correlations: Dict[str, Optional[float]] = {}
    target = paw["Pawpularity"]
    for column in flag_columns:
        values = paw[column]
        unique_values = set(values.dropna().unique())
        if not unique_values.issubset({0, 1}):
            raise ValueError(f"Pawpularity flag {column!r} is not binary.")
        flag_prevalence[column] = round(float(values.mean() * 100), 2)
        correlation_frame = pd.concat([values, target], axis=1).dropna()
        if (
            correlation_frame.iloc[:, 0].nunique() < 2
            or correlation_frame.iloc[:, 1].nunique() < 2
        ):
            flag_correlations[column] = None
        else:
            flag_correlations[column] = round(
                float(
                    pearsonr(
                        correlation_frame.iloc[:, 0],
                        correlation_frame.iloc[:, 1],
                    ).statistic
                ),
                4,
            )
    paw_summary: Dict[str, object] = {
        "rows": int(len(paw)),
        "pawpularity_mean": round(float(target.mean()), 4),
        "pawpularity_std": round(float(target.std()), 4),
        "pawpularity_median": round(float(target.median()), 4),
        "pawpularity_exact_100_count": int((target == 100).sum()),
        "pawpularity_exact_100_pct": round(float((target == 100).mean() * 100), 2),
        "flag_prevalence_pct": flag_prevalence,
        "flag_pearson_corr_with_target": flag_correlations,
    }

    image_tasks = _select_image_tasks(
        paths,
        set(adoption["PetID"].dropna().astype(str)),
        set(paw["Id"].dropna().astype(str)),
        args.limit,
    )
    LOGGER.info(
        "Inspecting %s images across %s worker(s).",
        f"{len(image_tasks):,}",
        args.workers,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        image_records: List[ImageRecord] = list(
            tqdm(
                executor.map(compute_image_stats, image_tasks, chunksize=32),
                total=len(image_tasks),
                desc="Images",
            )
        )
    image_frame = pd.DataFrame(image_records, columns=IMAGE_COLUMNS + ["dhash_int"])
    image_frame.drop(columns=["dhash_int"]).to_parquet(
        args.processed_dir / "image_manifest.parquet", index=False
    )
    image_errors = int((~image_frame["valid"]).sum()) if not image_frame.empty else 0
    near_duplicates, skipped_bucket_count = find_near_duplicates_banded(
        image_records, args.max_hamming
    )
    LOGGER.info(
        "Found %s near-duplicate pairs; skipped %s overfull buckets (>500 entries).",
        len(near_duplicates),
        skipped_bucket_count,
    )

    components = UnionFind()
    pet_to_rescuer: Dict[str, str] = {}
    for pet_id, rescuer_id in zip(adoption["PetID"], adoption["RescuerID"]):
        pet_node = f"adoption:pet:{pet_id}"
        components.find(pet_node)
        if pd.notna(rescuer_id):
            rescuer_node = f"adoption:rescuer:{rescuer_id}"
            components.union(pet_node, rescuer_node)
            pet_to_rescuer[str(pet_id)] = str(rescuer_id)
    for pet_id in paw["Id"].dropna().astype(str):
        components.find(f"pawpularity:pet:{pet_id}")

    duplicate_rows: List[Dict[str, object]] = []
    duplicate_counts = {
        "intra_adoption_cross_pet_pairs": 0,
        "intra_adoption_cross_rescuer_pairs": 0,
        "intra_pawpularity_pairs": 0,
        "cross_dataset_pairs": 0,
    }
    for left_idx, right_idx, distance in near_duplicates:
        left, right = image_records[left_idx], image_records[right_idx]
        dataset_left, dataset_right = left["dataset"], right["dataset"]
        id_left, id_right = str(left["item_id"]), str(right["item_id"])
        if dataset_left == dataset_right == "adoption":
            if id_left == id_right:
                continue
            duplicate_counts["intra_adoption_cross_pet_pairs"] += 1
            if (
                pet_to_rescuer.get(id_left) is not None
                and pet_to_rescuer.get(id_right) is not None
                and pet_to_rescuer.get(id_left) != pet_to_rescuer.get(id_right)
            ):
                duplicate_counts["intra_adoption_cross_rescuer_pairs"] += 1
                pair_type = "intra_adoption_cross_rescuer"
            else:
                pair_type = "intra_adoption_cross_pet"
            node_left = f"adoption:pet:{id_left}"
            node_right = f"adoption:pet:{id_right}"
        elif dataset_left == dataset_right == "pawpularity":
            if id_left == id_right:
                continue
            duplicate_counts["intra_pawpularity_pairs"] += 1
            pair_type = "intra_pawpularity"
            node_left = f"pawpularity:pet:{id_left}"
            node_right = f"pawpularity:pet:{id_right}"
        else:
            duplicate_counts["cross_dataset_pairs"] += 1
            pair_type = "cross_dataset"
            node_left = f"{dataset_left}:pet:{id_left}"
            node_right = f"{dataset_right}:pet:{id_right}"
        components.union(node_left, node_right)
        duplicate_rows.append(
            {
                "dataset_a": dataset_left,
                "id_a": id_left,
                "file_a": left["filename"],
                "dataset_b": dataset_right,
                "id_b": id_right,
                "file_b": right["filename"],
                "hamming_dist": distance,
                "pair_type": pair_type,
            }
        )
    pd.DataFrame(
        duplicate_rows,
        columns=[
            "dataset_a",
            "id_a",
            "file_a",
            "dataset_b",
            "id_b",
            "file_b",
            "hamming_dist",
            "pair_type",
        ],
    ).to_csv(args.out_dir / "duplicate_pairs.csv", index=False)

    adoption_groups = pd.Series(
        [
            components.find(f"adoption:pet:{pet_id}")
            for pet_id in adoption["PetID"].astype(str)
        ],
        index=adoption.index,
    )
    adoption["fold"] = _make_folds(
        adoption, adoption["AdoptionSpeed"], adoption_groups, args.n_splits
    )
    nonmissing_rescuers = adoption[adoption["RescuerID"].notna()]
    rescuer_folds: Dict[str, set[int]] = {}
    for rescuer_id, fold in zip(
        nonmissing_rescuers["RescuerID"].astype(str),
        nonmissing_rescuers["fold"],
    ):
        rescuer_folds.setdefault(rescuer_id, set()).add(int(fold))
    leaked_rescuers = sum(
        len(folds) > 1 for folds in rescuer_folds.values()
    )
    if leaked_rescuers:
        raise AssertionError(
            f"{leaked_rescuers} rescuers appear in multiple validation folds."
        )
    adoption["leakage_group"] = adoption_groups
    adoption[["PetID", "RescuerID", "AdoptionSpeed", "leakage_group", "fold"]].to_csv(
        args.processed_dir / "folds_adoption.csv", index=False
    )

    paw_groups = pd.Series(
        [
            components.find(f"pawpularity:pet:{pet_id}")
            for pet_id in paw["Id"].astype(str)
        ],
        index=paw.index,
    )
    paw_bins = pd.qcut(target, q=10, labels=False, duplicates="drop")
    paw["fold"] = _make_folds(paw, paw_bins, paw_groups, args.n_splits)
    paw["leakage_group"] = paw_groups
    paw[["Id", "Pawpularity", "leakage_group", "fold"]].to_csv(
        args.processed_dir / "folds_pawpularity.csv", index=False
    )

    summary: Dict[str, object] = {
        "adoption_prediction": adoption_summary,
        "pawpularity": paw_summary,
        "images": {
            "total_scanned": int(len(image_frame)),
            "image_errors": image_errors,
            "adoption_images_valid": int(
                ((image_frame["dataset"] == "adoption") & image_frame["valid"]).sum()
            ),
            "pawpularity_images_valid": int(
                ((image_frame["dataset"] == "pawpularity") & image_frame["valid"]).sum()
            ),
            "near_dup_hamming_threshold": args.max_hamming,
            **duplicate_counts,
            "skipped_overfull_buckets": skipped_bucket_count,
        },
        "validation_integrity": {
            "n_splits": args.n_splits,
            "adoption_unique_leakage_groups": int(adoption_groups.nunique()),
            "adoption_leaked_rescuers_across_folds": leaked_rescuers,
            "adoption_fold_sizes": {
                str(key): int(value)
                for key, value in adoption["fold"].value_counts().sort_index().items()
            },
            "pawpularity_unique_leakage_groups": int(paw_groups.nunique()),
            "pawpularity_fold_sizes": {
                str(key): int(value)
                for key, value in paw["fold"].value_counts().sort_index().items()
            },
        },
    }
    summary_path = args.out_dir / "eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, allow_nan=False)
        summary_file.write("\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    LOGGER.info("Phase 1 audit complete; report saved to %s", summary_path)


if __name__ == "__main__":
    main()
