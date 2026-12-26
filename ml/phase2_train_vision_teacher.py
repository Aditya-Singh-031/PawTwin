#!/usr/bin/env python3
"""Train a multi-task Pawpularity vision teacher on leakage-aligned folds."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

CACHE_DIR = Path("/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/cache")
CPU_PYTHON = Path(
    os.environ.get(
        "PAWTWIN_CPU_PYTHON",
        "/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin/bin/python",
    )
)
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TORCH_HOME"] = str(CACHE_DIR)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MODEL_NAME = "convnext_small.fb_in22k_ft_in1k"
FLAG_NAMES = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_parquet(frame: pd.DataFrame, output_path: Path) -> None:
    if not CPU_PYTHON.is_file():
        raise FileNotFoundError(f"CPU environment Python is unavailable: {CPU_PYTHON}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = {str(column): str(dtype) for column, dtype in frame.dtypes.items()}
    writer = """
import json
import sys
import pandas as pd

schema = json.loads(sys.argv[2])
strings = {
    name: "string"
    for name, kind in schema.items()
    if kind in ("object", "string", "bool")
}
data = pd.read_csv(sys.stdin, dtype=strings)
for name, kind in schema.items():
    if kind == "bool":
        data[name] = data[name].map({"True": True, "False": False}).astype(bool)
    elif kind.startswith(("int", "uint")):
        data[name] = pd.to_numeric(data[name], errors="raise").astype(kind)
    elif kind.startswith("float"):
        data[name] = pd.to_numeric(data[name], errors="coerce").astype(kind)
    elif kind in ("object", "string"):
        data[name] = data[name].astype("string")
data.to_parquet(sys.argv[1], index=False)
"""
    # The GPU environment intentionally omits Arrow; use the CPU environment only to serialize.
    subprocess.run(
        [str(CPU_PYTHON), "-c", writer, str(output_path), json.dumps(schema)],
        input=frame.to_csv(index=False, float_format="%.17g"),
        text=True,
        check=True,
    )


def _find_csv(root: Path, required: set[str]) -> Path:
    for path in sorted(root.rglob("train.csv")):
        if required.issubset(pd.read_csv(path, nrows=0).columns):
            return path
    raise FileNotFoundError(f"No train.csv under {root} contains {sorted(required)}")


def _image_directory(csv_path: Path, folder: str) -> Path:
    candidates = [csv_path.parent / folder, csv_path.parent.parent / folder]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    for candidate in csv_path.parents:
        matches = list(candidate.rglob(folder))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {folder!r} images near {csv_path}")


def _image_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
            ),
        ]
    )


class PawDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_dir: Path, transform: transforms.Compose):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        path = self.image_dir / f"{row['Id']}.jpg"
        if not path.is_file():
            raise FileNotFoundError(f"Missing Pawpularity image: {path}")
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        target = torch.tensor(float(row["Pawpularity"]) / 100.0, dtype=torch.float32)
        flags = torch.tensor(row[FLAG_NAMES].to_numpy(dtype=np.float32), dtype=torch.float32)
        return tensor, target, flags, str(row["Id"])


class AdoptionImageDataset(Dataset):
    def __init__(self, records: list[tuple[str, Path | None]], transform: transforms.Compose):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        pet_id, path = self.records[index]
        if path is None:
            return torch.zeros((3, 224, 224), dtype=torch.float32), pet_id, False
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), pet_id, True


class MultiTaskTeacher(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        self.backbone = timm.create_model(
            MODEL_NAME, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        feature_count = int(self.backbone.num_features)
        self.pawpularity_head = nn.Linear(feature_count, 1)
        self.attribute_head = nn.Linear(feature_count, len(FLAG_NAMES))
        self.embedding_projection = nn.Linear(feature_count, 128)
        self.embedding_decoder = nn.Linear(128, feature_count)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        raw_embedding = self.embedding_projection(features)
        embedding = F.normalize(raw_embedding, p=2, dim=1)
        return {
            "pawpularity": self.pawpularity_head(features).squeeze(1),
            "attributes": self.attribute_head(features),
            "embedding": embedding,
            "reconstruction": self.embedding_decoder(embedding),
            "features": features,
        }


def _loader(frame: pd.DataFrame, image_dir: Path, batch_size: int, workers: int, shuffle: bool):
    return DataLoader(
        PawDataset(frame, image_dir, _image_transform()),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=workers > 0,
    )


def _loader_predictions(
    model: MultiTaskTeacher, loader: DataLoader
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids: list[str] = []
    scores: list[np.ndarray] = []
    attributes: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for images, target, _, item_ids in loader:
            images = images.to(DEVICE, non_blocking=True)
            if DEVICE.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    output = model(images)
            else:
                output = model(images)
            ids.extend(item_ids)
            targets.append(target.numpy())
            scores.append(torch.sigmoid(output["pawpularity"]).float().cpu().numpy() * 100.0)
            attributes.append(torch.sigmoid(output["attributes"]).float().cpu().numpy())
            embeddings.append(output["embedding"].float().cpu().numpy())
    return (
        ids,
        np.concatenate(targets),
        np.concatenate(scores),
        np.concatenate(attributes),
        np.concatenate(embeddings),
    )


def _macro_metrics(scores: np.ndarray, flags: np.ndarray) -> dict:
    flag_auc = {}
    for idx, name in enumerate(FLAG_NAMES):
        try:
            flag_auc[name] = float(roc_auc_score(flags[:, idx], scores[:, idx]))
        except ValueError:
            flag_auc[name] = None
    valid = [value for value in flag_auc.values() if value is not None]
    return {
        "macro_roc_auc": float(np.mean(valid)) if valid else None,
        "per_flag_auc": flag_auc,
    }


def _limit_per_fold(frame: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    selected = frame.copy()
    if limit is None:
        return selected
    return (
        selected.sort_values("Id")
        .groupby("fold", sort=True, group_keys=False)
        .head(limit)
        .reset_index(drop=True)
    )


def _warmup_cosine(
    optimizer: torch.optim.Optimizer, total_steps: int
) -> torch.optim.lr_scheduler.SequentialLR:
    warmup_steps = max(1, int(total_steps * 0.05))
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps - warmup_steps)
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )


def _baseline(
    frame: pd.DataFrame, image_dir: Path, folds: Sequence[int], args: argparse.Namespace
) -> dict:
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, global_pool="avg").to(DEVICE)
    model.eval()
    dataset = PawDataset(frame, image_dir, _image_transform())
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    vectors: list[np.ndarray] = []
    with torch.no_grad():
        for images, _, _, _ in loader:
            images = images.to(DEVICE, non_blocking=True)
            if DEVICE.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    features = model(images)
            else:
                features = model(images)
            vectors.append(features.float().cpu().numpy())
    features = np.concatenate(vectors)
    metrics: dict[str, object] = {"model": MODEL_NAME, "folds": {}}
    fold_array = frame["fold"].to_numpy(dtype=int)
    target = frame["Pawpularity"].to_numpy(dtype=float)
    for fold in folds:
        train = fold_array != fold
        valid = fold_array == fold
        ridge = Ridge(alpha=10.0)
        ridge.fit(features[train], target[train])
        pred = np.clip(ridge.predict(features[valid]), 0, 100)
        metrics["folds"][str(fold)] = {
            "rmse": float(mean_squared_error(target[valid], pred) ** 0.5),
            "mae": float(mean_absolute_error(target[valid], pred)),
            "train_rows": int(train.sum()),
            "validation_rows": int(valid.sum()),
            "backbone": "frozen",
        }
    return metrics


def _load_adoption_records(
    raw_dir: Path,
) -> tuple[pd.DataFrame, Path, list[tuple[str, Path | None]]]:
    train_csv = _find_csv(raw_dir, {"PetID", "AdoptionSpeed", "RescuerID"})
    adoption = pd.read_csv(train_csv, dtype={"PetID": "string"})
    image_dir = _image_directory(train_csv, "train_images")
    records: list[tuple[str, Path | None]] = []
    for pet_id in adoption["PetID"].astype(str):
        matches = sorted(image_dir.glob(f"{pet_id}-*.jpg"))
        matches.sort(
            key=lambda path: (
                int(path.stem.rsplit("-", 1)[1])
                if path.stem.rsplit("-", 1)[-1].isdigit()
                else 1,
                path.name,
            )
        )
        records.append((pet_id, matches[0] if matches else None))
    return adoption, image_dir, records


def _extract_adoption_features(
    checkpoint_paths: Sequence[Path],
    raw_dir: Path,
    folds_path: Path,
    args: argparse.Namespace,
) -> None:
    adoption, _, records = _load_adoption_records(raw_dir)
    adoption_folds = pd.read_csv(folds_path, dtype={"PetID": "string"})
    if adoption_folds["PetID"].duplicated().any():
        raise ValueError(f"Duplicate PetID values in {folds_path}")
    fold_by_pet = dict(zip(adoption_folds["PetID"].astype(str), adoption_folds["fold"].astype(int)))
    if set(adoption["PetID"].astype(str)) != set(fold_by_pet):
        raise ValueError(f"{folds_path} does not exactly cover the Adoption training rows.")
    checkpoint_folds = {
        int(torch.load(path, map_location="cpu")["fold"]) for path in checkpoint_paths
    }
    if checkpoint_folds != set(fold_by_pet.values()):
        raise ValueError(
            "Fold-safe Adoption extraction requires a checkpoint for each Adoption fold; "
            f"found {sorted(checkpoint_folds)}."
        )
    loader = DataLoader(
        AdoptionImageDataset(records, _image_transform()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    collected: dict[str, list[tuple[np.ndarray, float, np.ndarray]]] = {
        pet_id: [] for pet_id, _ in records
    }
    for checkpoint in checkpoint_paths:
        model = MultiTaskTeacher(pretrained=False).to(DEVICE)
        state = torch.load(checkpoint, map_location=DEVICE)
        checkpoint_fold = int(state["fold"])
        model.load_state_dict(state["model_state"])
        model.eval()
        with torch.no_grad():
            for images, pet_ids, available in loader:
                images = images.to(DEVICE, non_blocking=True)
                if DEVICE.type == "cuda":
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        output = model(images)
                else:
                    output = model(images)
                probabilities = torch.sigmoid(output["attributes"]).float().cpu().numpy()
                embeddings = output["embedding"].float().cpu().numpy()
                paw_scores = torch.sigmoid(output["pawpularity"]).float().cpu().numpy() * 100
                for index, (pet_id, has_image) in enumerate(zip(pet_ids, available)):
                    if has_image and fold_by_pet[pet_id] == checkpoint_fold:
                        collected[pet_id].append(
                            (embeddings[index], float(paw_scores[index]), probabilities[index])
                        )
        del model
    records_out = []
    for pet_id, predictions in collected.items():
        if predictions:
            embedding = np.mean([item[0] for item in predictions], axis=0)
            embedding /= max(float(np.linalg.norm(embedding)), 1e-12)
            paw_score = float(np.mean([item[1] for item in predictions]))
            diagnostic = np.mean([item[2] for item in predictions], axis=0)
        else:
            embedding = np.zeros(128, dtype=float)
            paw_score = np.nan
            diagnostic = np.full(len(FLAG_NAMES), np.nan)
        result = {
            "PetID": pet_id,
            "vision_model_fold": fold_by_pet[pet_id],
            "has_primary_image": bool(predictions),
            "predicted_pawpularity": paw_score,
        }
        result.update({f"embedding_{index:03d}": float(value) for index, value in enumerate(embedding)})
        result.update(
            {
                f"diagnostic_{name.lower().replace(' ', '_')}": float(value)
                for name, value in zip(FLAG_NAMES, diagnostic)
            }
        )
        records_out.append(result)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_parquet(
        pd.DataFrame(records_out), args.out_dir / "adoption_vision_features.parquet"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--folds-file", type=Path, default=Path("data/processed/folds_pawpularity_aligned.csv"))
    parser.add_argument("--adoption-folds-file", type=Path, default=Path("data/processed/folds_adoption.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/phase2"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("ml/checkpoints/phase2"))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Cap rows per fold for smoke testing.")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--extract-adoption-embeddings", action="store_true")
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Extract fold-safe Adoption features from existing fold checkpoints without retraining.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("--epochs and --batch-size must be positive; --workers cannot be negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    raw_dir = args.raw_dir
    paw_csv = _find_csv(raw_dir, {"Id", "Pawpularity"})
    image_dir = _image_directory(paw_csv, "train")
    paw = pd.read_csv(paw_csv, dtype={"Id": "string"})
    folds = pd.read_csv(args.folds_file, dtype={"Id": "string"})
    data = paw.merge(folds[["Id", "fold"]], on="Id", how="inner", validate="one_to_one")
    if len(data) != len(paw):
        raise ValueError("Aligned fold file does not cover every Pawpularity training image.")
    data = _limit_per_fold(data, args.limit)
    missing_folds = set(args.folds).difference(set(data["fold"].astype(int)))
    if missing_folds:
        raise ValueError(f"No rows available for requested folds {sorted(missing_folds)}")
    if DEVICE.type != "cuda":
        raise RuntimeError("Vision training requires a CUDA GPU; use the PARAM Himalaya GPU partition.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if args.extract_only:
        if not args.extract_adoption_embeddings:
            parser.error("--extract-only requires --extract-adoption-embeddings")
        checkpoint_paths = sorted(args.checkpoint_dir.glob("convnext_small_fold*.pth"))
        if {int(torch.load(path, map_location="cpu")["fold"]) for path in checkpoint_paths} != set(range(5)):
            raise FileNotFoundError("Fold-safe Adoption extraction requires all five Phase 2 checkpoints.")
        _extract_adoption_features(
            checkpoint_paths, raw_dir, args.adoption_folds_file, args
        )
        return
    metrics_path = args.out_dir / "vision_teacher_metrics.json"
    previous: dict = {}
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8") as stream:
            previous = json.load(stream)
    if args.baseline_only:
        baseline_data = pd.read_csv(paw_csv, dtype={"Id": "string"}).merge(
            folds[["Id", "fold"]], on="Id", how="inner", validate="one_to_one"
        )
        baseline_data = _limit_per_fold(baseline_data, args.limit)
        result = {
            "model": MODEL_NAME,
            "frozen_baseline": _baseline(baseline_data, image_dir, args.folds, args),
        }
        with metrics_path.open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(result, indent=2))
        return

    results: dict[str, object] = {
        "model": MODEL_NAME,
        "input_size": 224,
        "batch_size": args.batch_size,
        "precision": "FP16 AMP",
        "frozen_baseline": previous.get("frozen_baseline"),
        "folds": {},
    }
    oof_rows = []
    checkpoint_paths = []
    for fold in args.folds:
        train = data.loc[data["fold"] != fold].copy()
        valid = data.loc[data["fold"] == fold].copy()
        if train.empty or valid.empty:
            raise ValueError(f"Fold {fold} has empty train or validation data after limiting.")
        train_loader = _loader(train, image_dir, args.batch_size, args.workers, True)
        valid_loader = _loader(valid, image_dir, args.batch_size, args.workers, False)
        model = MultiTaskTeacher(pretrained=True).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        total_steps = args.epochs * len(train_loader)
        scheduler = _warmup_cosine(optimizer, total_steps)
        scaler = torch.cuda.amp.GradScaler()
        regression_loss = nn.BCEWithLogitsLoss()
        attribute_loss = nn.BCEWithLogitsLoss()
        best_rmse = float("inf")
        checkpoint = args.checkpoint_dir / f"convnext_small_fold{fold}.pth"
        for epoch in range(args.epochs):
            model.train()
            losses = []
            for images, target, flags, _ in train_loader:
                images = images.to(DEVICE, non_blocking=True)
                target = target.to(DEVICE, non_blocking=True)
                flags = flags.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    output = model(images)
                    loss = regression_loss(output["pawpularity"], target)
                    loss = loss + 0.35 * attribute_loss(output["attributes"], flags)
                    loss = loss + 0.01 * F.mse_loss(
                        output["reconstruction"], output["features"].detach()
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                losses.append(float(loss.detach().float().cpu()))

            ids, normalized_target, score, attr_pred, embeddings = _loader_predictions(model, valid_loader)
            target = normalized_target * 100.0
            rmse = float(mean_squared_error(target, score) ** 0.5)
            if rmse < best_rmse:
                best_rmse = rmse
                torch.save(
                    {"model_state": model.state_dict(), "fold": fold, "val_rmse": rmse},
                    checkpoint,
                )
            print(
                f"fold={fold} epoch={epoch + 1}/{args.epochs} "
                f"loss={np.mean(losses):.4f} val_rmse={rmse:.4f}"
            )

        saved = torch.load(checkpoint, map_location=DEVICE)
        model.load_state_dict(saved["model_state"])
        ids, normalized_target, score, attr_pred, embeddings = _loader_predictions(model, valid_loader)
        targets = normalized_target * 100.0
        actual_flags = valid.set_index("Id").loc[ids, FLAG_NAMES].to_numpy(dtype=float)
        attribute_results = _macro_metrics(attr_pred, actual_flags)
        metric = {
            "pawpularity": {
                "rmse": float(mean_squared_error(targets, score) ** 0.5),
                "mae": float(mean_absolute_error(targets, score)),
                "spearman_r": (
                    float(spearmanr(targets, score).statistic)
                    if len(np.unique(targets)) > 1
                    else None
                ),
            },
            "diagnostic_attributes": attribute_results,
            "best_checkpoint": str(checkpoint),
        }
        results["folds"][str(fold)] = metric
        for index, item_id in enumerate(ids):
            row = {
                "Id": item_id,
                "fold": fold,
                "Pawpularity": float(targets[index]),
                "predicted_pawpularity": float(score[index]),
            }
            for flag_index, name in enumerate(FLAG_NAMES):
                slug = name.lower().replace(" ", "_")
                row[f"target_{slug}"] = float(actual_flags[index, flag_index])
                row[f"predicted_{slug}"] = float(attr_pred[index, flag_index])
            row.update(
                {f"embedding_{idx:03d}": float(value) for idx, value in enumerate(embeddings[index])}
            )
            oof_rows.append(row)
        checkpoint_paths.append(checkpoint)
        del model, optimizer, scheduler, scaler, train_loader, valid_loader
        torch.cuda.empty_cache()

    oof = pd.DataFrame(oof_rows)
    _write_parquet(oof, args.out_dir / "oof_pawpularity_teacher.parquet")
    if args.extract_adoption_embeddings:
        _extract_adoption_features(
            checkpoint_paths, raw_dir, args.adoption_folds_file, args
        )
    results["oof_rows"] = len(oof)
    results["folds_trained"] = list(args.folds)
    with metrics_path.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
