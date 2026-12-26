#!/usr/bin/env python3
"""Train 384px V100 vision teachers and export fold-safe teacher targets."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path

CACHE_DIR = Path("/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/cache")
CPU_PYTHON = Path("/scratch/adityas.sbb.iitmandi/miniforge3/envs/pawtwin/bin/python")
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TORCH_HOME"] = str(CACHE_DIR)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

FLAG_NAMES = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
BACKBONES = {
    "convnext_small_384": "convnext_small.fb_in22k_ft_in1k_384",
    "swin_base_384": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    if not CPU_PYTHON.is_file():
        raise FileNotFoundError(f"CPU environment Python is unavailable: {CPU_PYTHON}")
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = {str(column): str(dtype) for column, dtype in frame.dtypes.items()}
    writer = """
import json, sys
import pandas as pd
schema = json.loads(sys.argv[2])
strings = {name: "string" for name, kind in schema.items() if kind in ("object", "string", "bool")}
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
    subprocess.run(
        [str(CPU_PYTHON), "-c", writer, str(path), json.dumps(schema)],
        input=frame.to_csv(index=False, float_format="%.17g"),
        text=True,
        check=True,
    )


def _find_csv(root: Path, required: set[str]) -> Path:
    for path in sorted(root.rglob("train.csv")):
        if required.issubset(pd.read_csv(path, nrows=0).columns):
            return path
    raise FileNotFoundError(f"No train.csv under {root} contains {sorted(required)}")


def _find_image_dir(csv_path: Path, folder: str) -> Path:
    for candidate in (csv_path.parent / folder, csv_path.parent.parent / folder):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Cannot locate {folder} next to {csv_path}")


def _transform(train: bool) -> transforms.Compose:
    operations: list[object] = [transforms.Resize((384, 384))]
    if train:
        operations.extend(
            [
                transforms.RandAugment(num_ops=2, magnitude=7),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                transforms.RandomHorizontalFlip(),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return transforms.Compose(operations)


class PawDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_dir: Path, transform: transforms.Compose):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_path = self.image_dir / f"{row['Id']}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing Pawpularity image: {image_path}")
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        target = torch.tensor(float(row["Pawpularity"]) / 100.0, dtype=torch.float32)
        flags = torch.tensor(row[FLAG_NAMES].to_numpy(dtype=np.float32), dtype=torch.float32)
        return tensor, target, flags, str(row["Id"])


class AdoptionDataset(Dataset):
    def __init__(self, records: list[tuple[str, Path | None]]):
        self.records = records
        self.transform = _transform(False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        pet_id, path = self.records[index]
        if path is None:
            return torch.zeros((3, 384, 384), dtype=torch.float32), pet_id, False
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), pet_id, True


class VisionTeacher(nn.Module):
    def __init__(self, model_name: str, pretrained: bool, grad_checkpoint: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        if grad_checkpoint and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing()
        self.paw_head = nn.Linear(int(self.backbone.num_features), 1)
        self.attr_head = nn.Linear(int(self.backbone.num_features), len(FLAG_NAMES))
        self.embedding_head = nn.Linear(int(self.backbone.num_features), 128)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        return {
            "paw": self.paw_head(features).squeeze(1),
            "attrs": self.attr_head(features),
            "embedding": F.normalize(self.embedding_head(features), p=2, dim=1),
        }


@torch.no_grad()
def _predict(model: VisionTeacher, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if DEVICE.type == "cuda":
        with torch.cuda.amp.autocast(dtype=torch.float16):
            first = model(images)
            second = model(torch.flip(images, dims=[3]))
    else:
        first, second = model(images), model(torch.flip(images, dims=[3]))
    return (
        (first["paw"] + second["paw"]) / 2,
        (torch.sigmoid(first["attrs"]) + torch.sigmoid(second["attrs"])) / 2,
        (first["embedding"] + second["embedding"]) / 2,
    )


def _ema_update(ema: VisionTeacher, model: VisionTeacher, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ema_value, value in zip(ema.parameters(), model.parameters()):
            ema_value.mul_(decay).add_(value, alpha=1.0 - decay)
        for ema_value, value in zip(ema.buffers(), model.buffers()):
            ema_value.copy_(value)


def _validate(model: VisionTeacher, loader: DataLoader) -> tuple[pd.DataFrame, float]:
    ids: list[str] = []
    targets: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    attrs: list[np.ndarray] = []
    target_attrs: list[np.ndarray] = []
    embeds: list[np.ndarray] = []
    model.eval()
    for images, target, flags, item_ids in loader:
        paw, attr, embedding = _predict(model, images.to(DEVICE, non_blocking=True))
        ids.extend(item_ids)
        targets.append(target.numpy() * 100.0)
        scores.append(torch.sigmoid(paw).float().cpu().numpy() * 100.0)
        attrs.append(attr.float().cpu().numpy())
        target_attrs.append(flags.numpy())
        embeds.append(embedding.float().cpu().numpy())
    actual = np.concatenate(targets)
    score = np.concatenate(scores)
    output: dict[str, object] = {
        "Id": ids,
        "Pawpularity": actual,
        "predicted_pawpularity": score,
    }
    attr_values = np.concatenate(attrs)
    for index, name in enumerate(FLAG_NAMES):
        slug = name.lower().replace(" ", "_")
        output[f"predicted_{slug}"] = attr_values[:, index]
        output[f"target_{slug}"] = np.concatenate(target_attrs)[:, index]
    embedding_values = np.concatenate(embeds)
    for index in range(embedding_values.shape[1]):
        output[f"embedding_{index:03d}"] = embedding_values[:, index]
    return pd.DataFrame(output), float(mean_squared_error(actual, score) ** 0.5)


def _train_fold(args: argparse.Namespace, fold: int, data: pd.DataFrame, image_dir: Path) -> None:
    model_name = BACKBONES[args.backbone]
    train = data.loc[data["fold"] != fold].copy()
    valid = data.loc[data["fold"] == fold].copy()
    if args.limit is not None:
        train = train.sort_values("Id").head(args.limit)
        valid = valid.sort_values("Id").head(args.limit)
    if train.empty or valid.empty:
        raise ValueError(f"Fold {fold} has no rows after applying --limit")
    train_loader = DataLoader(
        PawDataset(train, image_dir, _transform(True)),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    valid_loader = DataLoader(
        PawDataset(valid, image_dir, _transform(False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    model = VisionTeacher(model_name, pretrained=True, grad_checkpoint=args.grad_checkpoint).to(DEVICE)
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 3e-5},
            {
                "params": list(model.paw_head.parameters())
                + list(model.attr_head.parameters())
                + list(model.embedding_head.parameters()),
                "lr": 3e-4,
            },
        ],
        weight_decay=1e-2,
    )
    steps_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: max(0.1, (step + 1) / max(1, warmup_steps))
        if step < warmup_steps
        else 0.5
        * (
            1
            + np.cos(
                np.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)
            )
        ),
    )
    positives = train[FLAG_NAMES].to_numpy(dtype=np.float32).sum(axis=0)
    negatives = len(train) - positives
    pos_weight = torch.tensor(
        np.clip(np.sqrt(negatives / np.maximum(positives, 1)), 1.0, 6.0),
        dtype=torch.float32,
        device=DEVICE,
    )
    scaler = torch.cuda.amp.GradScaler()
    best_rmse = float("inf")
    checkpoint = args.checkpoint_dir / f"{args.backbone}_fold{fold}.pth"
    for epoch in range(args.epochs):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        for batch_index, (images, targets, flags, _) in enumerate(train_loader):
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)
            flags = flags.to(DEVICE, non_blocking=True)
            if np.random.random() < 0.5:
                lam = float(np.random.beta(0.4, 0.4))
                order = torch.randperm(len(images), device=DEVICE)
                images = lam * images + (1 - lam) * images[order]
                targets = lam * targets + (1 - lam) * targets[order]
                flags = lam * flags + (1 - lam) * flags[order]
            with torch.cuda.amp.autocast(dtype=torch.float16):
                output = model(images)
                paw_loss = F.binary_cross_entropy_with_logits(output["paw"], targets)
                attr_loss = F.binary_cross_entropy_with_logits(
                    output["attrs"], flags, pos_weight=pos_weight
                )
                loss = 3.0 * paw_loss + 0.35 * attr_loss
                scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()
            if (batch_index + 1) % args.grad_accum == 0 or batch_index + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                _ema_update(ema, model)
            losses.append(float(loss.detach().float().cpu()))
        validation, rmse = _validate(ema, valid_loader)
        print(
            f"backbone={args.backbone} fold={fold} epoch={epoch + 1}/{args.epochs} "
            f"loss={np.mean(losses):.5f} val_rmse={rmse:.4f} "
            f"seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )
        if rmse < best_rmse:
            best_rmse = rmse
            torch.save(
                {
                    "model_state": ema.state_dict(),
                    "fold": fold,
                    "val_rmse": rmse,
                    "backbone": args.backbone,
                },
                checkpoint,
            )
    checkpoint_data = torch.load(checkpoint, map_location=DEVICE)
    ema.load_state_dict(checkpoint_data["model_state"])
    validation, rmse = _validate(ema, valid_loader)
    validation.insert(1, "fold", int(fold))
    _write_parquet(validation, args.out_dir / args.backbone / f"fold_{fold}_oof.parquet")
    metrics = {
        "backbone": args.backbone,
        "fold": fold,
        "rows": int(len(validation)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(validation["Pawpularity"], validation["predicted_pawpularity"])),
        "checkpoint": str(checkpoint),
        "training_pos_weight": pos_weight.detach().cpu().tolist(),
        "diagnostic_auc": {
            name: (
                float(roc_auc_score(validation[f"target_{name.lower().replace(' ', '_')}"],
                                    validation[f"predicted_{name.lower().replace(' ', '_')}"]))
                if validation[f"target_{name.lower().replace(' ', '_')}"].nunique() > 1
                else None
            )
            for name in FLAG_NAMES
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / args.backbone / f"fold_{fold}_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _merge_oof(args: argparse.Namespace) -> None:
    teacher = pd.read_parquet(args.phase2_oof)
    teacher["Id"] = teacher["Id"].astype(str)
    feature_sets = []
    for backbone in BACKBONES:
        paths = sorted((args.out_dir / backbone).glob("fold_*_oof.parquet"))
        if not paths:
            raise FileNotFoundError(f"No fold OOF files found for {backbone}")
        feature = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
        feature["Id"] = feature["Id"].astype(str)
        if feature["Id"].duplicated().any() or feature["Id"].nunique() != len(teacher):
            raise ValueError(f"{backbone} fold outputs do not cover the teacher OOF rows exactly once.")
        expected = teacher[["Id", "fold"]].merge(
            feature[["Id", "fold"]], on="Id", how="inner", suffixes=("_teacher", "_vision")
        )
        if len(expected) != len(teacher) or not expected["fold_teacher"].eq(expected["fold_vision"]).all():
            raise ValueError(f"{backbone} outputs do not match the exact Phase 2 aligned folds.")
        _write_parquet(feature, args.out_dir / backbone / f"oof_{backbone}.parquet")
        feature_sets.append(feature)
    columns = [
        "Id",
        "predicted_pawpularity",
        *[f"predicted_{name.lower().replace(' ', '_')}" for name in FLAG_NAMES],
    ]
    combined = teacher[["Id", "fold", "Pawpularity", "predicted_pawpularity", *[
        f"predicted_{name.lower().replace(' ', '_')}" for name in FLAG_NAMES
    ], *[f"embedding_{index:03d}" for index in range(128)]]].copy()
    feature_names: list[str] = []
    for index, feature in enumerate(feature_sets):
        suffix = "convnext" if index == 0 else "swin"
        renamed = feature[columns + [f"embedding_{idx:03d}" for idx in range(128)]].rename(
            columns={column: f"{column}_{suffix}" for column in columns[1:] + [
                f"embedding_{idx:03d}" for idx in range(128)
            ]}
        )
        combined = combined.merge(renamed, on="Id", how="left", validate="one_to_one")
        feature_names.extend(
            f"{column}_{suffix}"
            for column in columns[1:] + [f"embedding_{idx:03d}" for idx in range(128)]
        )
    required_arch_predictions = ["predicted_pawpularity_convnext", "predicted_pawpularity_swin"]
    if combined[required_arch_predictions].isna().any().any():
        raise ValueError("One or more rows are missing a 384px backbone OOF prediction.")
    stage2 = pd.read_parquet(args.stage2_oof)
    stage2["Id"] = stage2["Id"].astype(str)
    stage2_columns = ["Id", "ridge_stage2", "svr_stage2", "lightgbm_stage2", "nnls_blend_stage2"]
    if missing := set(stage2_columns).difference(stage2.columns):
        raise ValueError(f"{args.stage2_oof} is missing columns: {sorted(missing)}")
    if stage2["Id"].duplicated().any() or stage2["Id"].nunique() != len(teacher):
        raise ValueError(f"{args.stage2_oof} does not cover the Phase 2 OOF rows exactly once.")
    combined = combined.merge(stage2[stage2_columns], on="Id", how="left", validate="one_to_one")
    stage2_predictors = stage2_columns[1:]
    feature_names.extend(stage2_predictors)
    y = combined["Pawpularity"].to_numpy(dtype=float)
    folds = combined["fold"].to_numpy(dtype=int)
    x = combined[feature_names].to_numpy(dtype=np.float32)
    combined["teacher_pawpularity_soft_target"] = np.nan
    for fold in sorted(np.unique(folds)):
        train, valid = folds != fold, folds == fold
        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(x[train])
        x_valid = imputer.transform(x[valid])
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_valid = scaler.transform(x_valid)
        model = Ridge(alpha=100.0)
        model.fit(x_train, y[train])
        combined.loc[valid, "teacher_pawpularity_soft_target"] = model.predict(x_valid)
    combined["teacher_pawpularity_soft_target"] = combined[
        "teacher_pawpularity_soft_target"
    ].clip(0, 100)
    output = combined[["Id", "fold", "Pawpularity", "teacher_pawpularity_soft_target"]].copy()
    for index, name in enumerate(FLAG_NAMES):
        slug = name.lower().replace(" ", "_")
        output[f"teacher_{slug}_soft_target"] = np.mean(
            [
                combined[f"predicted_{slug}_convnext"].to_numpy(dtype=float),
                combined[f"predicted_{slug}_swin"].to_numpy(dtype=float),
                combined[f"predicted_{slug}"].to_numpy(dtype=float),
            ],
            axis=0,
        )
    for suffix, source_suffix in (
        ("convnext384", "convnext"),
        ("swin384", "swin"),
        ("convnext224", ""),
    ):
        for index in range(128):
            source_column = f"embedding_{index:03d}_{source_suffix}" if source_suffix else f"embedding_{index:03d}"
            output[f"teacher_embedding_{suffix}_{index:03d}"] = combined[source_column].to_numpy(dtype=float)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_parquet(output, args.out_dir / "teacher_ensemble_soft_targets.parquet")
    metrics = {
        "rows": len(output),
        "rmse": float(mean_squared_error(y, output["teacher_pawpularity_soft_target"]) ** 0.5),
        "folds": sorted(np.unique(folds).tolist()),
        "feature_families": ["convnext_small_384", "swin_base_384", "convnext_small_224"],
    }
    with (args.out_dir / "vision_ensemble_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(metrics, indent=2))


def _extract_adoption(args: argparse.Namespace, raw_dir: Path) -> None:
    csv_path = _find_csv(raw_dir, {"PetID", "AdoptionSpeed", "RescuerID"})
    adoption = pd.read_csv(csv_path, dtype={"PetID": "string"})
    adoption_folds = pd.read_csv(args.adoption_folds_file, dtype={"PetID": "string"})
    if adoption_folds["PetID"].duplicated().any():
        raise ValueError(f"Duplicate PetID values in {args.adoption_folds_file}")
    fold_by_pet = dict(zip(adoption_folds["PetID"].astype(str), adoption_folds["fold"].astype(int)))
    if set(adoption["PetID"].astype(str)) != set(fold_by_pet):
        raise ValueError("Adoption fold file does not exactly cover the Adoption training records.")
    image_dir = _find_image_dir(csv_path, "train_images")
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
    loader = DataLoader(AdoptionDataset(records), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    checkpoints = sorted(args.checkpoint_dir.glob(f"{args.backbone}_fold*.pth"))
    if not checkpoints:
        raise FileNotFoundError(f"No trained checkpoints found for {args.backbone}")
    checkpoint_folds = {
        int(torch.load(path, map_location="cpu")["fold"]) for path in checkpoints
    }
    if checkpoint_folds != set(fold_by_pet.values()):
        raise ValueError(
            "Fold-safe Adoption extraction requires a checkpoint for every Adoption fold."
        )
    collected: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {pet_id: [] for pet_id, _ in records}
    for checkpoint in checkpoints:
        model = VisionTeacher(
            BACKBONES[args.backbone], pretrained=False, grad_checkpoint=args.grad_checkpoint
        ).to(DEVICE)
        checkpoint_state = torch.load(checkpoint, map_location=DEVICE)
        checkpoint_fold = int(checkpoint_state["fold"])
        model.load_state_dict(checkpoint_state["model_state"])
        model.eval()
        with torch.no_grad():
            for images, pet_ids, available in loader:
                paw, attrs, embedding = _predict(model, images.to(DEVICE))
                for index, (pet_id, has_image) in enumerate(zip(pet_ids, available)):
                    if has_image and fold_by_pet[pet_id] == checkpoint_fold:
                        collected[pet_id].append(
                            (
                                float(torch.sigmoid(paw[index]).cpu() * 100),
                                attrs[index].float().cpu().numpy(),
                                embedding[index].float().cpu().numpy(),
                            )
                        )
        del model
    rows = []
    for pet_id, _ in records:
        values = collected[pet_id]
        if values:
            score = float(np.mean([value[0] for value in values]))
            attrs = np.mean([value[1] for value in values], axis=0)
            embedding = np.mean([value[2] for value in values], axis=0)
            embedding /= max(float(np.linalg.norm(embedding)), 1e-12)
        else:
            score, attrs, embedding = np.nan, np.full(12, np.nan), np.zeros(128)
        row: dict[str, object] = {
            "PetID": pet_id,
            "vision_model_fold": fold_by_pet[pet_id],
            "has_primary_image": bool(values),
            "predicted_pawpularity": score,
        }
        row.update({f"diagnostic_{name.lower().replace(' ', '_')}": value for name, value in zip(FLAG_NAMES, attrs)})
        row.update({f"embedding_{index:03d}": value for index, value in enumerate(embedding)})
        rows.append(row)
    _write_parquet(pd.DataFrame(rows), args.out_dir / args.backbone / "adoption_vision_features.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="convnext_small_384")
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--fold", type=int, help="Train or extract one fold, for Slurm arrays.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--folds-file", type=Path, default=Path("data/processed/folds_pawpularity_aligned.csv"))
    parser.add_argument("--adoption-folds-file", type=Path, default=Path("data/processed/folds_adoption.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/phase25"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("ml/checkpoints/phase25"))
    parser.add_argument("--extract-adoption", action="store_true")
    parser.add_argument("--blend-oof", action="store_true")
    parser.add_argument("--phase2-oof", type=Path, default=Path("ml/artifacts/phase2/oof_pawpularity_teacher.parquet"))
    parser.add_argument("--stage2-oof", type=Path, default=Path("ml/artifacts/phase25/oof_pawpularity_stage2.parquet"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.workers < 0:
        parser.error("epochs, batch-size, and grad-accum must be positive; workers cannot be negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.fold is not None and args.folds is not None:
        parser.error("Use either --fold or --folds, not both")
    if args.blend_oof:
        _merge_oof(args)
        return
    if DEVICE.type != "cuda":
        raise RuntimeError("384px vision training/extraction requires CUDA; use the GPU partition.")
    if args.extract_adoption:
        _extract_adoption(args, args.raw_dir)
        return
    csv_path = _find_csv(args.raw_dir, {"Id", "Pawpularity"})
    image_dir = _find_image_dir(csv_path, "train")
    data = pd.read_csv(csv_path, dtype={"Id": "string"}).merge(
        pd.read_csv(args.folds_file, dtype={"Id": "string"})[["Id", "fold"]],
        on="Id",
        how="inner",
        validate="one_to_one",
    )
    if len(data) != len(pd.read_csv(csv_path, usecols=["Id"])):
        raise ValueError("Aligned fold assignments do not cover every Pawpularity row.")
    if args.limit is not None:
        data = data.sort_values("Id").groupby("fold", group_keys=False).head(args.limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    selected_folds = [args.fold] if args.fold is not None else (args.folds or [0, 1, 2, 3, 4])
    for fold in selected_folds:
        if fold not in set(data["fold"].astype(int)):
            raise ValueError(f"No rows available for fold {fold}")
        _train_fold(args, fold, data, image_dir)


if __name__ == "__main__":
    main()
