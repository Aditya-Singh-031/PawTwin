#!/usr/bin/env python3
"""Leakage-free Stage-2 stacker for the Phase 2 Pawpularity vision OOF."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def _manifest_features(path: Path) -> pd.DataFrame:
    manifest = pd.read_parquet(path)
    required = {"dataset", "item_id", "filename", "width", "height", "aspect_ratio", "mean_luma"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    valid_mask = manifest["valid"].fillna(False) if "valid" in manifest else True
    images = manifest.loc[manifest["dataset"].eq("pawpularity") & valid_mask].copy()
    images = images.sort_values(["item_id", "filename"])
    primary = images.drop_duplicates("item_id").copy()
    primary["Id"] = primary["item_id"].astype(str)
    primary["area"] = (
        pd.to_numeric(primary["width"], errors="coerce")
        * pd.to_numeric(primary["height"], errors="coerce")
    )
    primary = primary.rename(
        columns={
            "width": "image_width",
            "height": "image_height",
            "aspect_ratio": "image_aspect_ratio",
            "mean_luma": "image_mean_luma",
        }
    )
    return primary[
        ["Id", "image_width", "image_height", "image_aspect_ratio", "image_mean_luma", "area"]
    ]


def _fit_predict(model: object, x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray) -> np.ndarray:
    model.fit(x_train, y_train)
    return np.asarray(model.predict(x_valid), dtype=float)


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(mean_squared_error(actual, predicted) ** 0.5)


def _slice_metrics(data: pd.DataFrame, prediction: np.ndarray) -> dict:
    actual = data["Pawpularity"].to_numpy(dtype=float)
    absolute_error = np.abs(actual - prediction)
    slices: dict[str, np.ndarray] = {
        "exact_100_ceiling": actual == 100,
        "normal_1_to_99": (actual >= 1) & (actual <= 99),
    }
    if "predicted_blur" in data:
        slices["blurred"] = pd.to_numeric(data["predicted_blur"], errors="coerce").ge(0.5).to_numpy()
        slices["sharp"] = pd.to_numeric(data["predicted_blur"], errors="coerce").lt(0.5).to_numpy()
    if "image_mean_luma" in data:
        luma = pd.to_numeric(data["image_mean_luma"], errors="coerce")
        threshold = float(luma.median())
        slices["dark_luminance"] = luma.lt(threshold).fillna(False).to_numpy()
        slices["bright_luminance"] = luma.ge(threshold).fillna(False).to_numpy()
    if "predicted_group" in data:
        group = pd.to_numeric(data["predicted_group"], errors="coerce").ge(0.5).to_numpy()
        slices["multi_pet_group"] = group
        slices["single_pet"] = ~group
    return {
        name: {
            "rows": int(mask.sum()),
            "mae": float(absolute_error[mask].mean()) if mask.any() else None,
            "rmse": _rmse(actual[mask], prediction[mask]) if mask.any() else None,
        }
        for name, mask in slices.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, default=Path("ml/artifacts/phase2/oof_pawpularity_teacher.parquet"))
    parser.add_argument("--folds-file", type=Path, default=Path("data/processed/folds_pawpularity_aligned.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/image_manifest.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/phase25"))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    oof = pd.read_parquet(args.oof)
    required = {"Id", "fold", "Pawpularity", "predicted_pawpularity"}
    if missing := required.difference(oof.columns):
        raise ValueError(f"{args.oof} is missing columns: {sorted(missing)}")
    aligned = pd.read_csv(args.folds_file, dtype={"Id": "string"})
    oof["Id"] = oof["Id"].astype(str)
    aligned["Id"] = aligned["Id"].astype(str)
    oof = oof.drop(columns=["fold"]).merge(
        aligned[["Id", "fold"]], on="Id", how="left", validate="one_to_one"
    )
    if oof["fold"].isna().any():
        raise ValueError("Aligned fold file does not cover every vision OOF row.")
    if len(oof) != 9912:
        raise ValueError(f"Expected 9912 Pawpularity OOF rows, received {len(oof)}.")
    oof["fold"] = oof["fold"].astype(int)
    oof = oof.merge(_manifest_features(args.manifest), on="Id", how="left", validate="one_to_one")

    feature_columns = [
        column
        for column in oof.columns
        if column.startswith("embedding_")
        or column.startswith("predicted_")
        or column in {"image_width", "image_height", "image_aspect_ratio", "image_mean_luma", "area"}
    ]
    if len(feature_columns) < 130:
        raise ValueError(f"Only {len(feature_columns)} candidate teacher/geometry features were found.")
    x = oof[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y = oof["Pawpularity"].to_numpy(dtype=float)
    fold_ids = oof["fold"].to_numpy(dtype=int)
    oof["ridge_stage2"] = np.nan
    oof["svr_stage2"] = np.nan
    oof["lightgbm_stage2"] = np.nan
    oof["nnls_blend_stage2"] = np.nan
    blend_weights_by_fold: dict[str, list[float]] = {}

    from lightgbm import LGBMRegressor

    for fold in sorted(np.unique(fold_ids)):
        train_mask, valid_mask = fold_ids != fold, fold_ids == fold
        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(x[train_mask])
        x_valid = imputer.transform(x[valid_mask])
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_valid_scaled = scaler.transform(x_valid)
        y_train = y[train_mask]

        ridge = Ridge(alpha=100.0)
        ridge_valid = _fit_predict(ridge, x_train_scaled, y_train, x_valid_scaled)
        svr = SVR(kernel="rbf", C=10.0, epsilon=2.0, gamma="scale", cache_size=1024)
        if len(y_train) > 4000:
            rng = np.random.default_rng(42 + int(fold))
            svr_positions = np.sort(rng.choice(len(y_train), size=4000, replace=False))
        else:
            svr_positions = np.arange(len(y_train))
        svr_valid = _fit_predict(
            svr, x_train_scaled[svr_positions], y_train[svr_positions], x_valid_scaled
        )
        lgbm = LGBMRegressor(
            n_estimators=600,
            learning_rate=0.025,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=3.0,
            n_jobs=args.threads,
            verbosity=-1,
            random_state=2025 + int(fold),
        )
        lgbm.fit(x_train, y_train)
        lgbm_valid = np.asarray(lgbm.predict(x_valid), dtype=float)

        train_positions = np.flatnonzero(train_mask)
        inner_predictions = np.full(len(train_positions), np.nan, dtype=float)
        inner_fold_ids = fold_ids[train_mask]
        for inner_fold in sorted(np.unique(inner_fold_ids)):
            inner_train = inner_fold_ids != inner_fold
            inner_valid = inner_fold_ids == inner_fold
            if not inner_train.any():
                continue
            inner_imputer = SimpleImputer(strategy="median")
            inner_x_train = inner_imputer.fit_transform(x[train_positions[inner_train]])
            inner_x_valid = inner_imputer.transform(x[train_positions[inner_valid]])
            inner_scaler = StandardScaler()
            inner_x_train = inner_scaler.fit_transform(inner_x_train)
            inner_x_valid = inner_scaler.transform(inner_x_valid)
            inner_model = Ridge(alpha=100.0)
            inner_predictions[inner_valid] = _fit_predict(
                inner_model, inner_x_train, y[train_positions[inner_train]], inner_x_valid
            )
        if not np.isfinite(inner_predictions).all():
            raise RuntimeError(f"Inner-fold Ridge predictions are incomplete for outer fold {fold}.")
        blend_train = np.column_stack(
            [oof.iloc[train_positions]["predicted_pawpularity"].to_numpy(dtype=float), inner_predictions, np.ones(len(train_positions))]
        )
        blend_weights, _ = nnls(blend_train, y[train_positions])
        blend_weights_by_fold[str(fold)] = blend_weights.tolist()
        blend_valid = np.column_stack(
            [
                oof.loc[valid_mask, "predicted_pawpularity"].to_numpy(dtype=float),
                ridge_valid,
                np.ones(int(valid_mask.sum())),
            ]
        ) @ blend_weights
        oof.loc[valid_mask, "ridge_stage2"] = ridge_valid
        oof.loc[valid_mask, "svr_stage2"] = svr_valid
        oof.loc[valid_mask, "lightgbm_stage2"] = lgbm_valid
        oof.loc[valid_mask, "nnls_blend_stage2"] = blend_valid
        print(
            f"fold={fold} train={int(train_mask.sum())} validation={int(valid_mask.sum())} "
            f"ridge_rmse={_rmse(y[valid_mask], ridge_valid):.4f} "
            f"svr_rmse={_rmse(y[valid_mask], svr_valid):.4f} "
            f"lightgbm_rmse={_rmse(y[valid_mask], lgbm_valid):.4f} "
            f"nnls_weights={blend_weights.tolist()}"
        )

    raw_pred = oof["predicted_pawpularity"].to_numpy(dtype=float)
    metrics = {
        "rows": int(len(oof)),
        "features": feature_columns,
        "fold_source": str(args.folds_file),
        "svr": {"kernel": "rbf", "C": 10.0, "epsilon": 2.0, "gamma": "scale"},
        "svr_train_row_cap": 4000,
        "nnls_blend_weights_by_fold": blend_weights_by_fold,
        "models": {
            "raw_finetuned_teacher": {"rmse": _rmse(y, raw_pred)},
            "ridge": {"rmse": _rmse(y, oof["ridge_stage2"].to_numpy(dtype=float))},
            "svr_rbf": {"rmse": _rmse(y, oof["svr_stage2"].to_numpy(dtype=float))},
            "lightgbm": {"rmse": _rmse(y, oof["lightgbm_stage2"].to_numpy(dtype=float))},
            "nnls_blend": {"rmse": _rmse(y, oof["nnls_blend_stage2"].to_numpy(dtype=float))},
        },
        "frozen_baseline_rmse": 18.480,
        "fine_tuned_teacher_rmse": 18.417,
        "stage2_rmse_drop_vs_teacher": {
            key: float(18.417 - value["rmse"])
            for key, value in {
                "ridge": {"rmse": _rmse(y, oof["ridge_stage2"].to_numpy(dtype=float))},
                "svr_rbf": {"rmse": _rmse(y, oof["svr_stage2"].to_numpy(dtype=float))},
                "lightgbm": {"rmse": _rmse(y, oof["lightgbm_stage2"].to_numpy(dtype=float))},
                "nnls_blend": {"rmse": _rmse(y, oof["nnls_blend_stage2"].to_numpy(dtype=float))},
            }.items()
        },
        "error_analysis": {
            name: _slice_metrics(oof, oof[column].to_numpy(dtype=float))
            for name, column in (
                ("raw_finetuned_teacher", "predicted_pawpularity"),
                ("nnls_blend", "nnls_blend_stage2"),
            )
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(args.out_dir / "oof_pawpularity_stage2.parquet", index=False)
    with (args.out_dir / "stage2_stack_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
