#!/usr/bin/env python3
"""Train leakage-aware tabular, text, and long-stay models."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Protocol, Sequence, cast

for _thread_env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = "1"
os.environ["OMP_NUM_THREADS"] = os.environ.get("SLURM_CPUS_PER_TASK", "24")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

LOGGER = logging.getLogger("phase2_train_tabular")
CAT_COLUMNS = [
    "Type",
    "Age_bucket",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "State",
]
IMAGE_FEATURES = [
    "primary_width",
    "primary_height",
    "primary_aspect_ratio",
    "primary_mean_luma",
    "primary_area",
    "gallery_mean_luma",
    "gallery_std_luma",
    "gallery_photo_count",
]
SENTIMENT_FEATURES = [
    "sentiment_score",
    "sentiment_magnitude",
    "sentiment_entity_count",
    "sentiment_mean_sentence_score",
]
TARGET_CLASSES = np.arange(5)


class ProbabilisticClassifier(Protocol):
    def predict_proba(self, X: np.ndarray) -> object: ...


def _first_matching_csv(raw_dir: Path, required: set[str]) -> Path:
    for path in sorted(raw_dir.rglob("train.csv")):
        if required.issubset(pd.read_csv(path, nrows=0).columns):
            return path
    raise FileNotFoundError(f"No train.csv under {raw_dir} contains {sorted(required)}")


def _sentiment_features(path: Path | None) -> dict[str, float]:
    values = {name: 0.0 for name in SENTIMENT_FEATURES}
    if path is None or not path.is_file():
        return values
    try:
        with path.open(encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Could not read sentiment file %s: %s", path, exc)
        return values
    sentiment = document.get("documentSentiment") or {}
    sentences = document.get("sentences") or []
    sentence_scores = [
        float(sentence.get("sentiment", {}).get("score", 0.0))
        for sentence in sentences
        if isinstance(sentence, dict)
    ]
    values.update(
        {
            "sentiment_score": float(sentiment.get("score", 0.0)),
            "sentiment_magnitude": float(sentiment.get("magnitude", 0.0)),
            "sentiment_entity_count": float(len(document.get("entities") or [])),
            "sentiment_mean_sentence_score": (
                float(np.mean(sentence_scores)) if sentence_scores else 0.0
            ),
        }
    )
    return values


def _load_image_features(manifest_path: Path) -> pd.DataFrame:
    manifest = pd.read_parquet(manifest_path)
    required = {"dataset", "item_id", "filename", "width", "height", "aspect_ratio", "mean_luma"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"{manifest_path} is missing {sorted(required - set(manifest.columns))}")
    images = manifest.loc[manifest["dataset"].eq("adoption")].copy()
    images["photo_number"] = (
        images["filename"].astype(str).str.extract(r"-(\d+)\.", expand=False).fillna("1").astype(int)
    )
    images = images.sort_values(["item_id", "photo_number", "filename"])
    primary = images.drop_duplicates("item_id").set_index("item_id")
    primary_features = pd.DataFrame(
        {
            "PetID": primary.index.astype(str),
            "primary_width": primary["width"].astype(float).to_numpy(),
            "primary_height": primary["height"].astype(float).to_numpy(),
            "primary_aspect_ratio": primary["aspect_ratio"].astype(float).to_numpy(),
            "primary_mean_luma": primary["mean_luma"].astype(float).to_numpy(),
            "primary_area": (primary["width"] * primary["height"]).astype(float).to_numpy(),
        }
    )
    gallery = images.groupby("item_id").agg(
        gallery_mean_luma=("mean_luma", "mean"),
        gallery_std_luma=("mean_luma", "std"),
        gallery_photo_count=("filename", "size"),
    )
    gallery["gallery_std_luma"] = gallery["gallery_std_luma"].fillna(0.0)
    gallery.index.name = "PetID"
    return primary_features.merge(gallery.reset_index(), on="PetID", how="outer")


def _load_raw_data(
    raw_dir: Path,
    folds_path: Path,
    manifest_path: Path,
    vision_features_path: Path | None = None,
) -> pd.DataFrame:
    train_path = _first_matching_csv(raw_dir, {"PetID", "RescuerID", "AdoptionSpeed"})
    adoption = pd.read_csv(train_path, dtype={"PetID": "string", "RescuerID": "string"})
    folds = pd.read_csv(folds_path, dtype={"PetID": "string"})
    if folds["PetID"].duplicated().any():
        raise ValueError(f"Duplicate PetID values in {folds_path}")
    data = adoption.merge(folds[["PetID", "fold"]], on="PetID", how="left", validate="one_to_one")
    if data["fold"].isna().any():
        raise ValueError("Some Adoption rows have no fold assignment.")
    image_features = _load_image_features(manifest_path)
    data = data.merge(image_features, on="PetID", how="left", validate="one_to_one")
    for column in IMAGE_FEATURES:
        if column not in data:
            data[column] = np.nan

    sentiment_dirs = list(raw_dir.rglob("train_sentiment"))
    sentiment_dir = sentiment_dirs[0] if sentiment_dirs else None
    if sentiment_dir is not None:
        sentiment_by_id = {
            path.stem: _sentiment_features(path) for path in sentiment_dir.glob("*.json")
        }
    else:
        sentiment_by_id = {}
    sentiments = pd.DataFrame(
        [
            sentiment_by_id.get(str(pet_id), {name: 0.0 for name in SENTIMENT_FEATURES})
            for pet_id in data["PetID"]
        ],
        index=data.index,
    )
    data[SENTIMENT_FEATURES] = sentiments[SENTIMENT_FEATURES]
    if vision_features_path is not None:
        vision = pd.read_parquet(vision_features_path)
        if "PetID" not in vision:
            raise ValueError(f"{vision_features_path} must contain PetID")
        if "vision_model_fold" not in vision:
            raise ValueError(
                f"{vision_features_path} has no vision_model_fold marker; regenerate it with "
                "fold-safe Adoption extraction before using vision features."
            )
        if vision["PetID"].duplicated().any():
            raise ValueError(f"Duplicate PetID values in {vision_features_path}")
        data = data.merge(vision, on="PetID", how="left", validate="one_to_one")
        if data["vision_model_fold"].isna().any() or not data["fold"].astype(int).eq(
            data["vision_model_fold"].astype(int)
        ).all():
            raise ValueError(
                "Vision features were not generated by the checkpoint matching each Adoption fold."
            )
        data["has_primary_image"] = data["has_primary_image"].fillna(False).astype(bool)
        LOGGER.info(
            "Joined vision features from %s: %d/%d pets have vision features",
            vision_features_path,
            int(data["has_primary_image"].sum()),
            len(data),
        )
    else:
        data["has_primary_image"] = False
    # This is observable listing metadata only; no target-derived statistics are used.
    counts = data["RescuerID"].value_counts(dropna=True)
    data["rescuer_listing_count"] = data["RescuerID"].map(counts).fillna(0).astype(float)
    LOGGER.info(
        "Loaded %d pets, %d fold assignments, %d sentiment files, and image features from %s",
        len(data),
        data["fold"].nunique(),
        len(sentiment_by_id),
        train_path,
    )
    return data


def _structured_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame(index=data.index)
    for name in CAT_COLUMNS:
        if name == "Age_bucket":
            continue
        if name in data:
            frame[name] = data[name].fillna(-1).astype(str)
    age = pd.to_numeric(data["Age"], errors="coerce").fillna(0).clip(lower=0)
    frame["Age_log1p"] = np.log1p(age)
    frame["Age_bucket"] = pd.cut(
        age,
        bins=[-1, 3, 12, 36, 84, np.inf],
        labels=["kitten", "young", "adult", "mature", "senior"],
    ).astype("string").fillna("unknown")
    breed1 = pd.to_numeric(data["Breed1"], errors="coerce").fillna(0)
    breed2 = pd.to_numeric(data["Breed2"], errors="coerce").fillna(0)
    frame["is_mixed_breed"] = ((breed1 > 0) & (breed2 > 0) & (breed1 != breed2)).astype(float)
    frame["is_purebred"] = ((breed1 > 0) & (breed2 == 0)).astype(float)

    medical = []
    unknown = []
    for name in ("Vaccinated", "Dewormed", "Sterilized"):
        status = pd.to_numeric(data[name], errors="coerce")
        medical.append(status.eq(1).astype(float))
        unknown.append((status.isna() | status.eq(3)).astype(float))
    frame["medical_readiness_score"] = np.sum(medical, axis=0)
    frame["unknown_medical_count"] = np.sum(unknown, axis=0)

    for column in ("Quantity", "VideoAmt"):
        frame[column] = pd.to_numeric(data[column], errors="coerce")
    fee = pd.to_numeric(data["Fee"], errors="coerce").fillna(0).clip(lower=0)
    frame["is_free"] = fee.eq(0).astype(float)
    frame["log1p_fee"] = np.log1p(fee)
    photo_count = pd.to_numeric(data["PhotoAmt"], errors="coerce").fillna(0).clip(lower=0)
    frame["PhotoAmt"] = photo_count
    frame["has_zero_photos"] = photo_count.eq(0).astype(float)
    frame["rescuer_listing_count"] = pd.to_numeric(
        data["rescuer_listing_count"], errors="coerce"
    )

    description = data["Description"].fillna("").astype(str)
    frame["description_char_length"] = description.str.len().astype(float)
    frame["description_word_count"] = description.str.split().str.len().astype(float)
    frame["description_uppercase_ratio"] = description.map(
        lambda text: sum(char.isupper() for char in text) / max(1, sum(char.isalpha() for char in text))
    )
    frame["description_exclamation_count"] = description.str.count("!").astype(float)
    frame["description_missing"] = description.str.strip().eq("").astype(float)
    for name in IMAGE_FEATURES + SENTIMENT_FEATURES:
        frame[name] = pd.to_numeric(data[name], errors="coerce")
    frame["has_vision_features"] = data.get(
        "has_primary_image", pd.Series(False, index=data.index)
    ).fillna(False).astype(float)
    for column in data.columns:
        if column == "predicted_pawpularity" or column.startswith("diagnostic_"):
            frame[column] = pd.to_numeric(data[column], errors="coerce")
    for column in frame:
        if column not in CAT_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame, description


@dataclass
class FoldFeatureTransformer:
    category_maps: Dict[str, Dict[str, float]]
    vectorizer: TfidfVectorizer
    svd: TruncatedSVD | None
    imputer: SimpleImputer
    scaler: StandardScaler
    feature_names: List[str]
    embedding_columns: List[str]
    embedding_imputer: SimpleImputer | None
    vision_pca: PCA | None

    @classmethod
    def fit(
        cls, train_data: pd.DataFrame, validation_data: pd.DataFrame
    ) -> tuple["FoldFeatureTransformer", np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        train_frame, train_text = _structured_features(train_data)
        val_frame, val_text = _structured_features(validation_data)
        category_maps: Dict[str, Dict[str, float]] = {}
        for column in CAT_COLUMNS:
            if column in train_frame:
                values = train_frame[column].fillna("__MISSING__").astype(str)
                frequencies = values.value_counts(normalize=True)
                category_maps[column] = {
                    str(value): float(frequency)
                    for value, frequency in frequencies.items()
                }
                train_frame[column] = values.map(frequencies).astype(float)
                val_frame[column] = (
                    val_frame[column].fillna("__MISSING__").astype(str)
                    .map(frequencies)
                    .fillna(0.0)
                    .astype(float)
                )

        vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            strip_accents="unicode",
            sublinear_tf=True,
            dtype=np.float32,
        )
        train_sparse = vectorizer.fit_transform(
            [text if text.strip() else "missingdescription" for text in train_text]
        )
        val_sparse = vectorizer.transform(
            [text if text.strip() else "missingdescription" for text in val_text]
        )
        n_components = min(32, train_sparse.shape[1] - 1, train_sparse.shape[0] - 1)
        svd: TruncatedSVD | None = None
        if n_components >= 1:
            svd = TruncatedSVD(n_components=n_components, random_state=42, n_iter=5)
            train_svd = svd.fit_transform(train_sparse)
            val_svd = svd.transform(val_sparse)
        else:
            train_svd = np.zeros((len(train_data), 1), dtype=np.float32)
            val_svd = np.zeros((len(validation_data), 1), dtype=np.float32)
        embedding_columns = sorted(
            column for column in train_data if column.startswith("embedding_")
        )
        embedding_imputer: SimpleImputer | None = None
        vision_pca: PCA | None = None
        if embedding_columns:
            train_embedding = train_data[embedding_columns].to_numpy(dtype=np.float32)
            val_embedding = validation_data[embedding_columns].to_numpy(dtype=np.float32)
            embedding_imputer = SimpleImputer(strategy="median")
            train_embedding = cast(np.ndarray, embedding_imputer.fit_transform(train_embedding))
            val_embedding = cast(np.ndarray, embedding_imputer.transform(val_embedding))
            has_features = train_data.get(
                "has_primary_image", pd.Series(True, index=train_data.index)
            ).fillna(False).to_numpy(dtype=bool)
            n_components = min(24, train_embedding.shape[1], int(has_features.sum()) - 1)
            if n_components > 0:
                vision_pca = PCA(n_components=n_components, random_state=42)
                vision_pca.fit(train_embedding[has_features])
                train_visual = vision_pca.transform(train_embedding)
                val_visual = vision_pca.transform(val_embedding)
                visual_names = [f"vision_pca_{idx:02d}" for idx in range(n_components)]
                train_frame[visual_names] = train_visual
                val_frame[visual_names] = val_visual
        svd_names = [f"description_svd_{idx:02d}" for idx in range(train_svd.shape[1])]
        train_frame = train_frame.drop(columns=[c for c in CAT_COLUMNS if c in train_frame])
        val_frame = val_frame.drop(columns=[c for c in CAT_COLUMNS if c in val_frame])
        feature_names = list(train_frame.columns) + svd_names
        train_values = np.column_stack([train_frame.to_numpy(dtype=np.float32), train_svd])
        val_values = np.column_stack([val_frame.to_numpy(dtype=np.float32), val_svd])
        imputer = SimpleImputer(strategy="median")
        train_values = cast(np.ndarray, imputer.fit_transform(train_values))
        val_values = cast(np.ndarray, imputer.transform(val_values))
        scaler = StandardScaler()
        train_scaled = np.asarray(scaler.fit_transform(train_values))
        val_scaled = np.asarray(scaler.transform(val_values))
        transformer = cls(
            category_maps=category_maps,
            vectorizer=vectorizer,
            svd=svd,
            imputer=imputer,
            scaler=scaler,
            feature_names=feature_names,
            embedding_columns=embedding_columns,
            embedding_imputer=embedding_imputer,
            vision_pca=vision_pca,
        )
        return transformer, train_values, val_values, train_scaled, val_scaled

    def transform(self, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        frame, text = _structured_features(data)
        if self.embedding_columns and self.embedding_imputer is not None and self.vision_pca is not None:
            embedding = data[self.embedding_columns].to_numpy(dtype=np.float32)
            embedding = cast(np.ndarray, self.embedding_imputer.transform(embedding))
            visual = self.vision_pca.transform(embedding)
            visual_names = [f"vision_pca_{idx:02d}" for idx in range(visual.shape[1])]
            frame[visual_names] = visual
        for column, frequencies in self.category_maps.items():
            values = frame[column].fillna("__MISSING__").astype(str)
            frame[column] = values.map(frequencies).fillna(0.0).astype(float)
        sparse = self.vectorizer.transform(
            [value if value.strip() else "missingdescription" for value in text]
        )
        svd_values = (
            self.svd.transform(sparse)
            if self.svd is not None
            else np.zeros((len(data), 1), dtype=np.float32)
        )
        frame = frame.drop(columns=[c for c in CAT_COLUMNS if c in frame])
        raw = np.column_stack([frame.to_numpy(dtype=np.float32), svd_values])
        dense = cast(np.ndarray, self.imputer.transform(raw))
        return dense, np.asarray(self.scaler.transform(dense))


def _qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    value = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    return float(value) if np.isfinite(value) else None


def _thresholds(probabilities: np.ndarray, y: np.ndarray) -> np.ndarray:
    expected = probabilities @ TARGET_CLASSES

    def objective(values: np.ndarray) -> float:
        predictions = np.digitize(expected, np.sort(values))
        score = _qwk(y, predictions)
        return -(score if score is not None else -1.0)

    result = minimize(
        objective,
        np.array([0.5, 1.5, 2.5, 3.5]),
        method="Powell",
        bounds=[(-0.5, 4.5)] * 4,
        options={"maxiter": 100, "xtol": 1e-3},
    )
    return np.sort(result.x)


def _ordinal_predictions(probabilities: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(probabilities @ TARGET_CLASSES, thresholds)


def _binary_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "brier_score": float(brier_score_loss(y, scores)),
    }


def _calibrate_oof(
    y: np.ndarray, raw: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    platt = np.zeros_like(raw, dtype=float)
    isotonic = np.zeros_like(raw, dtype=float)
    if len(set(folds)) < 2:
        return raw.copy(), raw.copy()
    for fold in sorted(set(folds)):
        train_mask = folds != fold
        val_mask = folds == fold
        logits = logit(np.clip(raw[train_mask], 1e-6, 1 - 1e-6)).reshape(-1, 1)
        model = LogisticRegression(max_iter=1000)
        model.fit(logits, y[train_mask])
        platt[val_mask] = model.predict_proba(
            logit(np.clip(raw[val_mask], 1e-6, 1 - 1e-6)).reshape(-1, 1)
        )[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw[train_mask], y[train_mask])
        isotonic[val_mask] = iso.predict(raw[val_mask])
    return platt, isotonic


def _safe_auc(y: np.ndarray, probabilities: np.ndarray) -> float | None:
    try:
        return float(roc_auc_score(y, probabilities))
    except ValueError:
        return None


def _train_models(
    data: pd.DataFrame, folds: Sequence[int], fast_dev: bool, out_dir: Path, threads: int
) -> tuple[pd.DataFrame, dict]:
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping

    y_multi = data["AdoptionSpeed"].astype(int).to_numpy()
    y_binary = (y_multi == 4).astype(int)
    fold_ids = data["fold"].astype(int).to_numpy()
    selected = set(folds)
    positions = np.flatnonzero(np.isin(fold_ids, list(selected)))
    output = data.iloc[positions][["PetID", "fold", "AdoptionSpeed"]].copy().reset_index(drop=True)
    row_lookup = {idx: out_idx for out_idx, idx in enumerate(positions)}
    output["long_stay"] = y_binary[positions]
    for model_name in (
        "baseline", "tabular_lightgbm", "tabular_catboost", "tabular_blend",
        "lightgbm", "catboost", "blend",
    ):
        for class_id in TARGET_CLASSES:
            output[f"{model_name}_class_{class_id}"] = np.nan
    for column in (
        "baseline_longstay",
        "tabular_lightgbm_longstay",
        "tabular_catboost_longstay",
        "tabular_blend_longstay",
        "lightgbm_longstay",
        "lightgbm_coldstart",
        "catboost_longstay",
        "blend_longstay",
    ):
        output[column] = np.nan
    transformer_by_fold: dict[int, FoldFeatureTransformer] = {}
    lgbm_by_fold: dict[int, ProbabilisticClassifier] = {}
    catboost_by_fold: dict[int, ProbabilisticClassifier] = {}
    heldout_raw_by_fold: dict[int, pd.DataFrame] = {}
    fold_metrics: dict[str, dict] = {}
    iterations = 30 if fast_dev else 1500
    cat_iterations = 25 if fast_dev else 1200

    shap_model: object | None = None
    shap_x: np.ndarray | None = None
    shap_names: list[str] = []
    for fold in sorted(selected):
        fold_start = time.perf_counter()
        train_indices = np.flatnonzero(fold_ids != fold)
        val_indices = np.flatnonzero(fold_ids == fold)
        train = data.iloc[train_indices].copy()
        val = data.iloc[val_indices].copy()
        transformer, x_train, x_val, x_train_scaled, x_val_scaled = FoldFeatureTransformer.fit(
            train, val
        )
        transformer_by_fold[fold] = transformer
        tabular_columns = [
            index
            for index, name in enumerate(transformer.feature_names)
            if name != "predicted_pawpularity"
            and name != "has_vision_features"
            and not name.startswith(("diagnostic_", "vision_pca_"))
        ]
        tabular_feature_names = [transformer.feature_names[index] for index in tabular_columns]
        tabular_train = x_train[:, tabular_columns]
        tabular_val = x_val[:, tabular_columns]
        tabular_train_scaled = x_train_scaled[:, tabular_columns]
        tabular_val_scaled = x_val_scaled[:, tabular_columns]
        y_train = y_multi[train_indices]
        b_train, b_val = y_binary[train_indices], y_binary[val_indices]
        output_positions = np.array([row_lookup[idx] for idx in val_indices])

        stage_start = time.perf_counter()
        ridge = Ridge(alpha=10.0)
        ridge.fit(tabular_train_scaled, y_train)
        ridge_classes = np.clip(np.rint(ridge.predict(tabular_val_scaled)).astype(int), 0, 4)
        baseline_prob = np.full((len(val_indices), 5), 1e-5, dtype=float)
        baseline_prob[np.arange(len(val_indices)), ridge_classes] = 1.0
        baseline_prob /= baseline_prob.sum(axis=1, keepdims=True)
        output.loc[output_positions, [f"baseline_class_{i}" for i in TARGET_CLASSES]] = baseline_prob
        logistic = LogisticRegression(max_iter=1000, class_weight="balanced")
        logistic.fit(tabular_train_scaled, b_train)
        output.loc[output_positions, "baseline_longstay"] = logistic.predict_proba(tabular_val_scaled)[:, 1]
        LOGGER.info("Fold %s linear baselines completed in %.1fs", fold, time.perf_counter() - stage_start)

        stage_start = time.perf_counter()
        lgbm_multi = LGBMClassifier(
            objective="multiclass",
            num_class=5,
            n_estimators=iterations,
            learning_rate=0.04 if fast_dev else 0.03,
            num_leaves=23 if fast_dev else 31,
            max_depth=-1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            random_state=42 + fold,
            n_jobs=threads,
            verbosity=-1,
        )
        model_started = time.perf_counter()
        lgbm_multi.fit(
            x_train, y_train,
            eval_set=[(x_val, y_multi[val_indices])],
            callbacks=[early_stopping(80, verbose=False)] if not fast_dev else [],
        )
        lgbm_multi_prob = np.asarray(lgbm_multi.predict_proba(x_val))
        LOGGER.info(
            "Fold %s LightGBM multiclass completed in %.1fs",
            fold, time.perf_counter() - model_started
        )
        lgbm_binary = LGBMClassifier(
            objective="binary",
            n_estimators=iterations,
            learning_rate=0.04 if fast_dev else 0.03,
            num_leaves=23 if fast_dev else 31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            random_state=123 + fold,
            n_jobs=threads,
            verbosity=-1,
        )
        model_started = time.perf_counter()
        lgbm_binary.fit(
            x_train, b_train, eval_set=[(x_val, b_val)],
            callbacks=[early_stopping(80, verbose=False)] if not fast_dev else [],
        )
        lgbm_longstay = np.asarray(lgbm_binary.predict_proba(x_val))[:, 1]
        LOGGER.info(
            "Fold %s LightGBM long-stay completed in %.1fs",
            fold, time.perf_counter() - model_started
        )
        lgbm_by_fold[fold] = lgbm_binary
        if fold == 0:
            shap_model = lgbm_binary
            shap_x = x_val
            shap_names = transformer.feature_names

        no_rescuer = [
            i for i, name in enumerate(tabular_feature_names)
            if name != "rescuer_listing_count"
        ]
        lgbm_cold = LGBMClassifier(
            objective="binary",
            n_estimators=iterations,
            learning_rate=0.04 if fast_dev else 0.03,
            num_leaves=23 if fast_dev else 31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            random_state=321 + fold,
            n_jobs=threads,
            verbosity=-1,
        )
        model_started = time.perf_counter()
        lgbm_cold.fit(
            tabular_train[:, no_rescuer], b_train,
            eval_set=[(tabular_val[:, no_rescuer], b_val)],
            callbacks=[early_stopping(80, verbose=False)] if not fast_dev else [],
        )
        cold_pred = np.asarray(lgbm_cold.predict_proba(tabular_val[:, no_rescuer]))[:, 1]
        LOGGER.info(
            "Fold %s no-rescuer LightGBM completed in %.1fs",
            fold, time.perf_counter() - model_started
        )
        tabular_lgbm_multi = LGBMClassifier(
            objective="multiclass",
            num_class=5,
            n_estimators=iterations,
            learning_rate=0.04 if fast_dev else 0.03,
            num_leaves=23 if fast_dev else 31,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=2.0,
            random_state=623 + fold,
            n_jobs=threads,
            verbosity=-1,
        )
        model_started = time.perf_counter()
        tabular_lgbm_multi.fit(
            tabular_train,
            y_train,
            eval_set=[(tabular_val, y_multi[val_indices])],
            callbacks=[early_stopping(80, verbose=False)] if not fast_dev else [],
        )
        tabular_multi_prob = np.asarray(tabular_lgbm_multi.predict_proba(tabular_val))
        LOGGER.info(
            "Fold %s tabular-only LightGBM multiclass completed in %.1fs",
            fold, time.perf_counter() - model_started
        )
        tabular_pred = tabular_multi_prob[:, 4]
        output.loc[
            output_positions, [f"tabular_lightgbm_class_{i}" for i in TARGET_CLASSES]
        ] = tabular_multi_prob
        output.loc[output_positions, "tabular_lightgbm_longstay"] = tabular_pred
        LOGGER.info("Fold %s LightGBM models completed in %.1fs", fold, time.perf_counter() - stage_start)

        stage_start = time.perf_counter()
        tabular_cat_multi = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=cat_iterations,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            border_count=128,
            max_ctr_complexity=2,
            random_seed=742 + fold,
            task_type="CPU",
            verbose=False,
            allow_writing_files=False,
            thread_count=threads,
        )
        model_started = time.perf_counter()
        tabular_cat_multi.fit(
            tabular_train,
            y_train,
            eval_set=(tabular_val, y_multi[val_indices]),
            early_stopping_rounds=80 if not fast_dev else None,
            use_best_model=not fast_dev,
        )
        tabular_cat_prob = np.asarray(tabular_cat_multi.predict_proba(tabular_val))
        tabular_cat_longstay = tabular_cat_prob[:, 4]
        tabular_blend_prob = 0.5 * (tabular_multi_prob + tabular_cat_prob)
        tabular_blend_longstay = 0.5 * (tabular_pred + tabular_cat_longstay)
        LOGGER.info(
            "Fold %s tabular-only CatBoost multiclass completed in %.1fs",
            fold, time.perf_counter() - model_started
        )
        for model_name, class_prob in (
            ("tabular_catboost", tabular_cat_prob),
            ("tabular_blend", tabular_blend_prob),
        ):
            output.loc[
                output_positions, [f"{model_name}_class_{i}" for i in TARGET_CLASSES]
            ] = class_prob
        output.loc[output_positions, "tabular_catboost_longstay"] = tabular_cat_longstay
        output.loc[output_positions, "tabular_blend_longstay"] = tabular_blend_longstay

        stage_start = time.perf_counter()
        cat_multi = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=cat_iterations,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            border_count=128,
            max_ctr_complexity=2,
            random_seed=42 + fold,
            task_type="CPU",
            verbose=False,
            allow_writing_files=False,
            thread_count=threads,
        )
        model_started = time.perf_counter()
        cat_multi.fit(
            x_train, y_train, eval_set=(x_val, y_multi[val_indices]),
            early_stopping_rounds=80 if not fast_dev else None,
            use_best_model=not fast_dev,
        )
        cat_multi_prob = np.asarray(cat_multi.predict_proba(x_val))
        LOGGER.info(
            "Fold %s multimodal CatBoost multiclass completed in %.1fs",
            fold, time.perf_counter() - model_started
        )
        cat_binary = CatBoostClassifier(
            loss_function="Logloss",
            iterations=cat_iterations,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            border_count=128,
            rsm=0.8,
            max_ctr_complexity=2,
            random_seed=142 + fold,
            task_type="CPU",
            verbose=False,
            allow_writing_files=False,
            thread_count=threads,
        )
        model_started = time.perf_counter()
        cat_binary.fit(
            x_train, b_train, eval_set=(x_val, b_val),
            early_stopping_rounds=80 if not fast_dev else None,
            use_best_model=not fast_dev,
        )
        cat_longstay = np.asarray(cat_binary.predict_proba(x_val))[:, 1]
        catboost_by_fold[fold] = cat_binary
        LOGGER.info(
            "Fold %s multimodal CatBoost long-stay completed in %.1fs",
            fold, time.perf_counter() - model_started
        )
        LOGGER.info("Fold %s CatBoost models completed in %.1fs", fold, time.perf_counter() - stage_start)
        blend_longstay = 0.5 * (lgbm_longstay + cat_longstay)
        blend_prob = 0.5 * lgbm_multi_prob + 0.5 * cat_multi_prob
        output.loc[output_positions, [f"lightgbm_class_{i}" for i in TARGET_CLASSES]] = lgbm_multi_prob
        output.loc[output_positions, [f"catboost_class_{i}" for i in TARGET_CLASSES]] = cat_multi_prob
        output.loc[output_positions, [f"blend_class_{i}" for i in TARGET_CLASSES]] = blend_prob
        output.loc[output_positions, "lightgbm_longstay"] = lgbm_longstay
        output.loc[output_positions, "lightgbm_coldstart"] = cold_pred
        output.loc[output_positions, "catboost_longstay"] = cat_longstay
        output.loc[output_positions, "blend_longstay"] = blend_longstay
        heldout_raw_by_fold[fold] = val
        fold_metrics[str(fold)] = {
            "validation_rows": int(len(val)),
            "baseline_longstay_auc": _safe_auc(b_val, logistic.predict_proba(tabular_val_scaled)[:, 1]),
            "lightgbm_longstay_auc": _safe_auc(b_val, lgbm_longstay),
            "lightgbm_coldstart_auc": _safe_auc(b_val, cold_pred),
            "catboost_longstay_auc": _safe_auc(b_val, cat_longstay),
            "tabular_only_lightgbm_longstay_auc": _safe_auc(b_val, tabular_pred),
            "tabular_only_catboost_longstay_auc": _safe_auc(b_val, tabular_cat_longstay),
            "tabular_only_blend_longstay_auc": _safe_auc(b_val, tabular_blend_longstay),
        }
        LOGGER.info(
            "Completed fold %s (%d train, %d validation) in %.1fs",
            fold, len(train), len(val), time.perf_counter() - fold_start
        )

    # Threshold selection is fold-wise: each held-out fold's thresholds use other OOF folds only.
    multiclass_metrics: dict[str, dict[str, object]] = {}
    longstay_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for model_name in (
        "baseline", "tabular_lightgbm", "tabular_catboost", "tabular_blend",
        "lightgbm", "catboost", "blend",
    ):
        prob_cols = [f"{model_name}_class_{i}" for i in TARGET_CLASSES]
        probabilities = output[prob_cols].to_numpy(dtype=float)
        y = output["AdoptionSpeed"].to_numpy(dtype=int)
        fold_values = output["fold"].to_numpy(dtype=int)
        threshold_preds = np.zeros(len(output), dtype=int)
        thresholds_by_fold = {}
        for fold in sorted(selected):
            fit_mask = fold_values != fold
            val_mask = fold_values == fold
            thresholds = (
                _thresholds(probabilities[fit_mask], y[fit_mask])
                if fit_mask.any()
                else np.array([0.5, 1.5, 2.5, 3.5])
            )
            threshold_preds[val_mask] = _ordinal_predictions(probabilities[val_mask], thresholds)
            thresholds_by_fold[str(fold)] = [float(item) for item in thresholds]
        multiclass_metrics[model_name] = {
            "qwk": _qwk(y, threshold_preds),
            "log_loss": float(log_loss(y, probabilities, labels=TARGET_CLASSES)),
            "macro_f1": float(f1_score(y, threshold_preds, average="macro", zero_division=0)),
            "thresholds_fit_on_other_oof_folds": thresholds_by_fold,
        }
    y_binary_selected = output["long_stay"].to_numpy(dtype=int)
    selected_folds = output["fold"].to_numpy(dtype=int)
    for model_name, column in (
        ("baseline", "baseline_longstay"),
        ("tabular_only_lightgbm", "tabular_lightgbm_longstay"),
        ("tabular_only_catboost", "tabular_catboost_longstay"),
        ("tabular_only_blend", "tabular_blend_longstay"),
        ("lightgbm", "lightgbm_longstay"),
        ("lightgbm_coldstart", "lightgbm_coldstart"),
        ("catboost", "catboost_longstay"),
        ("blend", "blend_longstay"),
    ):
        raw = output[column].to_numpy(dtype=float)
        platt, isotonic = _calibrate_oof(y_binary_selected, raw, selected_folds)
        output[f"{column}_platt"] = platt
        output[f"{column}_isotonic"] = isotonic
        longstay_metrics[model_name] = {
            "raw": _binary_metrics(y_binary_selected, raw),
            "platt": _binary_metrics(y_binary_selected, platt),
            "isotonic": _binary_metrics(y_binary_selected, isotonic),
        }

    if shap_model is None or shap_x is None:
        raise RuntimeError("Fold-0 LightGBM was not trained; SHAP cannot be computed.")
    cf_result = _counterfactual_uplift(
        output,
        transformer_by_fold,
        lgbm_by_fold,
        catboost_by_fold,
        heldout_raw_by_fold,
        sorted(selected),
        fast_dev=fast_dev,
    )
    shap_start = time.perf_counter()
    shap_result = _save_shap(shap_model, shap_x, shap_names, out_dir)
    LOGGER.info("SHAP analysis completed in %.1fs", time.perf_counter() - shap_start)
    metrics: dict[str, object] = {
        "calibration_status": (
            "cross_fitted_across_selected_folds"
            if len(selected) > 1
            else "not_calibrated_single_fold_fast_dev_only"
        ),
        "progression_ablation": {
            "tier_1_simple_linear_baseline": {
                "features": "Tabular + NLP; Ridge and LogisticRegression",
                "multiclass": multiclass_metrics["baseline"],
                "long_stay": longstay_metrics["baseline"],
            },
            "tier_2_tabular_nlp_only": {
                "features": "Tabular + NLP; LightGBM + CatBoost + probability blend",
                "multiclass": multiclass_metrics["tabular_lightgbm"],
                "catboost_multiclass": multiclass_metrics["tabular_catboost"],
                "probability_blend_multiclass": multiclass_metrics["tabular_blend"],
                "long_stay": longstay_metrics["tabular_only_lightgbm"],
                "catboost_long_stay": longstay_metrics["tabular_only_catboost"],
                "probability_blend_long_stay": longstay_metrics["tabular_only_blend"],
                "cold_start_rescuer_ablation": longstay_metrics["lightgbm_coldstart"],
            },
            "tier_3_multimodal_fusion": {
                "features": "Tabular + NLP + vision probabilities + fold-fit visual PCA",
                "multiclass": multiclass_metrics["blend"],
                "long_stay": longstay_metrics["blend"],
            },
        },
        "folds": fold_metrics,
        "multiclass": multiclass_metrics,
        "long_stay": longstay_metrics,
        "rescuer_metadata_ablation": {
            "feature": "observable rescuer_listing_count",
            "with_count": longstay_metrics["tabular_only_lightgbm"]["raw"],
            "without_count": longstay_metrics["lightgbm_coldstart"]["raw"],
        },
    }
    metrics["shap_top25"] = shap_result
    metrics["counterfactual_uplift"] = cf_result
    return output, metrics


def _counterfactual_uplift(
    oof: pd.DataFrame,
    transformers: dict[int, FoldFeatureTransformer],
    models: dict[int, ProbabilisticClassifier],
    catboost_models: dict[int, ProbabilisticClassifier],
    validation_data: dict[int, pd.DataFrame],
    folds: Sequence[int],
    fast_dev: bool = False,
) -> dict:
    predictions: dict[str, list[float]] = {
        key: []
        for key in (
            "photos_0_to_3",
            "photo_quality_coaching",
            "medical_readiness",
            "rich_description",
            "combined_intervention",
        )
    }
    changed_counts: Counter[str] = Counter()
    for fold in sorted(folds):
        raw = validation_data[fold].copy()
        transformer = transformers[fold]
        model = models[fold]
        fit_rows = oof.loc[oof["fold"].ne(fold)]
        calibrator = LogisticRegression(max_iter=1000) if len(fit_rows) else None
        if calibrator is not None:
            calibrator.fit(
                logit(np.clip(fit_rows["blend_longstay"].to_numpy(), 1e-6, 1 - 1e-6)).reshape(-1, 1),
                fit_rows["long_stay"].to_numpy(dtype=int),
            )

        def calibrated_risk(frame: pd.DataFrame) -> np.ndarray:
            features = transformer.transform(frame)[0]
            cat_model = catboost_models[fold]
            raw_risk = 0.5 * (
                np.asarray(model.predict_proba(features))[:, 1]
                + np.asarray(cat_model.predict_proba(features))[:, 1]
            )
            if calibrator is None or fast_dev:
                return raw_risk
            return calibrator.predict_proba(
                logit(np.clip(raw_risk, 1e-6, 1 - 1e-6)).reshape(-1, 1)
            )[:, 1]

        baseline = calibrated_risk(raw)
        interventions: dict[str, pd.DataFrame] = {}
        treatment_masks: dict[str, np.ndarray] = {}

        photos = raw.copy()
        zero = pd.to_numeric(photos["PhotoAmt"], errors="coerce").fillna(0).eq(0)
        photos.loc[zero, "PhotoAmt"] = 3
        photos.loc[zero, "gallery_photo_count"] = 3
        photos.loc[zero, "primary_width"] = 640
        photos.loc[zero, "primary_height"] = 480
        photos.loc[zero, "primary_aspect_ratio"] = 4 / 3
        photos.loc[zero, "primary_mean_luma"] = 150
        photos.loc[zero, "primary_area"] = 640 * 480
        photos.loc[zero, "gallery_mean_luma"] = 150
        photos.loc[zero, "gallery_std_luma"] = 8
        if "has_primary_image" in photos:
            photos.loc[zero, "has_primary_image"] = True
        if "predicted_pawpularity" in photos:
            current_scores = pd.to_numeric(photos["predicted_pawpularity"], errors="coerce")
            target_score = float(current_scores.quantile(0.75)) if current_scores.notna().any() else 50.0
            photos.loc[zero, "predicted_pawpularity"] = target_score
        interventions["photos_0_to_3"] = photos
        treatment_masks["photos_0_to_3"] = zero.to_numpy()
        changed_counts["photos_0_to_3"] += int(zero.sum())

        coaching = raw.copy()
        current_scores = pd.to_numeric(
            coaching.get("predicted_pawpularity", pd.Series(np.nan, index=coaching.index)),
            errors="coerce",
        )
        bottom_quartile = current_scores.le(current_scores.quantile(0.25)).fillna(False)
        target_score = float(current_scores.quantile(0.75)) if current_scores.notna().any() else 50.0
        if "predicted_pawpularity" in coaching:
            coaching.loc[bottom_quartile, "predicted_pawpularity"] = target_score
        for flag, value in (
            ("diagnostic_face", 1.0),
            ("diagnostic_eyes", 1.0),
            ("diagnostic_blur", 0.0),
            ("diagnostic_occlusion", 0.0),
        ):
            if flag in coaching:
                coaching.loc[bottom_quartile, flag] = value
        interventions["photo_quality_coaching"] = coaching
        treatment_masks["photo_quality_coaching"] = bottom_quartile.to_numpy()
        changed_counts["photo_quality_coaching"] += int(bottom_quartile.sum())

        medical = raw.copy()
        status_cols = ["Vaccinated", "Dewormed", "Sterilized"]
        medical_incomplete = ~medical[status_cols].apply(pd.to_numeric, errors="coerce").eq(1).all(axis=1)
        medical.loc[:, ["Vaccinated", "Dewormed", "Sterilized"]] = 1
        interventions["medical_readiness"] = medical
        treatment_masks["medical_readiness"] = medical_incomplete.to_numpy()
        changed_counts["medical_readiness"] += int(medical_incomplete.sum())

        description = raw.copy()
        original = description["Description"].fillna("").astype(str)
        sparse = original.str.len() < 40
        description.loc[sparse, "Description"] = (
            original[sparse].str.rstrip()
            + " Friendly pet seeking a caring family. Health and temperament details available from the shelter."
        )
        interventions["rich_description"] = description
        treatment_masks["rich_description"] = sparse.to_numpy()
        changed_counts["rich_description"] += int(sparse.sum())

        combined = coaching.copy()
        combined_incomplete = ~combined[status_cols].apply(pd.to_numeric, errors="coerce").eq(1).all(axis=1)
        combined.loc[:, ["Vaccinated", "Dewormed", "Sterilized"]] = 1
        combined_original = combined["Description"].fillna("").astype(str)
        sparse_combined = combined_original.str.len() < 40
        combined.loc[sparse_combined, "Description"] = (
            combined_original[sparse_combined].str.rstrip()
            + " Friendly pet seeking a caring family. Health and temperament details available from the shelter."
        )
        interventions["combined_intervention"] = combined
        treatment_masks["combined_intervention"] = (
            zero | bottom_quartile | combined_incomplete | sparse_combined
        ).to_numpy()
        changed_counts["combined_intervention"] += int(treatment_masks["combined_intervention"].sum())
        for key, changed in interventions.items():
            mask = treatment_masks[key]
            if not mask.any():
                continue
            probability = calibrated_risk(changed)
            predictions[key].extend((baseline[mask] - probability[mask]).tolist())
    return {
        key: {
            "mean_predicted_risk_reduction": float(np.mean(values)) if values else 0.0,
            "simulated_rows": len(values),
            "intervention_rows": int(changed_counts[key]),
            "interpretation": "Model-based counterfactual, not a causal effect estimate.",
        }
        for key, values in predictions.items()
    }


def _save_shap(model: object, x_val: np.ndarray, feature_names: list[str], out_dir: Path) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    values = shap.TreeExplainer(model).shap_values(x_val[: min(2000, len(x_val))])
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    importance = np.mean(np.abs(values), axis=0)
    order = np.argsort(importance)[::-1][:25]
    top = [
        {"feature": feature_names[int(index)], "mean_abs_shap": float(importance[index])}
        for index in order
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "shap_longstay_top25.json").open("w", encoding="utf-8") as stream:
        json.dump(top, stream, indent=2, allow_nan=False)
        stream.write("\n")
    display = top[:20]
    plt.figure(figsize=(10, 8))
    plt.barh(
        [item["feature"] for item in reversed(display)],
        [item["mean_abs_shap"] for item in reversed(display)],
    )
    plt.xlabel("Mean absolute SHAP value")
    plt.title("Long-stay LightGBM — top 20 features")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_longstay_top20.png", dpi=160)
    plt.close()
    return top


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--folds-file", type=Path, default=Path("data/processed/folds_adoption.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/image_manifest.parquet"))
    parser.add_argument("--vision-features", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/phase2"))
    parser.add_argument("--fast-dev", action="store_true", help="Use one fold and fewer boosting iterations.")
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.threads < 1:
        parser.error("--threads must be positive")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = _load_raw_data(args.raw_dir, args.folds_file, args.manifest, args.vision_features)
    available_folds = sorted(data["fold"].astype(int).unique())
    selected = args.folds or (available_folds[:1] if args.fast_dev else available_folds)
    if not set(selected).issubset(available_folds):
        raise ValueError(f"Requested folds {selected}; available folds are {available_folds}")
    if len(set(selected)) < 2 and not args.fast_dev:
        raise ValueError("At least two validation folds are required for OOF calibration.")
    if 0 not in selected:
        raise ValueError("Fold 0 must be included so the required fold-0 SHAP analysis can run.")
    predictions, metrics = _train_models(data, selected, args.fast_dev, args.out_dir, args.threads)
    predictions.to_parquet(args.out_dir / "oof_adoption_tabular.parquet", index=False)
    predictions.to_parquet(args.out_dir / "oof_adoption_multimodal.parquet", index=False)
    with (args.out_dir / "tabular_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with (args.out_dir / "counterfactual_uplift.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics["counterfactual_uplift"], stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
