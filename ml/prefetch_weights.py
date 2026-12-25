#!/usr/bin/env python3
"""Download and verify the timm checkpoints needed by Phase 2 and Phase 3."""

from __future__ import annotations

import os
from pathlib import Path

CACHE_DIR = Path("/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/cache")
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TORCH_HOME"] = str(CACHE_DIR)

import timm

MODEL_NAMES = (
    "convnext_small.fb_in22k_ft_in1k",
    "convnext_atto.d2_in1k",
    "mobilenetv3_large_100",
)


def cached_checkpoint(model_name: str, pretrained_cfg: dict) -> list[Path]:
    hub_id = pretrained_cfg.get("hf_hub_id")
    if hub_id:
        namespace, repository = hub_id.split("/", maxsplit=1)
        repository_cache = CACHE_DIR / "hub" / f"models--{namespace}--{repository}"
        snapshots = repository_cache / "snapshots"
        if snapshots.is_dir():
            files = [
                path
                for path in snapshots.glob("*/*")
                if path.is_file() and path.name != "README.md"
            ]
            if files:
                return files
    torch_hub = CACHE_DIR / "hub" / "checkpoints"
    if torch_hub.is_dir():
        matches = list(torch_hub.glob(f"*{model_name.split('.')[0]}*"))
        if matches:
            return matches
    return []


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"HF_HOME={os.environ['HF_HOME']}")
    print(f"TORCH_HOME={os.environ['TORCH_HOME']}")
    for model_name in MODEL_NAMES:
        model = timm.create_model(model_name, pretrained=True)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        cfg = dict(model.pretrained_cfg)
        paths = cached_checkpoint(model_name, cfg)
        if not paths:
            raise FileNotFoundError(f"timm loaded {model_name}, but its cached weight path was not found.")
        print(f"{model_name}: parameters={parameters:,}")
        for path in paths:
            print(f"  cache={path.resolve()}")
        del model


if __name__ == "__main__":
    main()
