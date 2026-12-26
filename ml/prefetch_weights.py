#!/usr/bin/env python3
"""Download and verify the timm checkpoints needed by Phase 2 and Phase 3."""

from __future__ import annotations

import os
from pathlib import Path

CACHE_DIR = Path("/scratch/adityas.sbb.iitmandi/pawtwin-studio/ml/cache")
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TORCH_HOME"] = str(CACHE_DIR)

import timm
import torch

MODEL_NAMES = (
    "convnext_small.fb_in22k_ft_in1k",
    "convnext_small.fb_in22k_ft_in1k_384",
    "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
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
        blobs = repository_cache / "blobs"
        if blobs.is_dir():
            files = [path for path in blobs.iterdir() if path.is_file() and not path.name.endswith(".lock")]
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    registered_384 = {
        name
        for pattern in ("*convnext_small*384*", "*swin_base*384*")
        for name in timm.list_models(pattern, pretrained=True)
    }
    required_384 = {
        "convnext_small.fb_in22k_ft_in1k_384",
        "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
    }
    missing = required_384.difference(registered_384)
    if missing:
        raise RuntimeError(
            "Requested 384px model names are not registered by this timm version: "
            f"{sorted(missing)}"
        )
    for model_name in MODEL_NAMES:
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        parameters = sum(parameter.numel() for parameter in model.parameters())
        cfg = dict(model.pretrained_cfg)
        paths = cached_checkpoint(model_name, cfg)
        if not paths:
            raise FileNotFoundError(f"timm loaded {model_name}, but its cached weight path was not found.")
        input_size = tuple(cfg.get("input_size", (3, 224, 224)))
        if model_name.endswith("_384") or "window12_384" in model_name:
            if input_size[-2:] != (384, 384):
                raise ValueError(f"{model_name} declares unexpected input size {input_size}")
        with torch.no_grad():
            sample = torch.zeros((1, 3, 384, 384), device=device)
            if device.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    output = model(sample)
            else:
                output = model(sample)
            if not torch.isfinite(output.float()).all():
                raise RuntimeError(f"{model_name} produced non-finite output at 384px")
        print(
            f"{model_name}: parameters={parameters:,} device={device} "
            f"input_size={input_size} forward_shape={tuple(output.shape)}"
        )
        for path in paths:
            print(f"  cache={path.resolve()}")
        del model, sample, output
        if device.type == "cuda":
            torch.cuda.empty_cache()
    os.environ["HF_HUB_OFFLINE"] = "1"
    for model_name in sorted(required_384):
        model = timm.create_model(model_name, pretrained=True).to(device).eval()
        with torch.no_grad():
            sample = torch.zeros((1, 3, 384, 384), device=device)
            if device.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    output = model(sample)
            else:
                output = model(sample)
        if not torch.isfinite(output.float()).all():
            raise RuntimeError(f"Offline 384px forward failed for {model_name}")
        print(f"offline_384_forward={model_name} shape={tuple(output.shape)}")
        del model, sample, output
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
