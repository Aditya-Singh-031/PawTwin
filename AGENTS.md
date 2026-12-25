# PawTwin Studio — Agentic Engineering Guardrails

- NEVER scrape, crawl, or query live PetFinder.my endpoints.
- NEVER commit raw competition data, photos, or credentials to git (Rule 4b).
- ALL cross-validation splits MUST group by connected components of `RescuerID` plus image duplicate clusters; zero leakage is required.
- ALL deployed browser models must target under 15 MB total INT8 ONNX, run client-side through `onnxruntime-web` (WebGPU with WASM fallback), and target near-$0 server cost.
- Use ONLY MIT / Apache 2.0-compatible pretrained weights and libraries.
- In `web/` and `widget/`, never allow bulk download or export of starter-dataset pet photos.
- On PARAM Himalaya, install Python packages via `conda-forge` because PyPI is blocked by the cluster firewall.
- Never run heavy training or full-dataset image hashing on `login02`; always submit through Slurm and wrap jobs with `/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif`.
- Use the `pawtwin` CPU environment for tabular, alignment, and SHAP work; use `pawtwin-gpu` for PyTorch/timm vision work.
- For every Apptainer invocation, use `env -u LD_LIBRARY_PATH apptainer exec` before the image, plus `--no-mount /etc/localtime --bind /scratch:/scratch`; add `--nv` only for GPU jobs.
- Keep pretrained model caches under `ml/cache/` and set both `HF_HOME` and `TORCH_HOME` there for vision jobs. Never commit caches or model checkpoints.
- PARAM Himalaya V100 GPUs are Volta/SM 7.0: use FP16 autocast and `torch.cuda.amp.GradScaler`; do not use bfloat16 or the newer `torch.amp.autocast` API.
- Cross-dataset duplicate images must inherit their Adoption leakage component's fold before Pawpularity model training.
- The GPU environment does not include PyArrow; vision Parquet outputs are serialized through the CPU `pawtwin` environment.
