# PawTwin Studio — Agentic Engineering Guardrails

- NEVER scrape, crawl, or query live PetFinder.my endpoints.
- NEVER commit raw competition data, photos, or credentials to git (Rule 4b).
- ALL cross-validation splits MUST group by connected components of `RescuerID` plus image duplicate clusters; zero leakage is required.
- ALL deployed browser models must target under 15 MB total INT8 ONNX, run client-side through `onnxruntime-web` (WebGPU with WASM fallback), and target near-$0 server cost.
- Use ONLY MIT / Apache 2.0-compatible pretrained weights and libraries.
- In `web/` and `widget/`, never allow bulk download or export of starter-dataset pet photos.
- On PARAM Himalaya, install Python packages via `conda-forge` because PyPI is blocked by the cluster firewall.
- Never run heavy training or full-dataset image hashing on `login02`; always submit through Slurm and wrap jobs with `/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif`.
- Use `pawtwin` for CPU/tabular/alignment/SHAP jobs and `pawtwin-gpu` for PyTorch/timm vision jobs.
- Apptainer commands must be `env -u LD_LIBRARY_PATH apptainer exec ...`, with `--no-mount /etc/localtime --bind /scratch:/scratch` before the image; include `--nv` only for GPU execution.
- Keep `HF_HOME` and `TORCH_HOME` under `ml/cache/`; never commit pretrained weights, caches, or model checkpoints.
- For V100/Volta vision training, use FP16 through `torch.cuda.amp.autocast(dtype=torch.float16)` and `torch.cuda.amp.GradScaler()`; never use bfloat16 or the newer `torch.amp.autocast` API.
- Align Pawpularity duplicate components to their Adoption leakage-component fold before training shared vision models.
- The GPU environment omits PyArrow; serialize vision Parquet outputs through the CPU `pawtwin` environment.
