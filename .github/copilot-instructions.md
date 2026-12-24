# PawTwin Studio — Agentic Engineering Guardrails

- NEVER scrape, crawl, or query live PetFinder.my endpoints.
- NEVER commit raw competition data, photos, or credentials to git (Rule 4b).
- ALL cross-validation splits MUST group by connected components of `RescuerID` plus image duplicate clusters; zero leakage is required.
- ALL deployed browser models must target under 15 MB total INT8 ONNX, run client-side through `onnxruntime-web` (WebGPU with WASM fallback), and target near-$0 server cost.
- Use ONLY MIT / Apache 2.0-compatible pretrained weights and libraries.
- In `web/` and `widget/`, never allow bulk download or export of starter-dataset pet photos.
- On PARAM Himalaya, install Python packages via `conda-forge` because PyPI is blocked by the cluster firewall.
- Never run heavy training or full-dataset image hashing on `login02`; always submit through Slurm and wrap jobs with `/scratch/adityas.sbb.iitmandi/containers/jammy-scm.sif`.
