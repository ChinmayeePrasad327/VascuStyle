# Development log

## 2026-12-25 — Colab training and real-data readiness

Started on feature/app-evaluation at c3e63d4. The investigator confirmed the five-panel Tk smoke demonstration. Added a notebook with an isolated Python 3.12 environment, three profiles, reviewed Drive inputs, automatic baseline ordering, conditional advanced stages, private reports and minimal demo exports. The runner now supports sample-weighted accumulation, supervised CUDA mixed precision and scaler resume. The adversarial optimizers and final quality regression use FP32. A released test run requires an explicit list of approved checkpoint hashes.

Local verification used Python 3.12.10, torch 2.8.0+cpu and torchvision 0.23.0+cpu. The full pytest invocation succeeded with 72 collected cases, including CPU accumulation, a mixed-dtype gate, resume, release, notebook, converter and report checks. A random-weight Grad-CAM test can report a constant map. Ruff and pip check passed. The standalone notebook smoke command ran 22 fixture tests and returned all five viewer panels with scores suppressed. Colab installation, Drive mounting and GPU execution remain unverified.

The source recheck found no verified patient crosswalk. RetCam pairs require review and lossless conversion. The Neo masks have intermediate levels. FARFUM privacy and hosting authorization remain unresolved. No source images were downloaded or transformed during this sprint. No approved training manifest, real run, evaluation, or trained export was produced. See [data readiness](DATA_READINESS.md) and [Colab instructions](COLAB.md).

## 2026-12-11
### Phase 0 — Environment and repository

The starter contained a README and a CSV validator. Initialized local Git on `main` with no remote and retained the legacy validator. Added the package layout, isolated environment, phase-specific dependencies, data configuration, and ignore rules for local datasets, secrets, and generated artifacts. Future model and application directories can be created with their implementation. Project license selection is pending.

Verified Linux x86-64, Python 3.12.14, Git 2.56.1, three logical CPUs, approximately 9.7 GiB RAM, and approximately 7.5 GiB free workspace storage before installation. NVIDIA tooling and GPU device nodes were absent. The dependency installation and import tests passed on Python 3.12. PowerShell commands are documented in the README. PowerShell was unavailable in Cloud.

### Phase 1 — Dataset auditing

Implemented source-index adapters, structured audit and manifest commands, deterministic patient splits, exact duplicate detection and perceptual duplicate review, retinal crop and inverse geometry, and paired training augmentation. Tests use generated fixtures only.

The local audit reported missing indices for FARFUM-RoP, HVDROPDB, and RIDIRP. There are no observed class or patient counts to report. Located the official FARFUM-RoP and RIDIRP collections and confirmed HVDROPDB V3 release metadata, including its published license and vessel annotation subset. Export layouts, individual annotations and endpoint compatibility remain unverified. No dataset payloads were downloaded and no training was run.

Verification on Linux: 10 synthetic tests passed, Ruff passed, and pip reported no broken requirements. The default audit CLI wrote its report and returned status 1 because all three source indices were missing.

## 2026-12-25 — D1–D6 freeze and experiment infrastructure

Frozen at 775c022 on feature/app-evaluation. Added a common configuration, manifest integrity and review checks, grouped folds and bootstrap summaries. Ruff passed. Baseline and study fixtures passed (12), with the optional fusion test skipped during CPU wheel installation. No clinical results.

### D0 — ingestion

15 Phase 1, source adapter and readiness tests passed. Ruff passed. FARFUM metadata reviewed without image or worksheet acquisition. The automatic approval review rejected the sensitive-data download attempt. The official HVDROPDB full release yielded a checksum-verified segmentation ZIP. Vessel image identifiers alone cannot support infant grouping. See the dataset-specific records.

### Implement ResNet and shared dual-scale Swin with alignment and spatial attribution

A1–A4 and X1. Isolated torch 2.8.0+cpu and torchvision 0.23.0+cpu imports passed. Reversal test checks both encoder and discriminator. Initial exact floating-point assertion replaced with an absolute tolerance. Full integration suite passed 37 tests with a constant random Grad-CAM warning. No grade interpretation.

### Implement topology masking, completion, ViG refinement and vessel quality checks

V1–V4. Synthetic topology, graph freezing and segmentation gradients verified in the 37-test run. The HVDROPDB audit found 100 pairs with no infant IDs. Phase 1 preparation refused to publish a split. Retain all 100 as unassigned.

### Implement bounded appearance GAN and independent structural review gates

G1–G3. Tested one synthetic adversarial update, bounded edits, morphology failures and review rejection in the 37-test suite. No study candidates generated. Native admission remains quarantined.

### Integrate patient out-of-fold reliability, training resume and paired evaluation

D0, D6, F1–F2. The first combined run found an incorrect fixture factory signature. Fixed the fixture and verified 37 tests, including end-to-end temporary runs, model state and next-step replay, gate fallback, tie-aware ranking and paired resampling. One constant random map warning. No held-out study inference.

### Add matched ablation arms and a quarantined CycleGAN comparison

All 38 tests passed with one uninformative Grad-CAM warning. Ruff passed. Exercised the non-generative arms with generated records, separate GAN updates, and access rejection. Conventional augmentation shares seeds across views. No study model selection or test scoring performed.

### Package local Grad-CAM viewer, full-shape smoke check and cloud runbook

Verified a separate headless synthetic demonstration showing original, vessel estimate and three Grad-CAM panels with no scores. Production-size CPU inference using random weights verified 224/448 RGB, 512 vessel path and zero-gate bypass. The Tk window and GPU environment remain unverified. The final suite passed 38 tests including the 10 original tests. See RUNBOOK.md for replay and blocked research steps.

## 26 December 2026 · Nonhuman baseline and local eligibility

The interrupted BCE-only trial had empty validation masks through epoch five. A separate BCE plus Dice run completed eight CPU epochs. A resume overlapped the original final epoch and repeated the synthetic check. Both printed identical metrics. Verified contiguous history, validation selection, checkpoint digest and all 12 embedded projection PNGs. Use one writer per run. Remaining topology errors preclude claims of perfect connectivity. No patient results.

Python 3.12, Ruff clean, 75 tests passed with one constant Grad-CAM warning, five-panel headless CPU smoke passed. FARFUM awaits institutional review in India. HVDROPDB lacks verified infant mapping and Neo semantics. Cloud execution remains unverified. See [review draft](INDIA_RESEARCH.md).
