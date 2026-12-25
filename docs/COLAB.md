# VascuStyle-ROP · private Colab runbook

Open [the notebook](../notebooks/VascuStyle_ROP_Training.ipynb) from a branch that includes this sprint. The earlier c3e63d4 checkout lacks the new training commands. To replay a run, record its full Git revision in REVISION and select the same branch. Start with a fresh Colab runtime. The notebook verifies a clean checkout, creates a separate Python 3.12 environment using uv and installs the repository in editable mode. It uses the [PyTorch 2.8.0 and torchvision 0.23.0 wheel combinations](https://pytorch.org/get-started/previous-versions/). Keep the Colab kernel environment separate.

## Choose the workload

| Profile | Default behavior | Optimizer settings |
|---|---|---|
| smoke | CPU, generated fixtures, synthetic replay, GAN and report tests, headless viewer. No Drive mount, study reads or exported weights | Small fixture-specific settings inside the tests |
| pilot | Real ResNet-18 and U-Net baselines where eligible. No test release | Three epochs, batch one, four accumulated microbatches, two training folds if requested |
| full | Real baselines, controls, Swin, masked completion, graph, reliability, fusion and permitted generator stages | Thirty epochs, batch one, eight accumulated microbatches, three training folds |

The overlays in configs/profiles extend configs/experiment.yaml. ARMS selects jobs without changing upstream settings. Explicit arm selection in pilot also allows staged integration checks. OVERRIDES accepts epochs (at least three), batch, accumulation, amp and lr. Set a new RUN_ID when changing settings, eligibility, source preparation, or revision. The defaults are engineering starting points. Freeze the research protocol separately.

## Prepare the private bundle locally

Read [dataset requirements](DATA_READINESS.md), [FARFUM](FARFUM.md) and [HVDROPDB](HVDROPDB.md). No notebook step grants rights, requests public sharing, acquires raw sources, infers infant identifiers or authorizes generated derivatives. Evidence must cover **Colab processing and private Drive storage** before any upload. Avoid shared Drives, public notebook outputs and service credentials in cells. Mounting Drive exposes files to runtime code. Review the selected commit first. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

1. Use an isolated authorized checkout or a private copy of its data configuration. Index only authorized cohorts with verified annotations. A single eligible source is sufficient for its own baseline. Point the HVDROPDB index at the reviewed conversion if eligible. Keep data_root relative to the data YAML. Avoid transferring unrelated sources.
2. Run `python scripts/review_study.py` locally with the intended experiment config. It runs Phase 1 preparation and writes an unsigned template only on success. The existing unassigned HVDROPDB inventory alone cannot pass this step. Preserve the hashes. Do not reuse a stale manifest.
3. Review actual patient grouping, device strata, full class support, mask pairing, duplicate findings, provenance and independence. Record private evidence for each attestation. The common flags and cloud_authorized must be true only after review. The latter is distinct from local-use permission. Baseline training needs no transfer, style-pair or GAN permission. Keep all three additional flags false until those reviews are complete. The application cannot verify the identity of an attesting reviewer.
4. Copy the exact configuration, approved manifest, audit, review and referenced files to the private bundle. Preserve bytes and relative paths. Never publish images, crosswalks or the review with Git. The notebook never loads external RIDIRP as a training source.

```text
MyDrive/VascuStyle/
  configs/data.yaml
  data/manifests/{manifest.csv,audit.json,review.json}
  data/raw/...                         approved, indexed original files
  data/reviewed/...                    approved converted masks where needed
  experiments/<profile>/<RUN_ID>/      created by the runner
```

## Execute in order

1. Run all with smoke. Select a GPU runtime and a compatible wheel for pilot or full. Explicitly set ALLOW_PRIVATE_DRIVE only after clearance. ACTION check performs eligibility checks. Each cohort is evaluated separately. A missing or inadequate cohort is reported as blocked. Structural corruption, patient leakage and stale review digests are never repaired automatically.
2. Use ACTION train, PROFILE pilot and either default baselines or a named subset. Verify real validation, saved artifacts and the ability to resume before advanced experiments. The scheduler inserts prerequisite controls ahead of every advanced request in the same profile. It does not promote a pilot checkpoint to the full run.
3. Use full with selected ARMS to stage approved experiments. For example, dual requires ResNet-18. The sequence masked, vig, reliability requires U-Net and sufficient distinct training infants. Aligned pairing requires both baseline cohorts and style_pairs_reviewed. Inspect transferred vessel quality before transfer_reviewed. Run fusion only after this review. See the [arm inventory](RUNBOOK.md).
4. The proposed gan requires approved transfer, aligned and refined vessel teachers, reviewed paired domains and gan_derivatives_authorized. The cycle comparator also requires derivative permission. A checkpoint is not evidence of augmentation eligibility. All generated candidates stay quarantined. The existing gan.require_admission API checks training parents, independent paired masks, prespecified morphology tolerances, blinded grade agreement and adjudication. The classifier still accepts only original rows.
5. Keep SHOW_AGGREGATES off for notebooks that might be shared. The reports/validation directory holds confusion matrices, one-versus-rest ROC images, ablations.csv, segmentation.csv when applicable, and summary.json. The runner checks artifact digests, membership and label order before rendering. Image-level outputs are private. For classification comparisons use the existing paired bootstrap tool with the resolved configuration in the same environment.
6. Freeze a test release only after model selection. Select the exact predictive arm names and hashes in test_release.template.json, remove unrelated arms, and record the approved decision in a separate test_release.json with approved true. Keep the record private. Use full, ACTION test and the identical explicit ARMS list. Existing matching evaluations are reused. No GAN test scoring is defined. Never use test metrics to select the model.
7. Transfer demo/dual.pt or demo/fusion.pt to an approved desktop. These are stripped state dictionaries with preprocessing metadata and source hash. Use the same data preprocessing as the training study. Run `python -m vascustyle.demo --checkpoint PATH`. Only these two architectures are supported by the existing viewer.

## Restart and evidence limits

The scheduler records resolved.json and environment.jsonl. Checkpoint stamps include the resolved config, revision, data receipt and dependency digests. Reuse an unchanged run ID after interruption. A completed arm skips refitting. A partial arm reloads last.pt at the preceding epoch boundary, including optimizer, scaler and random state. Start a new run ID if interrupted before any epoch was saved. A reliability job recomputes training-only out-of-fold features before regressor resume. The two-optimizer GANs and final small reliability regression run in FP32 without accumulation. Supervised and out-of-fold neural updates support CUDA autocast and GradScaler, with the final incomplete window normalized by its actual sample count.

Drive can throttle repeated file reads. Keep storage and runtime budgets under observation, particularly for full training. CUDA nondeterministic kernel warnings are possible. The local CPU tests cannot certify Colab runtime availability, CUDA throughput, or clinical performance.
