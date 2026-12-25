# Implementation plan through 27 December 2026

**Supersedes the earlier baseline-first architecture proposal. Design D1–D6 approved.** See [specification](ARCHITECTURE.md) and [research evidence and traceability IDs](RESEARCH_ALIGNMENT.md). This is a conditional schedule, not evidence of completed model work.

## Approved decisions

| Decision | Recommended choice | Alternative or consequence |
|---|---|---|
| D1 · Chen fidelity | Proceed with clearly labeled abstract-informed A1–A4 adaptations, shared 224/448 Swin-T and paired style controls | Wait for full methods before selecting scales, losses and synthesis if replication is required |
| D2 · Completion | Keep TopoMask, BCE + TV proxy and separate ViG-Ti. U-Net is control and possible first-stage backbone | Permit a labeled no-ViG interim run only. Require graph comparison for full alignment |
| D3 · Reliability | Use out-of-fold clDice quality regression and residual gating | Permit ungated interim fusion if labels are insufficient. No validated target reliability claim without target masks |
| D4 · GAN | Compare one-way bounded appearance translation against conventional augmentation and CycleGAN | Keep the earlier two-way model and label it structure-regularized CycleGAN |
| D5 · Preservation | Require independently measured morphology tolerances and blinded grade adjudication for each admitted synthetic pair | Keep all generated images quarantined if this review cannot be resourced |
| D6 · Evaluation | Primary image-level macro-F1 with infant-clustered uncertainty, fixed patient holdout when supported | Predeclare grouped nested validation before fitting if holdout lacks support. Keep RIDIRP disabled pending endpoint approval |

Revision 1 approved by investigator on 25 December 2026. Record future amendments here. Research names remain provisional. Do not designate a baseline as the final model.

## Execution sequence

**25 December — current audit and prerequisites.** Preserve Phase 0/1 and the 10 existing regression tests. The configured data directory was absent at inspection. No real counts, training outcomes or compute budget are assumed. Confirm authorized access, release metadata, approved uses, consensus and infant linkage, mask semantics, device strata and reviewers. Check hardware and storage. Resolve D1–D6 before model coding. If supplied, reconcile Chen full text against A1–A4 and record discrepancies before implementing those decisions.

**26 December — engineering target after approval.**

1. D0 → task-specific eligibility, dependency lock, seed control, checkpoint and prediction schema. Fail closed on stale artifacts. Use isolated synthetic fixtures.
2. A1 → ResNet control, single Swin, dual Swin, then A2 → A3 → A4. Verify separate loss switches. Benchmark two-scale memory before long runs. A style arm cannot rely on external evaluation images.
3. V1 + V2 → V4 diagnostic tests → V3 refinement → repeat V4. Fit standard U-Net and enhanced variants only with verified masks. A1 and V1 can be developed independently.
4. A1 → X1 RGB overlays. Extend X1 after F2. If time is limited, finish a reproducible vertical run and report exactly which switches are absent.

**27 December — conditional integration and release.**

1. V4 plus patient-out-of-fold predictions → F1. Frozen RGB path plus reviewed transferred vessel predictions → F2. Compare ungated and learned gating with the same correction architecture. Complete X1.
2. Approved domains and controls → G1. Frozen vessel and training-only teacher paths → G2/G3. Quarantine until reviewed. Refit matched classifiers only on admitted training children. If unmet, defer GAN experiments explicitly.
3. Freeze eligible arms and analysis before test access. Run once on untouched real cases, export predictions and reports, replay inference from a clean process and record all incomplete steps. No last-minute architecture changes based on test results.

A full two-paper comparison with out-of-fold fitting, graph refinement, GAN review and multiple reruns cannot be promised by the deadline. Prioritize reproducibility and verified inputs over partial research claims.

## Experimental contract

- Predeclare model versions, weight sources, trainable layers, image views, optimizer, update budget, seed list, class weighting, loss coefficients, stopping rule, validation selection metric and tie-break. Tune on training and validation only. With grouped folds, refit all learned upstream operations inside the appropriate training fold. Never reuse an outer holdout for selection.
- Compare A1–A4 incrementally, then compare F2 against the same locked RGB path. Isolate V1 and V2 with a two-by-two masking/connectivity design before V3. Include matched augmentation budgets and a one-way generator without structural terms to separate generator architecture from loss effects. Unsafe variants stay in offline audits. Report all attempted arms.
- Report per-class support, confusion matrix, macro-F1, balanced accuracy, class sensitivity and specificity, calibration and eligible one-vs-rest AUC. Use paired infant-cluster resampling for differences, retaining both eyes and visits. Mark unsupported statistics undefined and report unusable resamples. Separate V4 topology, F1 reliability, G2/G3 rejection rates and X1 failure audits. Do not infer improvement from passing software tests.
- Before any real run, record the Git revision, working changes, environment, accelerator, deterministic settings, successful preparation receipt, dataset and split digests, exclusions, review ledger, resolved config and upstream checkpoints. Keep identifiers and images local. Save model state, optimizer, scheduler, RNG states, log, predictions, overlays and replay command in a unique ignored run directory.
- Release requires the original suite, Ruff, dependency check, applicable matrix tests, tiny deterministic end-to-end fixture, and reload agreement under a prespecified numeric tolerance. Distinguish synthetic-only, blocked, failed and completed per arm. A fixture run yields engineering evidence only.

## Honest deliverable levels

| Evidence available | Permitted deliverable |
|---|---|
| No verified datasets | Specification, fixtures and any completed smoke tests only |
| Verified classification cohort | RGB controls and completed dual-scale experiments, with missing style arms named |
| Verified vessel annotations as well | Segmentation, completion, graph and fusion comparisons actually executed. State target-transfer uncertainty |
| Reviewed style pairs and adequate compute | Eligible GAN experiments and matched controls |
| Independent compatible external labels | Separately specified external endpoint only |

A full-design report requires all approved A, V, F, G and X components or a documented amendment. Missing modules remain listed as missing even when the deadline passes.

## Execution record after freeze

Use [PROGRESS.md](../PROGRESS.md) for observed status and [the runbook](RUNBOOK.md) for CPU and GPU commands. The deadline does not override the following prerequisites.

- FARFUM acquisition is on hold. Revisit the authorized local path after institutional clearance. HVDROPDB images remain unassigned pending an official crosswalk and mask review.
- On authorized GPU infrastructure, fit original-only reference arms before transfer and fusion. Retain the review and run digests and document any hardware-specific determinism warnings.
- Inspect transferred vessels and grade eligibility independently. Keep adversarial generations in quarantine. No externally validated endpoint, accepted synthetic cohort, trained study checkpoint or clinical performance estimate exists.
- If release requirements cannot be met on 27 December, use 28 December for data reconciliation, independent replay and documentation. Do not lower acceptance gates.
