# Research alignment and traceability

**25 December 2026 · evidence audit · design frozen**

[Architecture and equations](ARCHITECTURE.md) · [Plan and decision register](IMPLEMENTATION_PLAN.md)

## Evidence boundaries

### A — Chen et al., Dual-Scale Swin Transformer via Feature Alignment and Adversarial Discrimination for Retinopathy of Prematurity Diagnosis

[DOI 10.1109/JBHI.2025.3573318](https://doi.org/10.1109/JBHI.2025.3573318) · [PubMed abstract, PMID 41289110](https://pubmed.ncbi.nlm.nih.gov/41289110/) · [IEEE record](https://ieeexplore.ieee.org/document/11267459)

**Abstract only.** The indexed abstract describes intermediate synthetic styles bridging source and target, DS-Swin-T extraction, separate shallow detail and style encoders with corresponding alignment losses, advanced feature adversarial learning for style invariance and within-category consistency, and fusion of two classification scales. The evaluation distinguishes source-style performance from transfer to other styles. The abstract reports average accuracy of 97.91% at source and a maximum average of 93.66% on transfer. These are author reports under an incompletely observed protocol, never project results or thresholds.

IEEE full text was inaccessible during this audit. No verified branch resolutions, crop strategy, parameter sharing, synthesis algorithm, GAN use, exact alignment distances, adversarial sign or conditioning, fusion operator, class definitions, cohorts, patient separation, optimization settings, ablation results or author-stated limitations were available. Do not equate general ROP diagnosis with the project’s three grades. Reconcile the methods, tables and supplements against a lawful full copy before claiming fidelity. The simpler paired-view losses may fail to enforce class-conditional alignment.

### V — Zhou et al., Masked Vascular Structure Segmentation and Completion in Retinal Images

[PMC record](https://pmc.ncbi.nlm.nih.gov/articles/PMC12137004/) · [Accepted manuscript inspected](https://www2.neuroscience.umn.edu/eanwebsite/Masked_Vascular_Structure_Segmentation_and_Completion_in_Retinal_Images.pdf#page=3) · [DOI 10.1109/TMI.2025.3538336](https://doi.org/10.1109/TMI.2025.3538336)

**Full text verified in the author manuscript.** The PMC landing page presented a browser challenge. The manuscript identifies itself as accepted before final editing. Section and equation references below refer to that version.

- **III-A, Figs. 2–4.** TopoMask corrupts selected portions of thinned, branch-separated annotation skeletons after dilation. Noise replaces corresponding input regions. Complete labels supervise restoration. Masking increases then decreases, with the first and last tenths unmasked. The reported 40% peak is a starting hypothesis for a new dataset.
- **III-B, Eqs. 1–3.** The conceptual penalty is absolute predicted versus reference connected-component count difference divided by the paper’s pixel count #(Y_G). Eq. 2 uses mean summed horizontal and vertical absolute variation as a smoothness proxy. Eq. 3 combines BCE and connectivity with λ=1. The manuscript does not give a single expanded substituted expression resolving all normalization details. The explicit TV difference in our specification is an adaptation. Total variation does not uniquely determine topology.
- **III-C, Eqs. 4–5.** A second BCE-trained ViG-Ti operates after freezing the first model. Patch features form directed Euclidean k-nearest-neighbor graphs. Graph convolution with projections and residual feed-forward processing refines the initial prediction. This is a patch graph, distinct from a hand-built vessel skeleton graph. Inference runs both stages without TopoMask.
- **IV-A–C, Table I.** Five main vessel datasets span fundus, OCTA and ex-vivo rat 2PFM. Two additional artery/vein datasets explain the seven listed in the methods. DRIVE and RITE use 20/20, LES-AV 11/11, STARE four folds of 15/5, ROSE-1 90/27, OCTA-500 380/120 with original validation and test combined, and 2PFM 270/135. Training is separate per dataset. The authors report Adam at 0.0002, momentum described as 0.5, batches of four, up to 200 epochs per step, horizontal flips, rotations up to 30 degrees each way, dataset-specific sizes, fundus noise SD 20 per RGB channel and a 24 GB RTX 4090. These settings do not establish local runtime.
- **IV, Tables IV–V and Fig. 7.** The DRIVE ablations distinguish masking, connectivity, graph refinement and schedule. The paper discusses false detections and rings from masking and mitigation by refinement. Reported measures include Dice, Jaccard, clDice, connectivity/area/length product, Betti and Betti matching errors. A separate OCTA-500 analysis measures path/chord tortuosity in normal and diabetic retinopathy images. It does not validate infant plus grading or GAN label preservation.

**Transfer limitations identified in this audit.** Neither the inspected segmentation experiments nor the abstract establish performance on the proposed patient splits. Synthetic gaps differ from genuine invisibility. Completion may hallucinate connections. Vessel-only masks do not establish artery/vein identity. The proposed gate and generator require separate validation.

### Auxiliary references

[CycleGAN, Zhu et al.](https://arxiv.org/abs/1703.10593) motivates the two-way cycle control. [Grad-CAM, Selvaraju et al.](https://arxiv.org/abs/1610.02391) motivates class-gradient localization. The appearance generator, reliability gate, Swin attribution adaptation and acceptance protocol are project proposals. Their originality relative to all literature has not been established.

## Architecture drift and disposition

Status describes the revised design relative to the prior plan. Future modules remain unimplemented.

| Status | Component | Audit decision |
|---|---|---|
| Retained | Phase 0/1, patient isolation, geometry, conventional augmentation | Preserve existing source and test behavior |
| Retained | ResNet-18 and ordinary U-Net | Explicit controls only. U-Net may also host the enhanced V training recipe |
| Missing | A dual-scale backbone and representation fusion | Prior RGB baseline displaced the intended classifier. Restore both scales and a separate scale fusion operator |
| Missing | A intermediate synthesis, shallow alignment and deep discrimination | Restore as independent switches. Generator adversarial training cannot stand in for feature discrimination |
| Missing | V masked completion, connectivity objective and ViG | Restore all three. BCE + Dice alone omits the paper’s central mechanisms |
| Modified | Reliability-aware fusion | Replace arbitrary confidence weighting with supervised quality prediction and exact RGB bypass |
| Modified | GAN | Reclassify prior design as CycleGAN-derived. Compare a one-way constrained generator and independent anatomy checks |
| Missing | Grad-CAM | Make separate native-frame explanations a required research output |
| Intentionally deferred | Exact A replication, unverified hyperparameters | Requires full methods and reconciliation |
| Intentionally deferred | Full Betti matching, separate anatomical graph network, artery/vein-specific modeling | Require added algorithms or annotations. ViG remains in scope |
| Intentionally deferred | External inference and GAN admission when evidence is missing | Require compatible endpoint and reviewed labels respectively |

## Traceability matrix

IDs refer to [architecture sections](ARCHITECTURE.md). Paths are proposed under src/vascustyle. A denotes abstract-level evidence, V denotes manuscript evidence, P denotes an investigator proposal. Tests verify implementation behavior. Scientific gains require held-out comparisons.

| ID / evidence | Method → project change | Planned module | Definition / objective | Matched ablation | Acceptance test |
|---|---|---|---|---|---|
| D0 / Phase 1 | Existing split → task eligibility | datasets/readiness | Eligible original or verified training child | Audit excluded strata | Reject stale manifest, missing infant, cross-split parent or external style reference |
| A1 / A | Dual features → shared full-FOV Swin and projection | models/dual_swin | h=P[pool₁,pool₂], CE | ResNet, single, dual | Both scale paths receive gradients and a landmark maps to both views |
| A2 / A | Intermediate style → moment interpolation | data_views/style | Interpolate μ,σ with coefficient α | Raw vs intermediate | α=0 identity within tolerance, FOV exterior unchanged, training provenance enforced |
| A3 / A | Shallow heads → paired losses | models/alignment | L1 detail + squared style difference | Neither, each, both | Identical pairs zero, perturbed pair finite gradients, detect collapsed heads |
| A4 / A | Advanced adversary → reversal | models/domain | Domain CE, reversed encoder derivative | c=0 vs enabled | Same head gradient and opposite encoder gradient at unit reversal |
| V1 / III-A | TopoMask → controlled gap challenge | datasets/topomask | m(u), intact Y, BCE | No masking vs biphasic | Zero ends, 40% scheduled midpoint, labels byte-identical, clean inference |
| V2 / III-B | Connectivity → explicit TV proxy | training/topology | BCE + λ abs(ΔTV) | BCE, BCE+Dice, BCE+TV, optional soft-clDice | Hand-compute TV on tiny grid, verify finite nonzero gradient away from equality |
| V3 / III-C | Preserve patch ViG-Ti | models/vig_refiner | R(p), BCE | Same frozen S ± R | S unchanged including buffers, k valid neighbors, aligned output, no reference input |
| V4 / IV | Measure completion errors | evaluation/topology | clDice, Δβ₀, Δβ₁, hidden-region recall | Clean vs fixed gaps | Gap, ring and false-bridge fixtures trigger expected topology changes |
| F1 / P | Predict quality of transferred vessel path | models/reliability | MSE(r, out-of-fold clDice) | Constant, shuffled, learned | Disjoint fold provenance, empty-map rejection, r in [0,1] |
| F2 / P | Reliability-aware residual fusion | models/fusion | CE on z₀+rΔ | RGB, vessel only, ungated, gated | r=0 exactly restores RGB logits even with unavailable vessel input |
| G1 / P | Restrict translations to appearance | models/appearance_gan | Hinge + reference + identity | Conventional, CycleGAN, one-way | No reverse generator, bounded fields, unchanged exterior, no coordinate warp |
| G2 / P | Protect continuity and morphology | training/structure | Map, centerline, turn and width penalties | Remove each term independently | Inject break, false bridge, bend and focal widening. Detect each with its independent check |
| G3 / P | Protect grade and lineage | evaluation/generation_review | Teacher CE + KL, blinded agreement | With vs without teacher on quarantined pairs | Unreviewed, disputed, wrong-parent and nontraining examples cannot enter training |
| X1 / P | Adapt Grad-CAM to spatial tokens | inference/gradcam | ReLU of gradient-weighted channels | Per scale, vascular, randomized weights | Correct native landmark, no padding, flag constant maps, no checkpoint changes |

**Dependency for interpretation.** A1 fuses RGB scales. F2 fuses modalities. V3 refines spatial connectivity. A4 discriminates feature domains. G1 discriminates image appearance. Switching one on does not satisfy the others.

## Implementation evidence

- D0 and D6 infrastructure lives in study.py. The review file is a local attestation, never a substitute for source verification.
- D0 source details are recorded in [FARFUM](FARFUM.md) and [HVDROPDB](HVDROPDB.md). An unsigned template is produced by scripts/review_study.py only on successful preparation.
- A1–A4 and RGB X1 → src/vascustyle/rgb.py, tests/test_rgb.py. Paired losses are project adaptations. Random maps can be constant.
- V1–V4 → src/vascustyle/vascular.py, tests/test_vascular.py. The patch refiner uses the ViG-Ti width and depth with a project decoder. See https://arxiv.org/abs/2206.00272.
- G1–G3 → src/vascustyle/gan.py, tests/test_gan.py. No classifier ingestion of generated samples is enabled.
- F1–F2 and D6 → fusion.py, study.py, experiment.py, scripts/compare_arms.py and tests/test_{study,experiment,compare}.py. Training uses original records only. Checkpoints are local and matched to reviewed data.
- A2–A4, V1–V3, F1–F2 and G1 controls → configs/experiment.yaml, experiment.py and cycle_control.py. Both generators remain quarantined.
- X1 → demo.py and tests/test_demo.py. scripts/check_full_model.py checks production tensor shapes and exact RGB bypass. See [runbook](RUNBOOK.md).
- D0 → scripts/convert_hv_binary.py and study.py enforce separate linkage, mask fidelity and cloud attestations. See [readiness evidence](DATA_READINESS.md).
- D1–D6 → notebooks/VascuStyle_ROP_Training.ipynb calls colab.py and the shared experiment.py. precision.py handles supervised accumulation and AMP. GAN and reliability regression updates stay in FP32. The reference architectures are unchanged.
- D6 and X1 → reports.py validates cohort order and run signatures, and colab.py strips training state before reloading dual/fusion exports through demo.py. See [Colab runbook](COLAB.md).

## Auxiliary engineering check

[Procedural training and VascuSynth projections](PHANTOM.md) exercise the baseline U-Net and topology metrics only. Exclude these artifacts from all clinical arms and ablations. D1–D6 remain unchanged.
