# VascuStyle-ROP research architecture

**Frozen specification 1 · 25 December 2026 · D1–D6 approved**

[Evidence and traceability](RESEARCH_ALIGNMENT.md) · [Implementation plan and decisions](IMPLEMENTATION_PLAN.md)

This specifies a proposed experiment. Only Phase 0 and Phase 1 exist at the audited commit ade67fc. All choices below are project proposals unless attributed in the evidence record. No paper replication or clinical use is claimed.

## 1. Data boundary

Predict one image-level logit vector in the fixed order Normal, Pre-Plus, Plus. Use verified FARFUM-RoP consensus labels. Retain existing dataset-scoped patient assignment across eyes and visits, seed 42 and 70/15/15 targets. Before fitting, verify cross-cohort independence, resolve duplicate flags, quarantine unassigned and disputed rows, check class support by infant and freeze the eligible manifest with its preparation report. Missing task inputs block that task. Never infer grade from dataset, filename or device.

HVDROPDB V3 provides potential segmentation supervision only after checking release, IDs, device, vessel encoding and alignment. RIDIRP stays external with no default class mapping. No validation, test or external image may supply style, normalization statistics, training masks or generator examples. Use validation for model selection only. Keep evaluation images real.

Reuse Phase 1 crop, field of view (FOV), letterbox and inverse geometry. Generate views from the same native crop, with synchronized spatial augmentation before normalization. Never enlarge the 224 input to simulate added detail. Keep CLAHE off initially. Track laterality transformations. Cache deterministic predictions by image digest, geometry, preprocessing and checkpoint digest. Recompute or apply matched transforms when augmenting.

## 2. RGB and style path [A1–A4]

Proposed shared Swin-T processes the entire FOV at 224 and 448 pixels. Each branch uses patch size 4, window 7 and four hierarchical stages. Confirm memory feasibility before locking. For scale s, pool final spatial tokens inside valid FOV into h_s. Set h = P[ h_224 || h_448 ] with linear projection P to 256 features. Train a three-logit head by mean cross-entropy CE(y,z) = −log softmax(z)_y. Compare ResNet-18, single-scale Swin and dual-scale Swin separately. Weight sharing, sizes, pooling and heads are adaptations. These are not verified Chen et al. settings.

For paired source x and synthetic intermediate view x', use a bounded per-channel moment interpolation toward an authorized training reference. For each channel in the FOV, standardize x using its own mean and SD plus epsilon, then rescale by linearly interpolated SD and add interpolated mean. Clip to valid intensity range, preserve background and record interpolation coefficient and reference ID. Reject saturation or anatomy failures. This low-cost style control is separate from GAN translation. Without a valid second style, skip the transfer arm and identify any within-source perturbation as such.

For shallow map F_s use a detail head d on high-pass features and a style head t on channel means and SD. Proposed L_detail averages L1 distances of corresponding normalized d maps across views and scales. L_style averages squared distances of t embeddings for paired views. Track embedding variance and held-out style predictability to detect collapse. Apply CE to both accepted views. No claim that these reproduce paper losses.

A domain head D_f sees h through gradient reversal. Train D_f to minimize L_dom = CE(domain,D_f(h)). Encoder minimizes L_rgb = L_cls + a L_detail + b L_style − c L_dom, with nonnegative weights and reversal applied exactly once. Use balanced source/intermediate domains, matched by parent. Report when the discriminator only distinguishes synthetic views. No invented labels for domain B. Disable all style heads at inference. This feature adversary is independent of the GAN image critics.

## 3. Masked segmentation and completion [V1–V4]

Use a plain 512-pixel U-Net as control. The proposed full path uses a U-Net backbone trained with branch masking and topology supervision, followed by a separately trained ViG-Ti patch graph refiner. A backbone comparison must hold the training method fixed.

1. Thin verified binary ground truth Y, split at endpoints and junctions, record loops separately, select random contiguous branch portions, dilate and replace selected RGB pixels with Gaussian noise. Keep Y intact. Record dilation radius, noise units, clipping and realized skeleton coverage. Start with SD 20 in 8-bit units before scaling, validate on training examples. Mask only training inputs.
2. With normalized progress u in [0,1], propose m(u) = 0.4 max(0, 1 − |u−0.5|/0.4). This implements the reported warm-up, peak and cool-down with a project linear interpolation. Measure selected skeleton length fraction. Test alternate peaks on validation only.
3. Predict p = sigmoid(S(masked x)). Within FOV define TV(p) as the sum of absolute horizontal and vertical differences over valid adjacent pairs divided by valid pixel count. Use L_seg = BCE(p,Y) + λ |TV(p)−TV(Y)|, initial λ=1. This is our explicit smooth proxy interpretation of MaskVSC Eqs. 1–3. Do not backpropagate through hard component counts. Compare BCE alone and a separate BCE + Dice control. Test optional soft-clDice as an additional term, never attribute it to the paper's training objective.
4. Freeze S. Train R on unmasked training predictions against Y using BCE. Represent patches as nodes, connect directed Euclidean feature k-nearest neighbors, apply residual Grapher and feed-forward blocks and decode to an aligned probability map. Specify k, patch grid and decoder in the experiment configuration before training. Compare p against R(p) on identical cases. Preserve the full graph stage in the research design. If deferred, label output “masked segmenter without ViG”. Morphological cleanup is no substitute for this comparison.
5. At inference use raw preprocessed images, no artificial gaps or annotation inputs. Separately evaluate controlled gaps on a fixed annotated diagnostic subset. Measure recovery in the hidden region, new false bridges, Dice, clDice and absolute component and hole count errors. Fix foreground 8-connectivity and complementary background 4-connectivity with explicit FOV boundaries. Check both fragmented and spuriously connected examples.

For binary A,B define topological precision = fraction of skeleton(A) in B and sensitivity = fraction of skeleton(B) in A. clDice is their harmonic mean. For training use differentiable iterative soft morphology and stabilized denominators. Flag empty maps independently. Component counts, TV and overlap can each miss incorrect connections.

## 4. Reliability and fusion [F1–F2]

Freeze the selected vessel path. Compute v from a small convolutional encoder with pooled 128-dimensional output on predicted probabilities. Ground-truth masks never enter the classifier. Start with an RGB head z₀(h) and a residual correction z = z₀(h) + r Δ(h,v). Freeze the fitted RGB head and encoder during the first matched fusion comparison. Train the correction by CE. Use r=1 for ungated fusion, r=0 for bypass. Bypass invalid maps before feature extraction to avoid propagating NaNs.

Fit r in [0,1] using a sigmoid regressor on vessel-focused entropy, FOV coverage and inverse-aligned flip disagreement. Target per-image clDice against verified masks with mean squared error on patient-out-of-fold training predictions. Never fit on held-out test images. Report absolute quality error, rank association, coverage and failure cases. Compare constant, shuffled and learned gates. A high-confidence empty map must trigger rejection. Without independent target-domain masks, target reliability remains an unvalidated transfer proxy. Without sufficient out-of-fold predictions, defer learned reliability and report ungated fusion only.

## 5. Structure-constrained augmentation [G1–G3]

**Family decision.** The earlier two-generator cycle proposal is a CycleGAN derivative. Adding vessel loss changes its objective, without establishing a new GAN architecture. Retain ordinary CycleGAN as a control. The recommended alternative uses one reference-conditioned generator G(x,s), one target-style critic D_B, no reverse mapping and no cycle loss. A style encoder extracts s from eligible B training references. A convolutional predictor emits bounded smooth gain and bias fields on a coarse grid, upsampled without spatial warping. Within the FOV, x' = clip(x · (1 + δ tanh(g)) + ε tanh(b)). Outside it copy x. Log gain and bias bounds. This restricts geometric edits but can still erase faint vessels. No novelty claim follows from this distinction.

Use 256-pixel generator inputs to predict fields, apply fields to native RGB and derive all downstream views from the result. Fit only on verified training domains. Check device, population and disease confounding first. Reject domain transfer if style cannot be separated sufficiently from anatomy. No synthetic labels for ungraded B.

Proposed hinge critic loss is E[max(0,1−D_B(b_real)) + max(0,1+D_B(stopgrad(x')))]. Generator objective is

    L_G = −E D_B(x') + w_s L_ref + w_i L_id + w_p L_map
          + w_c L_center + w_t L_turn + w_d L_width + w_y L_grade

All w are nonnegative, tuned with training and validation only. L_ref matches FOV channel means and SD to the reference. L_id measures L1 change for self-reference. Freeze vessel and RGB teacher parameters but preserve gradients to generated pixels. Evaluate p and p' with the same frozen vessel path on original and generated views. Use reliable source regions and reject insufficient coverage.

| Property | Differentiable training proxy | Independent rejection check |
|---|---|---|
| Vessel occupancy and continuity | L_map = mean absolute probability difference. L_center = 1 − soft-clDice(p',p) | Compare component and hole changes, matched endpoint reachability, missing branches and false bridges |
| Tortuosity | L_turn = mean absolute change in local orientation variation along fixed source centerlines. Estimate axial orientation from smoothed probability structure tensors using doubled angles | Match branches between stable junctions. Compare arc length divided by endpoint chord and cumulative absolute turning. Reject unmatched, collapsed or newly connected branches |
| Dilation | L_width = mean absolute change of integrated soft probability along fixed normals to source centerlines | Compare paired local diameter profiles from twice the distance transform on matched centerlines, normalized by FOV diameter. Check focal widening and narrowing separately |
| Disease grade | L_grade = CE(y,T(x')) + KL(softmax T(x) ∥ softmax T(x')) for frozen training-only RGB teacher T | Require independent blinded paired grade review with adjudication before inclusion. Quarantine disagreement, uncertain cases and unreviewed samples |

Fix source locations, normal lengths and sampling intervals before comparing views. Exclude junction neighborhoods from width measurements and degenerate chords from ratios, report exclusions. Binary vessels alone cannot establish artery-specific or vein-specific preservation. Require appropriate annotations or expert review for those claims. Measure edits against independently annotated or reviewed examples, not solely the optimizing teacher. Define tolerances on training repeatability and reviewed perturbations before generating study samples. No constraint guarantees label preservation. If tolerances or reviewers are unavailable, keep the GAN experimental and exclude outputs from supervised training.

Record parent, reference, patient, transformation, checkpoint, seed and review outcome. Match real-parent exposure, number of updates and generated fraction across augmentation controls. Keep rejected candidates in a separate audit ledger.

## 6. Grad-CAM [X1]

For selected pre-softmax logit z_k and spatial activations A, compute α_j = mean_spatial(∂z_k/∂A_j) and M_k = ReLU(Σ_j α_j A_j). Hook a spatial Swin stage before pooling per scale, reshape using actual token grid metadata and run with gradients enabled even for frozen weights. For vascular attribution use the last spatial vascular encoder layer. Record gate and whether it was held fixed. A bypassed branch is unavailable. Export separate maps, invert padding/crop via Phase 1 Geometry.restore and overlay only inside native FOV. Report zero gradients and constant maps explicitly. Check localization with known-position fixtures, class switching, weight randomization and occlusion. Heatmaps are descriptive and cannot validate anatomy or causal reasoning.
