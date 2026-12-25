# Reproducing VascuStyle-ROP

Use the repository root. The experiment configuration is [configs/experiment.yaml](../configs/experiment.yaml). It references the original [data configuration](../configs/data.yaml). Dataset paths inside that file are relative to its directory. Experiment paths are relative to the working directory. Do not publish data, raw logs, overlays, model artifacts or patient-level predictions.

## Windows CPU development

Use Python 3.12 x64. The optional ML installation is large. Run only one worker on a 4 GB laptop. The full research models are intended for a separate GPU environment.

```powershell
$p = ".\.venv\Scripts\python.exe"
& $p -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
& $p -m pip install -r requirements-ml.txt
& $p -m pip check
& $p -I -c "import torch,torchvision; print(torch.__version__, torchvision.__version__)"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
& $p -m ruff check .
& $p -m pytest -q
& $p -m vascustyle.demo --smoke --headless
& $p -m vascustyle.demo --smoke
```

The last command opens a local Tk viewer. Use a Python build with Tk. Smoke mode deliberately accepts only a generated pattern, uses reduced-width networks, and hides disease scores. The integration test exercises training, frozen upstream models, held-out quality fitting, save/reload and a simulated evaluation in a temporary directory. No fixture checkpoint should be used as a research model. For the original environment without ML extras run the Phase 1 test files explicitly.

## Before training

1. Follow [FARFUM](FARFUM.md) and [HVDROPDB](HVDROPDB.md). Do not guess patient identifiers. Prepare aligned single-channel binary vessel annotations only after documented review. Record any conversion and the official image-to-infant crosswalk in the private study ledger. Do not include RIDIRP in the fitting cohort.
2. Run `python scripts/review_study.py`. Phase 1 preparation must succeed before generation of an unsigned review file. Archive old review files before preparing a different study. A pre-existing manifest from a failed command cannot serve as approval.
3. Inspect the split by patient, class, device, duplicates, missing assignments, grade conflicts, fields of view, mask semantics and source terms. The review JSON contains digests and false flags. A responsible reviewer records evidence and attests each applicable prerequisite only after checking it. The common gates cover authorization, cohort independence, resolved duplicates, pairing and labels. Require all three grades in every classification partition. Record excluded rows. Do not alter a partition to optimize test results.
4. Set style_pairs_reviewed only if the full training reference pool is appropriate for paired style transfer. Reject excessive clipping. Inspect vessel predictions on approved target training examples before recording transfer_reviewed. Record gan_derivatives_authorized separately before GAN training. Never infer these approvals from file accessibility. These flags are local attestations, not authentication. Changes to branch approvals do not invalidate earlier segmentation training.
5. Freeze config, code, seed, eligibility and protocol. Use a new output directory for each experiment configuration. Keep all prerequisite arms in the same directory. The default epoch count and loss coefficients are initial settings, not validated optima.

## Example GPU environment

Use a private authorized instance with compatible NVIDIA drivers, sufficient GPU memory and a fresh Python 3.12 environment. Upload data only where the data-use agreement permits. This Linux example requires CUDA-compatible wheels. Run the checks before accepting any experiment. No GPU execution was verified on the local laptop.

```bash
set -euo pipefail
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
python -m pip check
python -c 'import torch,torchvision; print(torch.__version__,torchvision.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
python -m pytest -q
mkdir -p experiments
python -m pip freeze > experiments/environment.txt
git rev-parse HEAD > experiments/revision.txt
git status --short > experiments/worktree.txt
nvidia-smi > experiments/hardware.txt
for arm in resnet single dual unet masked vig reliability; do
  python -m vascustyle.experiment "$arm" --device cuda
done
```

Run only arms whose data are ready. The first three require verified classification labels. U-Net through reliability require approved vessel masks. Reliability refits segmentation and graph models independently for each training fold, using fixed epoch budgets. This can be expensive. A resumed reliability run recomputes out-of-fold features before restoring the training state. The graph model is a ViG-Ti-inspired segmentation adapter, not an exact reproduction. CUDA operations with unavailable deterministic implementations emit warnings. Record these with the environment and rerun seeds before claiming reproducibility across machines.

After source-style review and target transfer inspection run the following eligible arms.

```bash
python -m vascustyle.experiment aligned --device cuda
python -m vascustyle.experiment ungated --device cuda
python -m vascustyle.experiment fusion --device cuda
python -m vascustyle.experiment gan --device cuda
```

The baseline models start from random weights. The conventional dual-Swin arm reuses the original Phase 1 geometry and photometric augmentation with one shared per-image seed across training views. Run python -m vascustyle.experiment conventional --device cuda for that comparison. The two RGB views are sampled separately from the same original. Both mask_only and masked corrupt training images using TopoMask. The aligned arm synthesizes intermediate views from verified training references. Validation uses the original RGB path. The fusion arms freeze the aligned classifier and refined vessel pipeline. The experimental GAN uses the 512-pixel preprocessed FOV in the training driver and a 256-pixel field predictor. The generator API accepts native-resolution tensors. No automated GAN admission is enabled. Independent masks, predeclared tolerances, blinded paired grades and adjudication are required by gan.require_admission. The driver accepts original manifest rows only.

## Resume, evaluation and viewer

```bash
python -m vascustyle.experiment fusion --device cuda --resume
python -m vascustyle.experiment ungated --device cuda --test
python -m vascustyle.experiment fusion --device cuda --test
python scripts/compare_arms.py ungated fusion
python -m vascustyle.demo --checkpoint experiments/fusion/best.pt
python -m vascustyle.demo --checkpoint experiments/fusion/best.pt --image /private/example.png --headless
```

Use resume after an interrupted epoch sequence with unchanged inputs and settings. Epoch-boundary last.pt includes optimizer and random state. best.pt uses validation macro-F1, mean clDice or negative quality MAE as appropriate. The GAN records the final batch losses per epoch and has no validation-selected best checkpoint. A second test export is refused. Compare classification arms on the same ordered cases. The paired statistic is right minus left macro-F1. Resample infants with replacement, keep both eyes and visits together, report unsupported draws and suppress intervals with fewer than 100 valid draws. Check support before inference. Test artifacts are private.

The viewer accepts dual and fusion checkpoints. Use matching preprocessing. Scores are uncalibrated. Heatmaps hold the reliability gate fixed and report unavailable or constant branches. This tool has no clinical indication.

## Provenance and optional full check

The Windows package snapshot is requirements-windows-cpu.lock. For a matching CPU environment install the pinned CPU wheels first, then run the following from the project root.

    python -m pip install -r requirements-windows-cpu.lock
    python -m pip install --no-deps -e .
    python -m pip check

Run python scripts/check_full_model.py separately with other ML processes stopped. This serial inference check uses random weights at 224, 448 and 512 pixels and tests shape and RGB fallback only. It does not save weights or make disease claims.

## Matched control inventory

Each name below is an experiment arm for python -m vascustyle.experiment. Use the same config, eligibility, seed, epoch budget and partition identities. Treat every ablation as a separate predeclared hypothesis. Do not select the comparison after seeing test data.

| Question | Arms |
|---|---|
| Encoder and scales | resnet, single, dual, conventional |
| Paired image and feature alignment | intermediate, detail, style, aligned_no_domain, aligned |
| Completion and TV interaction | unet, mask_only, connectivity_only, masked |
| Patch refinement | masked, vig |
| Value of vessel information | aligned, vessel_only, ungated |
| Value of quality weighting | ungated, constant, shuffled, fusion |
| Translation objective | cycle, gan |

Run prerequisites as in the training example. The vessel_only arm requires vig. The constant arm uses a fixed 0.5 gate and the ungated arm uses 1. Both still bypass invalid maps. The shuffled control rotates a seeded permutation of quality values separately inside the training, validation or test partition. It uses no grades and never exchanges values across partitions. It is a cohort-dependent negative control and cannot serve as single-case inference. The reliability fit is patient out-of-fold within training. HVDROPDB quality does not establish target calibration.

The cycle comparator uses two residual translators and two patch critics, least-squares adversarial losses, cycle reconstruction and identity terms. It shares the small critic architecture and AdamW training infrastructure. This is an experimental CycleGAN-family control rather than an exact reproduction of a specific release. Run it with the cycle arm after authorization. The one-way generator has no inverse network. Use the gan_weights configuration to remove a structural term in an isolated output tree. Setting a coefficient to zero never disables the independent safety checks. The generator cannot admit any child into a training manifest.

Use scripts/compare_arms.py for classification endpoints only. The paired comparison uses patient IDs from the exact reviewed manifest and refuses changed record order. Diagnostic gap fixtures and morphology perturbations are software tests. No experiment here establishes a medical threshold.
