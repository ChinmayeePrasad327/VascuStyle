# VascuStyle-ROP

See the [private simulated-tree benchmark](docs/PHANTOM.md) for CPU training without patient data and [Indian research review](docs/INDIA_RESEARCH.md) for the local academic pathway.

Start with [VascuStyle_ROP_Training.ipynb](notebooks/VascuStyle_ROP_Training.ipynb) for the Colab workflow. Its default is an offline-data smoke test. See [GPU runbook](docs/COLAB.md) and [current dataset readiness](docs/DATA_READINESS.md) before selecting pilot or full. Real-data training remains blocked until a cohort passes the review gates.

Reliability-Aware Vascular Feature Fusion and Structure-Preserving GAN Augmentation for Plus Disease Classification in Retinopathy of Prematurity.

The research pipeline targets three classes: 0 Normal (no plus disease), 1 Pre-Plus, and 2 Plus. This is a research prototype. See [current evidence and blockers](PROGRESS.md), [frozen design](docs/ARCHITECTURE.md) and [reproduction instructions](docs/RUNBOOK.md). No clinical use or validated model is claimed.

For the local synthetic demonstration after installing the ML environment, run `python -m vascustyle.demo --smoke`. Add `--headless` for a terminal check. No dataset or checkpoint is required. The viewer suppresses predictions from random weights.

## Setup on Windows

Run from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip check
& $projectPython -m ruff check .
& $projectPython -m pytest -q tests/test_data_splits.py tests/test_preprocessing.py
```

On Linux, use `python3 -m venv .venv` and `.venv/bin/python` for each Python command.

## Audit and prepare datasets

Create verified source indices as described in [Dataset preparation](docs/datasets.md). The default paths and label mappings are in [data.yaml](configs/data.yaml).

```powershell
& $projectPython scripts/audit_datasets.py --config configs/data.yaml
& $projectPython scripts/prepare_data.py --config configs/data.yaml
```

The audit writes `data/manifests/audit.json`. Successful preparation also writes `data/manifests/manifest.csv`. Check the exit code before reusing a manifest. A failed run leaves existing manifests in place. Review cross-split perceptual hash matches before using the split for experiments.

For older CSVs with paths relative to the CSV directory, the original `validate_manifest.py` remains available.

See [Development log](docs/development_log.md) for verified results and open dependencies.
