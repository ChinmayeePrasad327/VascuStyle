# VascuStyle-ROP

Reliability-Aware Vascular Feature Fusion and Structure-Preserving GAN Augmentation for Plus Disease Classification in Retinopathy of Prematurity.

The research pipeline targets three classes: 0 Normal (no plus disease), 1 Pre-Plus, and 2 Plus. This is a research prototype. The current implementation covers the environment, dataset audit, patient grouping, and preprocessing.

## Setup on Windows

Run from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip check
& $projectPython -m ruff check .
& $projectPython -m pytest -q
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
