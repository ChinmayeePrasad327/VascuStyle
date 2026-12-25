# HVDROPDB V3 vessel inventory

Agrawal, Ranjana and Kulkarni, Sucheta (2024). *HVDROPDB Datasets for Classification and Segmentation for Research in Retinopathy of Prematurity, Ranjana Agrawal*. [Mendeley Data V3](https://data.mendeley.com/datasets/xw5xc7xrmp/3), [DOI 10.17632/xw5xc7xrmp.3](https://doi.org/10.17632/xw5xc7xrmp.3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [dataset paper](https://www.sciencedirect.com/science/article/pii/S2352340923009010) describes the blood vessel subset as HVDROPDB-BV.

## Reproduce the inventory

1. Obtain the segmentation ZIP from the V3 landing page. Place the inner file at `data/raw/hvdropdb/HVDROPDB_RetCam_Neo_Segmentation.zip`. A whole-release download wraps it in another ZIP.
2. From the installed project environment run `python scripts/prepare_hv.py`. For a fresh isolated audit use `--root PATH` with the same raw directory layout. Existing outputs are protected.
3. Check `audit.json` and `inventory.csv` alongside the ZIP. The local report covers this one source. Run the standard preparation separately for any joint cross-dataset leakage audit.

The inner archive was observed locally at 342,021,639 bytes. Its SHA-256 is `0a3aa96bbe489fc2f9103bac80fdb3eddc4fc91533e87555446970e9d021c1d2`. The converter verifies the hash, selects only the fixed BV members, copies PNGs byte-for-byte under device-qualified names and writes an inventory and Phase 1 source index. No thresholding, resampling, grade mapping or new anatomical annotation is applied. Optic-disc and ridge files are excluded.

## Evidence and restrictions

The local 25 December 2026 audit decoded 100 images and their 100 paired masks with matching dimensions. It reported zero invalid rows, zero exact image duplicate groups and zero near-duplicate image pairs at distance ≤3 within BV. All 100 rows were unassigned, with no recorded patient IDs, laterality IDs or grades. The count of distinct infants is unknown.

| Device | Observed pairs | Image and mask size | Masks with exactly black and white RGB |
|---|---:|---|---:|
| Neo | 50 | 2040 × 2040 | 0 |
| RetCam | 50 | 640 × 480 | 50 |

The segmentation ZIP contains 600 PNGs and 16 directory entries. Its BV folders supply 50 Neo and 50 RetCam image-mask pairs by exact device and numeric basename. This is file correspondence only. It does not establish anatomical alignment or independent patient counts. No linkage table is included. The same numeric names recur across devices. Never convert an image number, device or mask name into an infant identifier.

All source rows have blank patient IDs and must remain unassigned. Obtain a verified deidentified image-to-infant crosswalk covering both devices, eyes and visits before patient-isolated splitting. Investigate duplicate images and resolve inconsistent annotations before publishing a training set. The inventory flags masks whose decoded RGB values do not contain exactly both black and white. Inspect channel semantics, foreground encoding and registration against official guidance. In particular, nonzero binarization could turn antialiasing or background artifacts into vessels. No threshold has been approved. Until these checks pass, exclude the source from training, reliability fitting, style references and evaluation.
