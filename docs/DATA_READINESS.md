# Dataset readiness before a GPU run

**25 December 2026 · Both real-data baselines are blocked.** A GPU, successful smoke test or mounted Drive cannot establish eligibility. No images were downloaded for this recheck. The review used public metadata, the local DOI receipts and read-only inspection of the existing BV inventory and mask pixels.

| Baseline | Evidence still needed | First eligible experiment |
|---|---|---|
| FARFUM-RoP | Clearance for the planned use and storage, authorized image and consensus export, verified infant groups, adequate support and reviewed splits | ResNet-18 |
| HVDROPDB-BV | A custodian-supplied deidentified crosswalk across devices, visits and eyes, verified vessel semantics and alignment, authorized storage and reviewed splits | U-Net |
| RIDIRP | Independent cohort and compatible endpoint | External evaluation only, never a training substitute |

Run the eligible baseline first. An incomplete second cohort does not justify relaxing either baseline's requirements. Keep style references, transferred vessel features and GAN training disabled until their additional prerequisites are satisfied.

## HVDROPDB V3

The [Mendeley V3 release](https://data.mendeley.com/datasets/xw5xc7xrmp/3) lists CC BY 4.0, distinct classification and segmentation subsets, and manually prepared expert annotations. The [dataset article, Fig. 5 and data description](https://pmc.ncbi.nlm.nih.gov/articles/PMC10749257/) describes the temporal and posterior BV views. The published experimental split ratios do not provide a per-image patient crosswalk. No verified crosswalk or approved Neo intensity threshold was found in the checked material. The separate ROP-versus-normal dataset does not supply the three approved grades.

The [existing source audit](HVDROPDB.md) found 100 unassigned pairs. This follow-up checked each mask's PIL mode, equality of all three channels at every pixel and the number of distinct RGB triples. Each of 50 RetCam masks was RGB with identical channels and exactly black and white pixels. Each of 50 Neo masks was RGB with identical channels and 256 levels. These pixel counts cannot establish foreground polarity, anatomical registration, patient identity or how to interpret intermediate levels. No threshold, nonzero rule or assumed single-patient-per-image split is approved.

### Reviewed subset conversion

Run locally only after clearance. Keep the original [V3 inventory](HVDROPDB.md) and original segmentation ZIP. Obtain a private linkage CSV from a responsible reviewer using the official *source-index* image keys, without the manifest's dataset prefix. Require one row per explicitly eligible image. Put the same canonical deidentified infant key on every related image. Never generate patient identifiers from image names, camera type, row position or image resemblance.

```csv
image_id,patient_id,reviewer,linkage_reference,patient_verified,pair_verified,white_vessel_verified,inventory_sha256,image_sha256,mask_sha256
```

* The reviewer and linkage reference must identify the private provenance record. The three attestations must each be true only after checking infant grouping, image-mask registration and the meaning of white foreground. No code can authenticate a reviewer from a CSV.
* Record lowercase SHA-256 digests of the exact bytes of the reviewed inventory CSV, original image PNG and original mask PNG. They are file hashes, distinct from Phase 1 decoded-image hashes. Preserve the reviewer’s source records and rationale for excluding other pairs privately.
* Use only reviewed binary pairs. Including an ambiguous row rejects the entire export. A RetCam-only study requires a prespecified device restriction and a new support check. Do not claim cross-device validation for a single-device subset.

```bash
python scripts/convert_hv_binary.py --root data --linkage /private/reviewed.csv
```

The converter checks the pinned ZIP, matches each selected pair against archive members, inventory and original files, then selects a single identical RGB channel and verifies a lossless round trip. It stages fresh L-mode masks, an index and a private provenance receipt under `data/reviewed/hvdropdb/`. A prior export is protected. It never edits the raw source or authorizes training.

For a config alongside `configs/data.yaml`, set only the HVDROPDB index to `../data/reviewed/hvdropdb/index.csv` in a private copy, preserving the original data root and relative paths to the source images. Point the experiment's data configuration to that copy. Repeat Phase 1 preparation, duplicate review and study attestation in the final authorized environment. The converter was tested on generated fixtures only. No real mask was converted.

## FARFUM-RoP

The local [metadata receipts](FARFUM.md) contain the same 70 versioned item DOIs as the recorded collection membership. All 71 DataCite rights entries including the collection indicate CC BY 4.0. All 70 stored item-level Figshare license fields were blank. See the [collection registration](https://api.datacite.org/dois/10.6084/m9.figshare.c.6721269.v2), [label registration](https://api.datacite.org/dois/10.6084/m9.figshare.23609643.v10) and [Figshare label record](https://api.figshare.com/v2/articles/23609643/versions/10).

The [publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC11525552/) describes anonymized infant archives, consensus grades and ethics review for open publication. [CC BY 4.0, sections 2 and 3](https://creativecommons.org/licenses/by/4.0/legalcode.en) covers licensed copyright uses and adaptation subject to its terms, with separate treatment of privacy rights. This is affirmative copyright metadata. A blank field grants no further rights. Neither the paper nor the receipts document this project's privacy clearance or approved cloud destination. The previous automatic approval review rejected the acquisition attempt. Keep acquisition on hold for [local ethics determination](INDIA_RESEARCH.md), without a duplicate copyright request, and follow the [authorized local importer instructions](FARFUM.md) once resolved. Never equate consent for publication with project-specific approval of Drive storage or synthetic derivatives.

## Colab safeguards

Mount only an authorized private location after confirming the intended compute environment, access controls and retention policy. Keep linkage files, study reviews, image-level predictions, generated candidates and checkpoints private. Avoid patient identifiers in saved notebook outputs. Confirm data, manifest, report and upstream checkpoint digests before resuming. Review the class and infant support of every intended partition, fold and device subset. Do not mix visits, eyes, generated children or style references across partitions. Quarantine unassigned records and generated images. Keep RIDIRP outside fitting, calibration, model selection and style transfer.
