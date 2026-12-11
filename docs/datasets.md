# Dataset preparation

Keep authorized dataset files under the configured `data_root`, which defaults to `data/`. The dataset adapters consume a CSV index derived from each official export. Derive IDs and annotation pairings from verified metadata. Record the source URL, version, license, and any conversion decisions with the experiment.

| Dataset key | Role | Required evidence |
| --- | --- | --- |
| `farfum_rop` | Plus disease classification and later GAN Domain A | Official consensus grade and stable infant ID across eyes and visits |
| `hvdropdb` | Vessel segmentation and later GAN Domain B | Verified V3 release, usage terms, infant and device metadata, and official mask pairing |
| `ridirp` | Independent external validation | Release documentation and compatible plus-disease labels before assigning any class mapping |

The FARFUM-RoP paper reports 1,533 images from 68 patients. These are published counts. The associated collection is linked by the paper. Verify the terms for each file and intended use before producing or sharing derivatives. [Paper](https://doi.org/10.1038/s41597-024-03897-7) · [Dataset collection](https://doi.org/10.6084/m9.figshare.c.6721269.v2)

The HVDROPDB V3 release lists a CC BY 4.0 license, RetCam and Neo devices, and separate classification and segmentation subsets. Its description lists vessel, optic-disc, and ridge annotations. Per-image vessel eligibility, pairing, patient identifiers, dimensions, and grade semantics still require inspection of the files. [HVDROPDB V3](https://doi.org/10.17632/xw5xc7xrmp.3)

The RIDIRP paper reports that pre-plus was absent from its cohort. Keep the default map empty while verifying released per-image labels and defining any compatible restricted external endpoint. [RIDIRP paper](https://doi.org/10.1038/s41597-024-03409-7) · [Dataset collection](https://doi.org/10.6084/m9.figshare.c.6626162.v1)

## Source CSV

Use UTF-8 and an index at the location configured for each dataset. Required columns are `image_id` and `image_path`. Supply `patient_id` for patient-wise internal splitting. Optional columns include `eye_id`, `device_id`, `mask_path`, `original_label`, and individual grade columns beginning with `grade_`. FARFUM-RoP rows require a mapped consensus label in `original_label`.

```csv
image_id,patient_id,eye_id,device_id,image_path,mask_path,original_label
example-image,example-infant,left,,raw/farfum_rop/example.png,,Normal
```

All image and mask paths are relative to `data_root`, even when the index is nested. The audit checks file decoding and paired dimensions. Confirm anatomy, laterality, and mask semantics against official annotations. The sample row above is illustrative.

## Splits and leakage

The preparer targets a 70/15/15 patient partition independently per internal dataset. Seeded assignment accounts for image class counts. With few patients or rare classes, a split may be empty or lack a class. An internal row without an official patient ID remains unassigned. Patient grouping is dataset-scoped. Independent validation requires checking that cohorts are distinct using authorized metadata where available.

RIDIRP rows go into `external` and the default label map is empty. Keep them out of training and only evaluate a verified compatible endpoint. Exact matches of decoded RGB content across partitions block manifest publication. Perceptual hash matches are review candidates. They can miss duplicates or flag visually similar, unrelated images. Resolve candidates before evaluating models. Future augmented records must reference an original in the matching patient's training partition.

## Preprocessing

`vascustyle.data.preprocessing.preprocess` returns the RGB image, binary field-of-view mask, and geometry for applying the same crop and padding to vessel masks or restoring heatmaps to native coordinates. The threshold-based field-of-view heuristic needs visual review on real images from each device. Use `prepare_input` to apply the selected YAML profile. Model profiles default to 224 for classification, 512 for segmentation, and 256 for GAN experiments. The default normalization is ImageNet for classification, [0, 1] for segmentation, and [-1, 1] for GAN inputs. CLAHE is opt-in.
