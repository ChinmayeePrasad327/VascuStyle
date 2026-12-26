# FARFUM-RoP access record and later local ingestion

**D0 · Local acquisition awaits an ethics determination.** The registered CC BY 4.0 terms cover licensed copying and adaptation. No further copyright request is required. See [scope and local review](INDIA_RESEARCH.md) for the importer attestations. The script has no download or archive extraction mode. No real FARFUM samples have been indexed, trained on or evaluated here.

## Evidence inspected

The [publication, Data Records](https://www.nature.com/articles/s41597-024-03897-7) describes de-identified per-infant archives and a collective label field. The [collection](https://doi.org/10.6084/m9.figshare.c.6721269.v2) describes consent and research access. The publication and the dataset are separate works. Public cataloguing and discussion of consent do not establish the scope of this project's permission.

The [collection DOI registration](https://api.datacite.org/dois/10.6084/m9.figshare.c.6721269.v2) and individually versioned DataCite registrations for 68 archives, [the label workbook v10](https://api.datacite.org/dois/10.6084/m9.figshare.23609643.v10) and [the details workbook v6](https://api.datacite.org/dois/10.6084/m9.figshare.23609646.v6) list CC BY 4.0. These are counts of metadata records, not observed images, patients or grade distributions. The Figshare version records returned blank license fields, for example [labels](https://api.figshare.com/v2/articles/23609643/versions/10). A blank field grants no permission. Review the [license terms](https://creativecommons.org/licenses/by/4.0/legalcode) and confirm applicable privacy, institutional and intended-use permissions with the responsible custodian. Record attribution, exact DOI versions, permitted activities and any restrictions separately for model training, derivative generation and publication.

Run `python scripts/prepare_farfum.py --metadata` to repeat the public DOI and Figshare checks. The command reads metadata only and stores version receipts in ignored `data/raw/farfum_rop/`. Failed or incomplete metadata checks cannot authorize local ingestion. A matching rights entry is evidence only.

## Local data after independent clearance

1. Use an authorized, safely unpacked local release. Under the configured data root provide reviewed JPEGs in `images/PatientNN/` folders and a UTF-8 CSV with exactly `id,image_name,Label` from the collective field. Keep one row per authorized image. Verify the export, official infant IDs, paths and pairing independently. Do not use individual status, diagnosis or stage fields in place of Label. Exclude demographics.
2. Store a local review file under ignored data. The following template is intentionally blocked. Paths are relative to the configured data root. Record the actual reference and attest only reviewed conditions.

```json
{
  "images": "raw/farfum_rop/images",
  "labels_csv": "raw/farfum_rop/collective.csv",
  "approval_reference": "",
  "images_authorized": false,
  "labels_authorized": false,
  "pairing_verified": false,
  "patient_ids_verified": false
}
```

3. Run `python scripts/prepare_farfum.py --local data/farfum_review.json --config configs/data.yaml`. The converter maps collective values 1, 2 and 3 to Normal, Pre-Plus and Plus. It requires the documented infant naming pattern and safe basenames, decodes images with Phase 1 and refuses to replace an existing index. The review file records human attestation and cannot authenticate a legal document.
4. Repeat the Phase 1 audit and preparation commands. Review duplicates, partitions, exclusions and class support. Local indexing gives no clearance for GAN use or release. The local adapter has only synthetic test coverage until a verified release is available.
