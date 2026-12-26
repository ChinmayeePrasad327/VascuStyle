# Internal research in India

## Decision record

The investigator reports no existing ethics determination. The [ICMR national guidelines, section 4.8.3](https://www.icmr.gov.in/icmrobject/custom_data/pdf/resource-guidelines/ICMR_Ethical_Guidelines_2017.pdf#page=51) assign review categorization to the ethics committee (EC). Public de-identified material may qualify for exemption. The investigators should submit for a determination, particularly given the infant population. The [ICMR AI guidance, sections D and E](https://www.icmr.gov.in/icmrobject/uploads/Guidelines/1724842648_ethical_guidelines_application_artificial_intelligence_biomed_rsrch_2023.pdf#page=54) addresses scientific and ethics review and potential consent waivers. A waiver of fresh consent and exemption from review are different decisions. No full review outcome, requirement for fresh parental consent or institution-specific rule is assumed.

For FARFUM-RoP, [Akbari, Pourreza and Khalili Pour](https://doi.org/10.1038/s41597-024-03897-7) describe parental permission, anonymization and ethics arrangements for open publication. Use the [collection](https://doi.org/10.6084/m9.figshare.c.6721269.v2) and [item records](FARFUM.md) for data rights. The article's separate publication license concerns the article. The versioned registrations support reliance on [CC BY 4.0 §§2–4](https://creativecommons.org/licenses/by/4.0/legalcode.en) for copying, processing and adaptation of licensed material. No additional copyright letter is needed for those activities. Privacy and personality rights remain separate.

| Activity | Basis and remaining action |
| --- | --- |
| Public metadata and nonhuman engineering | Proceed locally. Keep the [phantom benchmark](PHANTOM.md) isolated. |
| Local academic training | CC BY permits licensed uses. Obtain the EC determination and follow institutional storage requirements before FARFUM acquisition or fitting human data. Confirm the release matches the cited versions, minimize metadata, check de-identification and verify infant linkage. Start ResNet-18 independently of vessel readiness. |
| Drive or Colab | Copyright does not prohibit cloud computation. Confirm whether the research determination and institutional arrangements cover the actual processor, account, location, transfers, access, deletion and backups. Until covered, keep human inputs, logs and checkpoints off Drive and Colab. Local use does not depend on cloud clearance. |
| Internal GAN generation | CC BY permits adaptation. Ensure the research scope includes generation, use training groups only, check memorization and require independent review of continuity, tortuosity, dilation and grade before admitting any output. Keep rejected and accepted derivatives private. No mandatory second application if already covered. |
| Publication or external release | Outside current scope. Before sharing check disclosure and memorization risk, applicable consent and institutional conditions. Preserve attribution, license links, source versions and modification notices when sharing licensed material. No publication clearance prerequisite for internal work. |

## Draft for the institutional scientific and ethics review route

Investigator and supervisor to complete affiliation, responsible staff, approved device, access list, retention period, deletion procedure and incident contact. Attach the protocol, versions and license records. This draft has not been submitted.

> We request a determination of the appropriate review category for retrospective secondary analysis of publicly released de-identified retinal images for research software validation. Please determine whether exemption applies, whether a consent waiver is needed and whether the proposed safeguards suffice. We propose local processing on an institution-approved encrypted device, restricted to named investigators. We will exclude unnecessary metadata, quarantine unexpected identifiers, prohibit re-identification and maintain patient-disjoint partitions. The initial scope is classification from FARFUM-RoP and segmentation where infant linkage and reference masks are verified. We also request a scope decision for private training-only GAN derivatives with independent review. No participant contact, clinical deployment, public case release or external cloud processing is planned in this local protocol.

Record the actual decision and conditions privately. In the importer, approval_reference may reference the covering determination and local use record. images_authorized and labels_authorized attest that the relevant versions and local conditions were checked. Do not set them from license metadata alone.

## Segmentation alternatives

[HVDROPDB v3](https://data.mendeley.com/datasets/xw5xc7xrmp/3) and its [data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10749257/) do not establish a verified infant crosswalk for the local BV pairs or a Neo binarization rule. [LGCF-Net](https://www.mdpi.com/2306-5354/13/11/1332) describes distinct infants in its Neo cohort. The report does not map those infants to these exact files or resolve RetCam overlap. A prediction threshold cannot define reference masks. The inventory contains 50 two-color RetCam and 50 multilevel Neo pairs. Leave all unassigned pending verified linkage and encoding.

[Kingston CHASE_DB1](https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/) lists CC BY 4.0, two expert annotations per image and bilateral images from 14 children. Verify exact fellow-eye pairing and the review scope before use. Preselect one observer for fitting and reserve the other for agreement analysis. This is a vessel transfer candidate only, with a different population from premature infants. Never train on RIDIRP.
