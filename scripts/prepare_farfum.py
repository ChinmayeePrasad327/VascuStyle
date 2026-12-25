"""FARFUM-RoP public metadata review or explicitly authorized local CSV ingestion."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from tempfile import NamedTemporaryFile
import json
from pathlib import Path
import re
from urllib.request import urlopen

import yaml

from vascustyle.data.audit import audit
from vascustyle.data.manifest import resolve_path

BASE = "https://api.figshare.com/v2/"
COLLECTION = "10.6084/m9.figshare.c.6721269.v2"
LABEL = "10.6084/m9.figshare.23609643.v10"
RAW = Path("data/raw/farfum_rop")


def metadata(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def check_rights(doi, record, fig):
    rights = record.get("rightsList", [])
    if record.get("doi") != doi or fig.get("doi") != doi or len(rights) != 1:
        raise ValueError("Unmatched or ambiguous DOI")
    right = rights[0]
    if right.get("rightsIdentifier", "").lower() != "cc-by-4.0" or right.get(
        "rightsUri", ""
    ).rstrip("/") not in {
        "https://creativecommons.org/licenses/by/4.0",
        "https://creativecommons.org/licenses/by/4.0/legalcode",
    }:
        raise ValueError("Missing CC BY 4.0")
    license_info = fig.get("license") or {}
    if (
        any(license_info.values())
        and license_info.get("url", "").rstrip("/") != "https://creativecommons.org/licenses/by/4.0"
    ):
        raise ValueError("Conflicting Figshare terms")
    if fig.get("is_embargoed") or fig.get("is_confidential"):
        raise ValueError("Restricted release")


def review_item(article):
    doi = article["doi"]
    match = re.fullmatch(r"10\.6084/m9\.figshare\.(\d+)\.v(\d+)", doi)
    if not match:
        raise ValueError("Versioned Figshare DOI required")
    item, version = match.groups()
    fig = metadata(f"{BASE}articles/{item}/versions/{version}")
    record = metadata("https://api.datacite.org/dois/" + doi)["data"]["attributes"]
    check_rights(doi, record, fig)
    (file,) = fig["files"]
    name = file["name"]
    if name != article["title"] or name != record["titles"][0]["title"]:
        raise ValueError("File metadata mismatch")
    if not (
        re.fullmatch(r"patient[0-9]{2}\.rar", name, re.I)
        or (name == "Dataset_Labels.xlsx" and doi == LABEL)
        or name == "Dataset_Details.xlsx"
    ):
        raise ValueError("Unexpected file")
    provenance = dict(
        doi=doi,
        rights=record["rightsList"],
        creators=record["creators"],
        file=file,
        figshare_license=fig.get("license"),
    )
    path = RAW / "release" / name
    receipt = path.with_suffix(".json")
    receipt.write_text(json.dumps(provenance, indent=2), encoding="utf8")


def review():
    collection = metadata(BASE + "collections/6721269")
    record = metadata("https://api.datacite.org/dois/" + COLLECTION)["data"]["attributes"]
    check_rights(COLLECTION, record, collection)
    items = metadata(BASE + "collections/6721269/articles?page_size=100")
    wanted = items
    if len(wanted) != 70 or len({a["title"].lower() for a in wanted}) != 70:
        raise ValueError("Unexpected membership")
    (RAW / "release").mkdir(parents=True, exist_ok=True)
    (RAW / "collection.json").write_text(
        json.dumps(
            dict(
                doi=COLLECTION,
                rights=record["rightsList"],
                creators=record["creators"],
                items=[i["doi"] for i in items],
            ),
            indent=2,
        ),
        encoding="utf8",
    )

    def attempt(article):
        try:
            review_item(article)
            return "metadata_match"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return type(exc).__name__ + (f" {exc.code}" if hasattr(exc, "code") else "")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = {}
        for status in pool.map(attempt, wanted):
            results[status] = results.get(status, 0) + 1
            if sum(results.values()) % 10 == 0:
                print(results, flush=True)
    print(results)
    if results.get("metadata_match") != 70:
        raise SystemExit("Incomplete release. No index published.")


def prepare(config, local):
    """Local data only. A custodial review file must accompany the normalized label export."""
    evidence = json.loads(local.read_text(encoding="utf8"))
    if (
        not all(
            evidence.get(k) is True
            for k in (
                "images_authorized",
                "labels_authorized",
                "pairing_verified",
                "patient_ids_verified",
            )
        )
        or not str(evidence.get("approval_reference") or "").strip()
    ):
        raise ValueError("Document item authorization and verify labels, pairing and infant IDs")
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    opts = cfg["datasets"]["farfum_rop"]
    root = (config.parent / cfg["data_root"]).resolve()
    out = (config.parent / opts["index"]).resolve()
    if not out.is_relative_to(root) or out.exists():
        raise ValueError("Use a new local index under the data root")
    labels = resolve_path(root, evidence["labels_csv"])
    image_dir = resolve_path(root, evidence["images"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        seen = set()
        grades = {"1": "Normal", "2": "Pre-Plus", "3": "Plus"}
        with (
            labels.open(encoding="utf-8-sig", newline="") as stream,
            stage.open("w", encoding="utf8", newline="") as output,
        ):
            src = csv.DictReader(stream, strict=True)
            if src.fieldnames != ["id", "image_name", "Label"]:
                raise ValueError("Use the reviewed id,image_name,Label export")
            writer = csv.writer(output)
            writer.writerow(["image_id", "patient_id", "image_path", "original_label"])
            for row in src:
                patient, name, grade = row["id"], row["image_name"], row["Label"]
                if (
                    None in row
                    or not re.fullmatch(r"Patient(0[1-9]|[1-5][0-9]|6[0-8])", patient or "", re.I)
                    or not re.fullmatch(r"[A-Za-z0-9_ .()-]+\.jpe?g", name or "", re.I)
                    or grade not in grades
                ):
                    raise ValueError("Invalid local patient, filename or collective label")
                img = resolve_path(image_dir, patient + "/" + name)
                if img in seen or not img.is_file() or img.parent != image_dir / patient:
                    raise ValueError("Duplicate or unpaired image")
                seen.add(img)
                writer.writerow(
                    [
                        patient.lower() + "-" + name,
                        patient.lower(),
                        img.relative_to(root).as_posix(),
                        grades[grade],
                    ]
                )
        records, report = audit(
            root, {"farfum_rop": (stage, opts["label_map"])}, cfg["near_duplicate_distance"]
        )
        if not records or report["errors"] or report["exact_duplicates"]:
            raise ValueError("Resolve audit errors or duplicates before publishing")
        stage.replace(out)
        print("Local index prepared. Run Phase 1 checks and review near duplicates.")
    finally:
        stage.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--metadata", action="store_true")
    mode.add_argument("--local", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    args = parser.parse_args()
    if args.metadata:
        review()
    else:
        prepare(args.config, args.local)
