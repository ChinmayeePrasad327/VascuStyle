"""Offline release and synthetic local-only ingestion tests."""

import csv
import json
from pathlib import Path
from runpy import run_path

import pytest
import yaml
from PIL import Image

module = run_path(str(Path(__file__).resolve().parents[1] / "scripts/prepare_farfum.py"))


def test_metadata_never_grants_access():
    fn = module["check_rights"]
    fig = {"doi": "test", "license": {"value": None}}
    record = {"doi": "test", "rightsList": []}
    with pytest.raises(ValueError):
        fn("test", record, fig)
    record["rightsList"] = [
        {
            "rightsIdentifier": "CC-BY-4.0",
            "rightsUri": "https://creativecommons.org/licenses/by/4.0/",
        }
    ]
    assert fn("test", record, fig) is None
    with pytest.raises(ValueError):
        fn("test", record, dict(fig, is_embargoed=True))


def test_guarded_ingestion(tmp_path):
    config = tmp_path / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data_root": ".",
                "near_duplicate_distance": 3,
                "datasets": {
                    "farfum_rop": {
                        "index": "index.csv",
                        "label_map": {"Normal": 0, "Pre-Plus": 1, "Plus": 2},
                    }
                },
            }
        )
    )
    approval = tmp_path / "approval.json"
    approval.write_text("{}")
    prepare = module["prepare"]
    with pytest.raises(ValueError):
        prepare(config, approval)
    approval.write_text(
        json.dumps(
            dict(
                images_authorized=True,
                labels_authorized=True,
                pairing_verified=True,
                patient_ids_verified=True,
                approval_reference="fixture",
                images="images",
                labels_csv="labels.csv",
            )
        )
    )
    labels = tmp_path / "labels.csv"
    labels.write_text("id,image_name,Label\nPatient01,../photo.jpg,1\n")
    with pytest.raises(ValueError):
        prepare(config, approval)
    patient = tmp_path / "images" / "Patient01"
    patient.mkdir(parents=True)
    Image.new("RGB", (8, 8), "blue").save(patient / "photo.jpg")
    labels.write_text("id,image_name,Label\nPatient01,photo.jpg,2\n")
    prepare(config, approval)
    with (tmp_path / "index.csv").open() as source:
        (row,) = csv.DictReader(source)
    assert row["patient_id"] == "patient01"
    assert row["original_label"] == "Pre-Plus"
    with pytest.raises(ValueError):
        prepare(config, approval)
