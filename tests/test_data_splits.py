import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from vascustyle.data.cli import main
from vascustyle.data.manifest import Record
from vascustyle.data.split import split_records

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@pytest.fixture
def dataset(tmp_path):
    config = {
        "data_root": ".",
        "seed": 42,
        "ratios": RATIOS,
        "near_duplicate_distance": 3,
        "datasets": {
            "farfum_rop": {
                "index": "farfum.csv",
                "label_map": {"Normal": 0, "Pre-Plus": 1, "Plus": 2},
            },
            "hvdropdb": {"index": "hv.csv", "label_map": {}},
            "ridirp": {"index": "ridirp.csv", "label_map": {}},
        },
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    rng = np.random.default_rng(42)
    rows = []
    for patient in range(20):
        for eye in ("left", "right"):
            filename = f"{patient}-{eye}.png"
            Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(
                tmp_path / filename
            )
            rows.append(
                [filename, str(patient), filename, ("Normal", "Pre-Plus", "Plus")[patient % 3]]
            )
    _index(tmp_path / "farfum.csv", rows)
    return tmp_path


def _index(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "patient_id", "image_path", "original_label", "mask_path"])
        writer.writerows([*row, ""] if len(row) == 4 else row for row in rows)


def _run(root: Path, operation="prepare"):
    code = main(
        [
            operation,
            "--config",
            str(root / "config.yaml"),
            "--report",
            str(root / "report.json"),
            "--manifest",
            str(root / "manifest.csv"),
        ]
    )
    return code, json.loads((root / "report.json").read_text())


def test_patient_groups_and_repeatability(dataset):
    code, report = _run(dataset)
    assert code == 0
    assert report["split_counts"]["farfum_rop"] == {"train": 28, "val": 6, "test": 6}
    assert report["datasets"]["hvdropdb"]["status"] == "missing_index"
    manifest = dataset / "manifest.csv"
    previous = manifest.read_bytes()
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["normalized_label"] for row in rows} == {"0", "1", "2"}
    for patient in range(20):
        assert len({r["split"] for r in rows if r["patient_id"] == str(patient)}) == 1
    assert _run(dataset)[0] == 0
    assert manifest.read_bytes() == previous


def test_exact_leakage_and_ridirp_binary_labels(dataset):
    _index(dataset / "ridirp.csv", [["other", "ext", "0-left.png", "Disease"]])
    code, report = _run(dataset)
    assert code == 1
    assert report["datasets"]["ridirp"]["classes"] == {}
    assert report["leakage"][0]["kind"] == "exact"
    assert not (dataset / "manifest.csv").exists()


def test_missing_patient_and_verified_mask(dataset):
    Image.new("1", (32, 32)).save(dataset / "mask.png")
    _index(dataset / "hv.csv", [["hv", "", "0-left.png", "", "mask.png"]])
    code, report = _run(dataset)
    assert code == 0
    assert report["split_counts"]["hvdropdb"] == {"unassigned": 1}
    assert report["datasets"]["hvdropdb"]["counts"]["paired_masks"] == 1
    Image.new("1", (64, 32)).save(dataset / "mask.png")
    code, report = _run(dataset, "audit")
    assert code == 1
    assert report["datasets"]["hvdropdb"]["counts"]["invalid_masks"] == 1


def test_corrupt_image_and_unknown_label(dataset):
    (dataset / "corrupt.png").write_bytes(b"invalid")
    _index(
        dataset / "farfum.csv",
        [
            ["bad", "p0", "corrupt.png", "Normal"],
            ["unknown", "p1", "0-left.png", "Binary"],
        ],
    )
    code, report = _run(dataset)
    assert code == 1
    assert len(report["errors"]) == 2
    assert report["datasets"]["farfum_rop"]["counts"]["unreadable_images"] == 1


def test_augmented_images_require_train_parent():
    original = Record(
        "example",
        "p",
        "",
        "farfum_rop",
        "",
        "image.png",
        "",
        "Normal",
        0,
        32,
        32,
        "",
        "",
        "",
        False,
    )
    augmented = replace(
        original, image_id="augmented", split="test", is_augmented=True, parent_image_id="example"
    )
    split_records([original, augmented], RATIOS, 42)
    assert original.split == augmented.split == "train"
    with pytest.raises(ValueError, match="matching training parent"):
        split_records([replace(original, dataset_name="ridirp"), augmented], RATIOS, 42)


def test_near_duplicate_across_partitions_is_reported(dataset):
    source_path = dataset / "0-left.png"
    with Image.open(source_path) as source:
        pixels = np.asarray(source).copy()
    pixels[0, 0, 0] ^= 1
    Image.fromarray(pixels).save(dataset / "near.png")
    _index(dataset / "ridirp.csv", [["near", "ext", "near.png", ""]])
    code, report = _run(dataset)
    assert code == 0
    assert report["exact_duplicates"] == []
    assert any(item["kind"] == "near_candidate" for item in report["leakage"])
    assert report["split_patients"]["farfum_rop"] == {"train": 14, "val": 3, "test": 3}
