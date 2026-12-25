"""Generated mock releases only. No real study files are read."""

import csv
import json
from zipfile import ZipFile

import pytest
from PIL import Image

from scripts import convert_hv_binary as cv
from scripts import prepare_hv as hv


def fixture(root, monkeypatch, extra=None):
    base = root / "raw/hvdropdb"
    folder = base / "v3-bv"
    folder.mkdir(parents=True)
    archive = base / f"{hv.NAME}.zip"
    key = "RetCam-2"
    source = dict(image_id=key, patient_id="", device_id="RetCam")
    metadata = dict(image_id=key, strict_black_white=True)
    row = dict(
        image_id=key,
        patient_id="p-fixture",
        reviewer="reviewer-A",
        linkage_reference="fixture",
        patient_verified="true",
        pair_verified="true",
        white_vessel_verified="true",
    )
    with ZipFile(archive, "w") as z:
        for kind in ("image", "mask"):
            path = folder / f"{key}-{kind}.png"
            pic = Image.new("RGB", (4, 3))
            pic.putpixel((1, 1), (255, 255, 255))
            if kind == "mask" and extra:
                pic.putpixel((0, 0), extra)
            pic.save(path)
            z.write(path, f"{hv.NAME}/HVDROPDB-BV/RetCam_Vessels_{kind}s/2.png")
            source[kind + "_path"] = path.relative_to(root).as_posix()
            row[kind + "_sha256"] = cv._digest(path)
            metadata[kind + "_mode"] = "RGB"
            metadata[kind + "_size"] = "4x3"
    hv._save_csv(base / "index.csv", [source])
    hv._save_csv(base / "inventory.csv", [metadata])
    row["inventory_sha256"] = cv._digest(base / "inventory.csv")
    monkeypatch.setattr(hv, "SHA256", cv._digest(archive))
    return row


def test_separate_verified_index(tmp_path, monkeypatch):
    row = fixture(tmp_path, monkeypatch)
    link = tmp_path / "review.csv"
    hv._save_csv(link, [row])
    index = cv.convert(tmp_path, link)
    with index.open() as f:
        (result,) = csv.DictReader(f)
    assert result["patient_id"] == row["patient_id"]
    with Image.open(tmp_path / result["mask_path"]) as mask:
        assert mask.mode == "L" and mask.getpixel((1, 1)) == 255
    assert json.loads((index.parent / "provenance.json").read_text())[
        "linkage_sha256"
    ] == cv._digest(link)
    assert cv._digest(tmp_path / "raw/hvdropdb/v3-bv/RetCam-2-mask.png") == row["mask_sha256"]
    with pytest.raises(FileExistsError):
        cv.convert(tmp_path, link)


@pytest.mark.parametrize(
    "field,value",
    [
        ("image_id", "Neo-8"),
        ("patient_id", ""),
        ("patient_id", "RetCam-2"),
        ("reviewer", " "),
        ("linkage_reference", ""),
        ("patient_verified", "false"),
        ("pair_verified", "false"),
        ("white_vessel_verified", "false"),
        ("inventory_sha256", "bad"),
        ("image_sha256", "bad"),
        ("mask_sha256", "bad"),
    ],
)
def test_reject_unverified(tmp_path, monkeypatch, field, value):
    row = fixture(tmp_path, monkeypatch)
    row[field] = value
    link = tmp_path / "review.csv"
    hv._save_csv(link, [row])
    with pytest.raises(ValueError):
        cv.convert(tmp_path, link)
    assert not (tmp_path / "reviewed/hvdropdb").exists()


@pytest.mark.parametrize("color", [(1, 1, 1), (255, 0, 0)])
def test_ambiguous_pixels_and_duplicates(tmp_path, monkeypatch, color):
    row = fixture(tmp_path, monkeypatch, color)
    link = tmp_path / "review.csv"
    hv._save_csv(link, [row])
    with pytest.raises(ValueError, match="black and white"):
        cv.convert(tmp_path, link)
    assert not (tmp_path / "reviewed/hvdropdb").exists()
    duplicate = tmp_path / "duplicate.csv"
    hv._save_csv(duplicate, [row, row])
    with pytest.raises(ValueError, match="duplicated"):
        cv.convert(tmp_path, duplicate)
