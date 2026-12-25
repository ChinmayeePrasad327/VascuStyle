"""Publish only reviewed, patient-linked binary BV pairs without changing the V3 inventory."""

import argparse
import csv
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from vascustyle.data.manifest import resolve_path

LINKAGE = (
    "image_id",
    "patient_id",
    "reviewer",
    "linkage_reference",
    "patient_verified",
    "pair_verified",
    "white_vessel_verified",
    "inventory_sha256",
    "image_sha256",
    "mask_sha256",
)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(path, fields=()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not {"image_id", *fields} <= set(header):
            raise ValueError("Missing or duplicated CSV columns")
        result = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Malformed CSV row")
            key = row["image_id"]
            if key in result or not re.fullmatch(r"(Neo|RetCam)-([1-9]|[1-4][0-9]|50)", key):
                raise ValueError("Invalid or duplicated image_id")
            result[key] = row
        if not result:
            raise ValueError("Empty CSV")
        return result


def _verified(row, inventory_hash):
    for field in ("patient_id", "reviewer", "linkage_reference"):
        value = row[field]
        if value.strip() != value or value.casefold() in {
            "",
            "unknown",
            "na",
            "n/a",
            "none",
            "null",
            "pending",
        }:
            raise ValueError(f"Missing or invalid {field}")
    if row["patient_id"].casefold() == row["image_id"].casefold():
        raise ValueError("Image ID cannot serve as patient_id")
    if any(
        row[field].casefold() != "true"
        for field in ("patient_verified", "pair_verified", "white_vessel_verified")
    ):
        raise ValueError("Missing explicit review")
    if row["inventory_sha256"] != inventory_hash:
        raise ValueError("Stale inventory review")


def _pair(root, archive, name, row, source, info, dest):
    key = row["image_id"]
    device, number = key.split("-")
    if source["device_id"] != device or source["patient_id"]:
        raise ValueError("Expected the original unlinked index")
    if info["strict_black_white"] != "True":
        raise ValueError("Inventory does not certify two colors")
    for kind in ("image", "mask"):
        path = f"raw/hvdropdb/v3-bv/{key}-{kind}.png"
        if source[kind + "_path"] != path:
            raise ValueError("Unexpected source path")
        member = f"{name}/HVDROPDB-BV/{device}_Vessels_{kind}s/{number}.png"
        raw = archive.read(member)
        sha = hashlib.sha256(raw).hexdigest()
        if not sha == row[kind + "_sha256"] == _digest(resolve_path(root, path)):
            raise ValueError("Original, review and archive hashes must agree")
        with Image.open(BytesIO(raw), formats=["PNG"]) as im:
            im.load()
            if (
                im.n_frames != 1
                or im.mode != info[kind + "_mode"]
                or info[kind + "_size"] != f"{im.width}x{im.height}"
            ):
                raise ValueError("Inventory mode or geometry mismatch")
            if kind == "image":
                size = im.size
                continue
            if im.size != size or im.mode != "RGB" or "transparency" in im.info:
                raise ValueError("Expected aligned RGB mask without transparency")
            colors = im.getcolors(2)
            if not colors or {rgb for _, rgb in colors} != {(0, 0, 0), (255, 255, 255)}:
                raise ValueError("Expected exactly black and white triplicated channels")
            # Selecting one identical channel entails no threshold or resampling.
            output = dest / f"{key}.png"
            channel = im.getchannel(0)
            channel.info.clear()
            channel.save(output)
            with Image.open(output) as saved:
                if saved.mode != "L" or saved.convert("RGB").tobytes() != im.tobytes():
                    raise ValueError("Lossless round-trip failed")
    return dict(source, patient_id=row["patient_id"], mask_path=f"reviewed/hvdropdb/{output.name}")


def convert(root, linkage):
    # Both script execution and import from the repository's test suite.
    if __package__:
        from .prepare_hv import NAME, SHA256
    else:
        from prepare_hv import NAME, SHA256
    root = root.resolve()
    base = resolve_path(root, "raw/hvdropdb")
    parent = resolve_path(root, "reviewed")
    target = parent / "hvdropdb"
    if target.exists() or target.is_symlink():
        raise FileExistsError("Refusing to replace a reviewed export")
    original = _rows(base / "index.csv", ("device_id", "patient_id", "image_path", "mask_path"))
    inventory = _rows(
        base / "inventory.csv",
        ("strict_black_white", "image_mode", "image_size", "mask_mode", "mask_size"),
    )
    inventory_hash = _digest(base / "inventory.csv")
    linkage_hash = _digest(linkage)
    selected = _rows(linkage, LINKAGE)
    if original.keys() != inventory.keys() or not selected.keys() <= original.keys():
        raise ValueError("Unknown image or inconsistent inventory")
    archive = base / f"{NAME}.zip"
    if _digest(archive) != SHA256:
        raise ValueError("Unverified HVDROPDB archive")
    parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=parent) as temp, ZipFile(archive) as z:
        stage = Path(temp) / "hvdropdb"
        stage.mkdir()
        rows = []
        for key, row in sorted(selected.items()):
            _verified(row, inventory_hash)
            rows.append(_pair(root, z, NAME, row, original[key], inventory[key], stage))
        if _digest(linkage) != linkage_hash or _digest(base / "inventory.csv") != inventory_hash:
            raise ValueError("Source review changed during conversion")
        with (stage / "index.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["image_id", "device_id", "patient_id", "image_path", "mask_path"],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
        receipt = dict(
            source_sha256=SHA256,
            inventory_sha256=inventory_hash,
            linkage_sha256=linkage_hash,
            index_sha256=_digest(stage / "index.csv"),
            selected=len(rows),
            excluded=len(original) - len(rows),
        )
        (stage / "provenance.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
        stage.rename(target)
    return target / "index.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--linkage", type=Path, required=True)
    args = parser.parse_args()
    convert(args.root, args.linkage)
    print("Published reviewed BV subset. Phase 1 preparation and study review still required.")
