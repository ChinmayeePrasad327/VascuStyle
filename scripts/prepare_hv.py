"""Inventory the official HVDROPDB V3 blood-vessel subset, without assigning patients."""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from vascustyle.data.audit import audit
from vascustyle.data.manifest import write_artifact
from vascustyle.data.split import check_leakage

NAME = "HVDROPDB_RetCam_Neo_Segmentation"
SHA256 = "0a3aa96bbe489fc2f9103bac80fdb3eddc4fc91533e87555446970e9d021c1d2"


def _save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _collect(archive, folder):
    """Read only fixed V3 members. Neither archive paths nor file names drive output paths."""
    prefix = f"{NAME}/HVDROPDB-BV/"
    members = [n for n in archive.namelist() if n.startswith(prefix) and not n.endswith("/")]
    if len(members) != 200 or len(set(members)) != len(members):
        raise ValueError("Unexpected or duplicated BV members")
    rows, inventory = [], []
    for device in ("Neo", "RetCam"):
        for number in range(1, 51):
            key = f"{device}-{number}"
            row = {"image_id": key, "device_id": device, "patient_id": ""}
            meta = {"image_id": key}
            for kind in ("image", "mask"):
                member = f"{prefix}{device}_Vessels_{kind}s/{number}.png"
                if member not in members:
                    raise ValueError(f"Missing BV member {member}")
                dest = folder / f"{key}-{kind}.png"
                dest.write_bytes(archive.read(member))
                row[f"{kind}_path"] = f"raw/hvdropdb/v3-bv/{dest.name}"
                with Image.open(dest, formats=["PNG"]) as img:
                    meta[f"{kind}_mode"] = img.mode
                    meta[f"{kind}_size"] = f"{img.width}x{img.height}"
                    if kind == "mask":
                        colors = img.convert("RGB").getcolors(2)
                        meta["strict_black_white"] = bool(
                            colors and {rgb for _, rgb in colors} == {(0, 0, 0), (255, 255, 255)}
                        )
            rows.append(row)
            inventory.append(meta)
    return rows, inventory


def prepare(root):
    base = root / "raw/hvdropdb"
    with (base / f"{NAME}.zip").open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("Unverified HVDROPDB segmentation ZIP")
        for name in ("index.csv", "inventory.csv", "v3-bv", "audit.json"):
            if (base / name).exists():
                raise FileExistsError(f"Refusing to overwrite {base / name}")
        with TemporaryDirectory(dir=base) as temp, ZipFile(source) as archive:
            stage = Path(temp)
            folder = stage / "raw/hvdropdb/v3-bv"
            folder.mkdir(parents=True)
            rows, inventory = _collect(archive, folder)
            _save_csv(stage / "index.csv", rows)
            _save_csv(stage / "inventory.csv", inventory)
            records, report = audit(stage, {"hvdropdb": (stage / "index.csv", {})}, 3)
            check_leakage(records, report)
            report["source_sha256"] = SHA256
            report["non_binary_or_constant"] = sum(not x["strict_black_white"] for x in inventory)
            write_artifact(base / "audit.json", report)
            if report["errors"]:
                raise ValueError("Audit failed. Inspect audit.json before publishing.")
            folder.rename(base / "v3-bv")
            for name in ("inventory.csv", "index.csv"):
                (stage / name).rename(base / name)
            print(report["datasets"]["hvdropdb"])
            print("Infant linkage unavailable. All records remain unassigned.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    prepare(parser.parse_args().root.resolve())
