"""Shared manifest schema and portable paths."""

import csv
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass
class Record:
    image_id: str
    patient_id: str
    eye_id: str
    dataset_name: str
    device_id: str
    image_path: str
    mask_path: str
    original_label: str
    normalized_label: int | None
    image_width: int
    image_height: int
    split: str
    image_hash: str
    parent_image_id: str
    is_augmented: bool


def resolve_path(root: Path, value: str) -> Path:
    relative = Path(value)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path must be relative to data_root: {value}")
    return path


def write_artifact(path: Path, value: list[Record] | dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with staging.open("w", encoding="utf-8", newline="") as stream:
            if isinstance(value, dict):
                json.dump(value, stream, indent=2, sort_keys=True)
                stream.write("\n")
            else:
                writer = csv.DictWriter(stream, [field.name for field in fields(Record)])
                writer.writeheader()
                writer.writerows(asdict(record) for record in value)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
