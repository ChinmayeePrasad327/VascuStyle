"""Translate verified dataset metadata through a common source-index interface."""

import csv
from collections.abc import Iterator
from pathlib import Path

DATASETS = {"farfum_rop", "hvdropdb", "ridirp"}
REQUIRED_COLUMNS = {"image_id", "image_path"}


def read_index(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not REQUIRED_COLUMNS <= set(fields):
            raise ValueError(f"{path}: expected unique headers including image_id and image_path")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: incorrect number of columns")
            yield reader.line_num, {key: value.strip() for key, value in row.items()}
