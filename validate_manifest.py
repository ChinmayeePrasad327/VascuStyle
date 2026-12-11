"""Check that an image manifest keeps each patient in a single split."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

REQUIRED_COLUMNS = ("patient_id", "image_path", "split")
SPLITS = ("train", "val", "test")


def validate(manifest: Path) -> Counter:
    counts = Counter()
    patient_splits = {}
    seen_images = set()
    root = manifest.resolve().parent

    with manifest.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        columns = rows.fieldnames or []
        if len(columns) != len(set(columns)) or not set(REQUIRED_COLUMNS) <= set(columns):
            raise ValueError("Expected unique columns including " + ", ".join(REQUIRED_COLUMNS))

        for row in rows:
            line = rows.line_num
            if None in row or None in row.values():
                raise ValueError(f"Line {line}: column count differs from header")
            patient, filename, split = (row[key].strip() for key in REQUIRED_COLUMNS)
            if not patient or not filename or split not in SPLITS:
                raise ValueError(f"Line {line}: expected a patient ID, path, and train/val/test split")

            path = Path(filename)
            image = (root / path).resolve()
            if path.is_absolute() or not image.is_relative_to(root) or not image.is_file():
                raise ValueError(f"Line {line}: expected an existing file under the manifest directory")
            if image in seen_images:
                raise ValueError(f"Line {line}: duplicate image path")
            seen_images.add(image)

            previous_split = patient_splits.setdefault(patient, split)
            if previous_split != split:
                raise ValueError(f"Line {line}: patient appears in both {previous_split} and {split}")
            counts[split] += 1

    if not counts:
        raise ValueError("The manifest contains no images")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()

    try:
        counts = validate(args.manifest)
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        print(f"Invalid manifest: {error}", file=sys.stderr)
        return 1

    print("Valid manifest (" + ", ".join(f"{split}={counts[split]}" for split in SPLITS) + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
