"""Decode source images, verify annotations and identify duplicate candidates."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .adapters import read_index
from .manifest import Record, resolve_path


def image_details(path: Path) -> tuple[int, int, str, int]:
    with Image.open(path, formats=["PNG", "JPEG", "TIFF", "BMP", "WEBP"]) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("multiple image frames")
        image = source.convert("RGB")
    width, height = image.size
    digest = sha256(f"{width}x{height}:".encode() + image.tobytes()).hexdigest()
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits((pixels[:, 1:] > pixels[:, :-1]).ravel())
    return width, height, digest, int.from_bytes(bits.tobytes(), "big")


def audit(root: Path, datasets: dict, near_distance: int) -> tuple[list[Record], dict]:
    records = []
    report = {
        "datasets": {},
        "errors": [],
        "exact_duplicates": [],
        "near_duplicates": [],
        "label_disagreements": [],
        "grader_disagreements": [],
        "leakage": [],
    }
    perceptual = {}
    exact = defaultdict(list)
    for name, (index, label_map) in datasets.items():
        counts = Counter()
        labels = Counter()
        patients = set()
        seen_ids = set()
        report["datasets"][name] = {
            "status": "missing_index",
            "counts": counts,
            "classes": labels,
            "patients": 0,
        }
        if not index.is_file():
            continue
        report["datasets"][name]["status"] = "audited"
        for line, row in read_index(index):
            counts["rows"] += 1
            patient = row.get("patient_id", "")
            label = row.get("original_label", "")
            mask = row.get("mask_path", "")
            for field in ("patient_id", "eye_id", "device_id", "mask_path", "original_label"):
                if not row.get(field):
                    counts[f"missing_{field}"] += 1
            try:
                if not row["image_id"] or row["image_id"] in seen_ids:
                    raise ValueError("missing or duplicated image ID")
                seen_ids.add(row["image_id"])
                if not row["image_path"]:
                    raise ValueError("missing image path")
                try:
                    width, height, digest, fingerprint = image_details(
                        resolve_path(root, row["image_path"])
                    )
                except (OSError, ValueError, Image.DecompressionBombError):
                    counts["unreadable_images"] += 1
                    raise
                if mask:
                    if resolve_path(root, mask) == resolve_path(root, row["image_path"]):
                        raise ValueError("paired mask must be a separate file")
                    try:
                        with Image.open(resolve_path(root, mask)) as paired:
                            paired.load()
                            if paired.size != (width, height):
                                raise ValueError("paired mask dimensions differ from source image")
                    except (OSError, ValueError, Image.DecompressionBombError):
                        counts["invalid_masks"] += 1
                        raise
                    counts["paired_masks"] += 1
                normalized = label_map.get(label)
                if name == "farfum_rop" and normalized is None:
                    raise ValueError(f"unmapped FARFUM-RoP consensus label: {label!r}")
                if normalized is not None:
                    labels[str(normalized)] += 1
                counts["usable_rows"] += 1
                if patient:
                    patients.add(patient)
                image_id = f"{name}:{row['image_id']}"
                record = Record(
                    image_id,
                    patient,
                    row.get("eye_id", ""),
                    name,
                    row.get("device_id", ""),
                    row["image_path"],
                    mask,
                    label,
                    normalized,
                    width,
                    height,
                    "",
                    digest,
                    "",
                    False,
                )
                grades = {value for key, value in row.items() if key.startswith("grade_") and value}
                if len(grades) > 1:
                    report["grader_disagreements"].append(
                        {
                            "image_id": image_id,
                            "grades": sorted(grades),
                        }
                    )
                records.append(record)
                perceptual[image_id] = fingerprint
                exact[digest].append(record)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                report["errors"].append({"dataset": name, "line": line, "reason": str(exc)})
        report["datasets"][name]["patients"] = len(patients)

    # Compare each distinct decoded image once, then expand only relevant duplicate pairs.
    representatives = [group[0] for group in exact.values()]
    for group in exact.values():
        if len(group) > 1:
            ids = [record.image_id for record in group]
            report["exact_duplicates"].append(ids)
            labels = {record.normalized_label for record in group} - {None}
            if len(labels) > 1:
                report["label_disagreements"].append(ids)
    for i, left in enumerate(representatives):
        for j in range(i + 1, len(representatives)):
            right = representatives[j]
            distance = (perceptual[left.image_id] ^ perceptual[right.image_id]).bit_count()
            if distance <= near_distance:
                report["near_duplicates"].append(
                    {
                        "left": [r.image_id for r in exact[left.image_hash]],
                        "right": [r.image_id for r in exact[right.image_hash]],
                        "distance": distance,
                    }
                )
    return records, report
