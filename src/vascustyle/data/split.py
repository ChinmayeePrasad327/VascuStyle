"""Deterministic patient grouping with approximate class stratification."""

from collections import Counter, defaultdict
from math import floor, isclose
from random import Random

from .manifest import Record

SPLITS = ("train", "val", "test")


def _assign_patients(groups: dict, ratios: dict, seed: int) -> dict:
    rng = Random(seed)
    patients = sorted(groups)
    rng.shuffle(patients)
    targets = {split: len(patients) * ratios[split] for split in SPLITS}
    capacity = {split: floor(targets[split]) for split in SPLITS}
    for split in sorted(SPLITS, key=lambda s: targets[s] - capacity[s], reverse=True)[
        : len(patients) - sum(capacity.values())
    ]:
        capacity[split] += 1
    classes = {
        patient: Counter(record.normalized_label for record in rows)
        for patient, rows in groups.items()
    }
    totals = sum(classes.values(), Counter())
    patients.sort(
        key=lambda p: sum(classes[p][label] / totals[label] for label in classes[p]), reverse=True
    )
    assigned = {split: Counter() for split in SPLITS}
    assignment = {}
    for patient in patients:

        def cost(split: str) -> float:
            return sum(
                count
                * (2 * (assigned[split][label] - ratios[split] * totals[label]) + count)
                / totals[label]
                for label, count in classes[patient].items()
            )

        chosen = min((split for split in SPLITS if capacity[split]), key=cost)
        capacity[chosen] -= 1
        assigned[chosen].update(classes[patient])
        assignment[patient] = chosen
    return assignment


def split_records(records: list[Record], ratios: dict, seed: int) -> None:
    if (
        set(ratios) != set(SPLITS)
        or any(not 0 < value < 1 for value in ratios.values())
        or not isclose(sum(ratios.values()), 1)
    ):
        raise ValueError("train, val and test ratios must be positive and sum to one")
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        if row.is_augmented:
            continue
        row.split = ""
        if row.dataset_name == "ridirp":
            row.split = "external"
        elif row.patient_id:
            groups[row.dataset_name][row.patient_id].append(row)
    for dataset_groups in groups.values():
        assignment = _assign_patients(dataset_groups, ratios, seed)
        for patient, rows in dataset_groups.items():
            for row in rows:
                row.split = assignment[patient]

    originals = {row.image_id: row for row in records if not row.is_augmented}
    for row in records:
        if row.is_augmented:
            parent = originals.get(row.parent_image_id)
            if (
                parent is None
                or parent.split != "train"
                or (row.dataset_name, row.patient_id) != (parent.dataset_name, parent.patient_id)
            ):
                raise ValueError(
                    f"{row.image_id}: augmentation requires a matching training parent"
                )
            row.split = "train"


def check_leakage(records: list[Record], report: dict) -> None:
    by_id = {row.image_id: row for row in records}
    for ids in report["exact_duplicates"]:
        splits = {by_id[image_id].split for image_id in ids} - {""}
        if len(splits) > 1:
            report["leakage"].append({"kind": "exact", "images": ids, "splits": sorted(splits)})
    for pair in report["near_duplicates"]:
        left = {by_id[image_id].split for image_id in pair["left"]} - {""}
        right = {by_id[image_id].split for image_id in pair["right"]} - {""}
        if any(a != b for a in left for b in right):
            report["leakage"].append({"kind": "near_candidate", **pair})
    counts = defaultdict(Counter)
    classes = defaultdict(lambda: defaultdict(Counter))
    patients = defaultdict(lambda: defaultdict(set))
    for row in records:
        split = row.split or "unassigned"
        counts[row.dataset_name][split] += 1
        if row.normalized_label is not None:
            classes[row.dataset_name][split][str(row.normalized_label)] += 1
        if row.patient_id:
            patients[row.dataset_name][split].add(row.patient_id)
    report["split_counts"] = dict(counts)
    report["split_classes"] = dict(classes)
    report["split_patients"] = {
        dataset: {split: len(ids) for split, ids in groups.items()}
        for dataset, groups in patients.items()
    }
