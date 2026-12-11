"""Dataset audit and manifest command-line workflow."""

import argparse
import csv
import sys
from pathlib import Path

import yaml

from .adapters import DATASETS
from .audit import audit
from .manifest import write_artifact
from .split import check_leakage, split_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("audit", "prepare"))
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--report", type=Path, default=Path("data/manifests/audit.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/manifest.csv"))
    args = parser.parse_args(argv)
    try:
        if len({args.config.resolve(), args.report.resolve(), args.manifest.resolve()}) != 3:
            raise ValueError("Config, report and manifest paths must be distinct")
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        base = args.config.resolve().parent
        root = (base / config["data_root"]).resolve()
        datasets = {}
        for name, options in config["datasets"].items():
            labels = options["label_map"]
            if name not in DATASETS or any(
                type(value) is not int or value not in (0, 1, 2) for value in labels.values()
            ):
                raise ValueError(f"Invalid dataset or class mapping: {name}")
            index = (base / options["index"]).resolve()
            if args.report.resolve() == index or args.manifest.resolve() == index:
                raise ValueError("Output paths must differ from source index paths")
            datasets[name] = (index, labels)
        distance = config["near_duplicate_distance"]
        if type(distance) is not int or not 0 <= distance <= 64:
            raise ValueError("near_duplicate_distance must be an integer in [0, 64]")
        records, report = audit(root, datasets, distance)
        if args.operation == "prepare":
            split_records(records, config["ratios"], config["seed"])
            check_leakage(records, report)
        write_artifact(args.report, report)
        print(f"Audit report written to {args.report}")
        if report["errors"]:
            raise ValueError("Resolve invalid input rows listed in the audit report")
        if not records:
            raise ValueError("No usable dataset rows. Supply verified source indices.")
        if args.operation == "prepare":
            if any(item["kind"] == "exact" for item in report["leakage"]):
                raise ValueError(
                    "Resolve exact duplicates across partitions before publishing a split"
                )
            if not any(record.split for record in records):
                raise ValueError("No records could be assigned to a partition")
            write_artifact(args.manifest, records)
            print(f"Manifest written to {args.manifest}")
        return 0
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        csv.Error,
        yaml.YAMLError,
    ) as error:
        print(f"Dataset command failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
