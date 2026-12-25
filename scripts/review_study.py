"""Create an unsigned review template only after successful Phase 1 preparation."""

import argparse
import csv
import json
from pathlib import Path
import yaml
from vascustyle.data.cli import main as prepare
from vascustyle.data.manifest import resolve_path
from vascustyle.study import digest


def create_review(cfg):
    path = Path(cfg["approval"])
    if path.exists():
        raise FileExistsError("Archive the previous signed review before re-preparing")
    data = Path(cfg["data_config"])
    raw = yaml.safe_load(data.read_text(encoding="utf8"))
    root = (data.parent / raw["data_root"]).resolve()
    args = [
        "prepare",
        "--config",
        str(data),
        "--report",
        cfg["report"],
        "--manifest",
        cfg["manifest"],
    ]
    if prepare(args):
        raise ValueError("Phase 1 did not publish an eligible manifest")
    with open(cfg["manifest"], encoding="utf8", newline="") as f:
        masks = {
            r["image_id"]: digest(resolve_path(root, r["mask_path"]))
            for r in csv.DictReader(f)
            if r["mask_path"]
        }
    receipt = {k: digest(cfg[k]) for k in ("manifest", "report", "data_config")}
    receipt.update(
        masks=masks,
        authorized=False,
        cohorts_distinct=False,
        duplicates_resolved=False,
        pairings_verified=False,
        labels_verified=False,
        cloud_authorized=False,
    )
    receipt.update(
        style_pairs_reviewed=False, gan_derivatives_authorized=False, transfer_reviewed=False
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(receipt, f, indent=2)
    print("Unsigned review created. Inspect the data before attesting any field.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    config = yaml.safe_load(Path(parser.parse_args().config).read_text(encoding="utf8"))
    create_review(config)
