"""Paired infant bootstrap on two locked classification evaluations."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from vascustyle.study import RGB, read_study, preparation_stamp


def paired_delta(rows, left, right, draws, seed):
    expected = [r.image_id for r in rows]

    def scores(predictions):
        if [p["image"] for p in predictions] != expected:
            raise ValueError("Prediction cohort or order differs")
        p = np.asarray([item["prob"] for item in predictions])
        if (
            p.shape != (len(rows), 3)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or not np.allclose(p.sum(1), 1)
        ):
            raise ValueError("Invalid probabilities")
        return p.argmax(1)

    _, index = np.unique([r.patient_id for r in rows], return_inverse=True)
    groups = np.zeros((index.max() + 1, 2, 3, 3), dtype=int)
    for i, p in enumerate((scores(left), scores(right))):
        np.add.at(groups, (index, i, [r.normalized_label for r in rows], p), 1)

    def difference(m):
        if not m.sum(2).min():
            raise ValueError("Missing class")
        a, b = (2 * np.diagonal(m, axis1=1, axis2=2) / (m.sum(2) + m.sum(1))).mean(1)
        return float(b - a)

    rng = np.random.default_rng(seed)
    dist = []
    for _ in range(draws):
        b = groups[rng.integers(len(groups), size=len(groups))].sum(0)
        if b.sum(2).min():
            dist.append(difference(b))
    return dict(
        delta_macro_f1=difference(groups.sum(0)),
        ci95=np.percentile(dist, [2.5, 97.5]).tolist()
        if len(dist) >= 100 and len(groups) > 1
        else None,
        discarded=draws - len(dist),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--config", default="configs/experiment.yaml")
    cfg = parser.parse_args()
    settings = yaml.safe_load(Path(cfg.config).read_text())
    _, _, records = read_study(settings, {RGB})
    paired = []
    for name in (cfg.left, cfg.right):
        if name not in settings["arms"]:
            parser.error("Unknown arm")
        folder = Path(settings["output"]) / name
        metadata = json.loads((folder / "run.json").read_text())["stamp"]["common"]
        if any(metadata[k] != sha for k, sha in preparation_stamp(settings).items()):
            raise ValueError("Run does not match reviewed study")
        paired.append(json.loads((folder / "test.json").read_text())["predictions"])
    print(
        json.dumps(
            paired_delta(
                [r for r in records if r.split == "test"],
                *paired,
                settings["bootstrap"],
                settings["seed"],
            )
        )
    )
