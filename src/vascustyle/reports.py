"""Rebuild aggregate reports from private, reviewed runner evaluations."""

import csv
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .study import RGB, VESSEL, digest, metrics, preparation_stamp, read_study

LABELS = ("Normal", "Pre-Plus", "Plus")
COLORS = ("#006c75", "#ce5810", "#6446b5")
INK = "#16344a"
VESSEL_ARMS = {"unet", "mask_only", "connectivity_only", "masked", "vig", "reliability"}
SEG_FIELDS = (
    "dice",
    "cldice",
    "beta0_error",
    "beta1_error",
    "false_bridges",
    "empty_prediction",
    "empty_target",
)


def roc_points(positive, scores):
    """Group equal thresholds before computing the cumulative TP and FP rates."""
    order = np.argsort(-scores)
    truth = positive[order]
    p, n = int(truth.sum()), int((~truth).sum())
    if not p or not n:
        raise ValueError("A ROC curve needs both positive and negative observations")
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    return np.r_[0, np.cumsum(~truth)[ends] / n], np.r_[0, np.cumsum(truth)[ends] / p]


def _canvas(title, subtitle):
    image = Image.new("RGB", (920, 670), "white")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=19, anchor="lm", color=INK):
        draw.text(
            (x, y), str(text), font=ImageFont.load_default(size=size), fill=color, anchor=anchor
        )

    label(36, 38, title, 29)
    label(36, 76, subtitle, 18, color="#435f73")
    return image, draw, label


def _classification_charts(folder, arm, split, summary, y, scores):
    title = f"{arm}   /   {split}   /   {len(y)} images"
    image, draw, label = _canvas("One-vs-rest ROC", title)
    for i in range(6):
        x, ypx = 110 + i * 92, 580 - i * 92
        draw.line((x, 120, x, 580), "#dbe5ea", 2)
        draw.line((110, ypx, 570, ypx), "#dbe5ea", 2)
        label(x, 605, f"{i / 5:.1f}", 17, "mm")
        label(86, ypx, f"{i / 5:.1f}", 17, "mm")
    label(340, 640, "False positive rate", 19, "mm")
    label(110, 104, "True positive rate", 16)
    draw.line((110, 580, 570, 120), "#899da9", 2)
    for i, (name, color) in enumerate(zip(LABELS, COLORS)):
        fpr, tpr = roc_points(y == i, scores[:, i])
        # Wider earlier strokes leave coincident curves visible.
        draw.line(list(zip(110 + 460 * fpr, 580 - 460 * tpr)), color, 10 - 3 * i)
        ypx = 210 + i * 95
        draw.line((615, ypx, 650, ypx), color, 6)
        label(668, ypx, name, 20)
        label(668, ypx + 30, f"AUROC {summary['auroc'][i]:.4f}", 18, color=color)
    image.save(folder / f"{arm}_roc.png")

    image, draw, label = _canvas("Confusion matrix", title + "   /   counts and row percentages")
    label(520, 125, "Predicted class", 19, "mm")
    label(45, 165, "True class")
    for i, name in enumerate(LABELS):
        label(310 + i * 210, 165, name, 20, "mm")
        label(45, 265 + i * 145, name, 20)
        for j, count in enumerate(summary["confusion"][i]):
            pct = count / summary["support"][i]
            color = tuple(round(a + (b - a) * pct) for a, b in zip((240, 248, 249), (3, 79, 96)))
            fg = "white" if pct > 0.55 else INK
            x, ypx = 310 + j * 210, 265 + i * 145
            draw.rectangle((x - 102, ypx - 69, x + 102, ypx + 69), fill=color)
            label(x, ypx - 13, count, 34, "mm", fg)
            label(x, ypx + 26, f"{pct:.1%}", 18, "mm", fg)
    image.save(folder / f"{arm}_confusion.png")


def _aggregate(arm, rows, obj, cfg):
    predictions = obj["predictions"]
    if not rows or [p["image"] for p in predictions] != [r.image_id for r in rows]:
        raise ValueError("Missing, reordered or unrelated evaluation rows")
    chart = None
    if arm in VESSEL_ARMS:
        summary = {}
        for field in ("mae",) if arm == "reliability" else SEG_FIELDS:
            values = np.asarray([p[field] for p in predictions], dtype=float)
            bounded = field in {"mae", "dice", "cldice", "empty_prediction", "empty_target"}
            if (
                values.shape != (len(rows),)
                or not np.isfinite(values).all()
                or (values < 0).any()
                or (bounded and (values > 1).any())
            ):
                raise ValueError("Invalid segmentation or quality metric")
            summary[field] = float(values.mean())
        check = tuple(summary)
    else:
        scores = np.asarray([p["prob"] for p in predictions], dtype=float)
        truth = np.asarray([r.normalized_label for r in rows])
        summary = metrics(
            truth,
            scores,
            [r.patient_id for r in rows],
            cfg["bootstrap"],
            cfg["seed"],
        )
        chart = (truth, scores)
        check = ("confusion", "macro_f1", "auroc")
    for key in check:
        if not np.allclose(summary[key], obj["summary"][key]):
            raise ValueError("Runner summary and predictions disagree")
    return summary, chart


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(cfg, arms, split="validation"):
    """Validate all arms first. Return the aggregate report directory."""
    arms = list(arms)
    if split not in ("validation", "test") or not arms or len(set(arms)) != len(arms):
        raise ValueError("Choose distinct completed arms and validation or test")
    if any(
        a not in cfg["arms"] or not re.fullmatch("[a-z][a-z_0-9]*", a) or a in {"gan", "cycle"}
        for a in arms
    ):
        raise ValueError("Only configured predictive arms have evaluation reports")
    output = Path(cfg["output"])
    folder = output / "reports" / split
    partition = "val" if split == "validation" else "test"
    datasets = {a: VESSEL if a in VESSEL_ARMS else RGB for a in arms}
    _, _, records = read_study(cfg, set(datasets.values()))
    common = dict(preparation_stamp(cfg), config=cfg)
    summaries, charts, table = {}, {}, []
    for arm in arms:
        obj = json.loads((output / arm / f"{split}.json").read_text(encoding="utf8"))
        if (
            obj.get("arm") != arm
            or obj.get("split") != split
            or obj.get("stamp", {}).get("common") != common
            or obj.get("checkpoint_sha256") != digest(output / arm / "best.pt")
        ):
            raise ValueError("Evaluation provenance mismatch")
        for dep, sha in obj["stamp"]["deps"].items():
            if (
                dep not in cfg["arms"]
                or not re.fullmatch("[a-z][a-z_0-9]*", dep)
                or digest(output / dep / "best.pt") != sha
            ):
                raise ValueError("Upstream checkpoint changed")
        rows = [r for r in records if r.split == partition and r.dataset_name == datasets[arm]]
        summary, chart = _aggregate(arm, rows, obj, cfg)
        summaries[arm] = summary
        row = dict(
            arm=arm, split=split, images=len(rows), infants=len({r.patient_id for r in rows})
        )
        row.update({k: v for k, v in summary.items() if isinstance(v, (float, int))})
        if chart is not None:
            charts[arm] = chart
            row.update(zip(("ci_low", "ci_high"), summary["macro_f1_ci95"] or (None, None)))
            for i, key in enumerate(("normal", "pre_plus", "plus")):
                row[f"auroc_{key}"] = summary["auroc"][i]
        table.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    for arm, chart in charts.items():
        _classification_charts(folder, arm, split, summaries[arm], *chart)
    _csv(folder / "ablations.csv", table)
    segmentation = [r for r in table if "dice" in r]
    if segmentation:
        _csv(folder / "segmentation.csv", segmentation)
    (folder / "summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False), encoding="utf8"
    )
    return folder
