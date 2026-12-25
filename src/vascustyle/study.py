"""Fail-closed experiment inputs and grouped statistical summaries."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
from .data.audit import image_details
from .data.manifest import Record, resolve_path
from .data.preprocessing import preprocess, normalize

RGB = "farfum_rop"
VESSEL = "hvdropdb"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preparation_stamp(cfg):
    """Later branch approvals must not invalidate already trained prerequisites."""
    review = json.loads(Path(cfg["approval"]).read_text(encoding="utf8"))
    for key in ("style_pairs_reviewed", "gan_derivatives_authorized", "transfer_reviewed"):
        review.pop(key, None)
    result = {k: digest(cfg[k]) for k in ("manifest", "report", "data_config")}
    result["approval"] = hashlib.sha256(json.dumps(review, sort_keys=True).encode()).hexdigest()
    return result


def read_study(cfg, required):
    config = Path(cfg["data_config"])
    data = yaml.safe_load(config.read_text(encoding="utf8"))
    root = (config.parent / data["data_root"]).resolve()
    audit = json.loads(Path(cfg["report"]).read_text(encoding="utf8"))
    approval = json.loads(Path(cfg["approval"]).read_text(encoding="utf8"))
    if cfg.get("cloud") and approval.get("cloud_authorized") is not True:
        raise ValueError("Cloud processing requires explicit authorization")
    for key in ("manifest", "report", "data_config"):
        if approval[key] != digest(cfg[key]):
            raise ValueError("Stale preparation: " + key)
    for key in (
        "authorized",
        "cohorts_distinct",
        "duplicates_resolved",
        "pairings_verified",
        "labels_verified",
    ):
        if approval.get(key) is not True:
            raise ValueError("Review required: " + key)
    if audit["errors"] or any(x["kind"] == "exact" for x in audit["leakage"]):
        raise ValueError("Invalid audit")
    rows = []
    patients = {}
    ids = set()
    hashes = set()
    with open(cfg["manifest"], encoding="utf8", newline="") as f:
        for d in csv.DictReader(f):
            name = d["dataset_name"]
            if name == "ridirp":
                if d["split"] != "external":
                    raise ValueError("External leakage")
                if d["image_hash"] in hashes:
                    raise ValueError("Duplicate external image")
                hashes.add(d["image_hash"])
                continue
            if name not in (RGB, VESSEL) or d["is_augmented"] != "False" or d["parent_image_id"]:
                raise ValueError("Only audited original records allowed")
            if not d["split"]:
                continue
            if not d["patient_id"] or d["split"] not in ("train", "val", "test"):
                raise ValueError("Invalid partition")
            key = (name, d["patient_id"])
            if patients.setdefault(key, d["split"]) != d["split"]:
                raise ValueError("Patient leakage")
            if d["image_id"] in ids or d["image_hash"] in hashes:
                raise ValueError("Duplicate image")
            ids.add(d["image_id"])
            hashes.add(d["image_hash"])
            if name not in required:
                continue
            if name == VESSEL and not d["mask_path"]:
                continue
            d["normalized_label"] = int(d["normalized_label"]) if d["normalized_label"] else None
            if name == RGB and d["normalized_label"] not in range(3):
                raise ValueError("Invalid consensus label")
            d["is_augmented"] = False
            d["image_width"] = int(d["image_width"])
            d["image_height"] = int(d["image_height"])
            r = Record(**d)
            if image_details(resolve_path(root, r.image_path))[2] != r.image_hash:
                raise ValueError("Source changed")
            if (
                name == VESSEL
                and digest(resolve_path(root, r.mask_path)) != approval["masks"][r.image_id]
            ):
                raise ValueError("Mask changed")
            if name == VESSEL:
                with Image.open(resolve_path(root, r.mask_path)) as mask:
                    if (
                        mask.size != (r.image_width, r.image_height)
                        or mask.mode not in ("1", "L")
                        or set(np.unique(mask)) not in ({0, 1}, {0, 255})
                    ):
                        raise ValueError("Require reviewed, aligned, binary single-channel masks")
            rows.append(r)
    for name in required:
        for split in ("train", "val", "test"):
            labels = {
                r.normalized_label for r in rows if r.split == split and r.dataset_name == name
            }
            if not labels or (name == RGB and labels != {0, 1, 2}):
                raise ValueError(f"Insufficient support: {name}/{split}")
    return root, data, rows


def sample(root, data, r, augmentation_seed=None):
    from random import Random
    from .data.augmentation import augment_training
    import torch

    if augmentation_seed is not None and (
        r.dataset_name != RGB or r.split != "train" or r.is_augmented
    ):
        raise ValueError("Only original classification training images can be augmented")
    path = resolve_path(root, r.image_path)
    out = {}
    for key, size in (("low", 224), ("high", 448), ("image", 512)):
        im, fov, geo = preprocess(path, size, **data["preprocessing"])
        if augmentation_seed is not None:
            im, (fov,) = augment_training(
                im, split=r.split, rng=Random(augmentation_seed), masks=(fov,)
            )
        out[key] = torch.from_numpy(
            normalize(im, "segmentation" if key == "image" else "classification")
        )
        out[key + "_fov"] = torch.tensor(np.array(fov) > 0, dtype=torch.float32)[None]
    if r.mask_path and r.dataset_name == VESSEL:
        with Image.open(resolve_path(root, r.mask_path)) as mask:
            if mask.mode not in ("1", "L") or set(np.unique(mask)) not in ({0, 1}, {0, 255}):
                raise ValueError("Require nonempty binary vessel mask")
            out["mask"] = torch.tensor(
                np.array(geo.apply(mask, binary=True)) > 0, dtype=torch.float32
            )[None]
    return out


def patient_folds(rows, k, seed):
    patients = sorted({r.patient_id for r in rows})
    if not 2 <= k <= len(patients) or any(r.split != "train" or not r.patient_id for r in rows):
        raise ValueError("Need disjoint training patients")
    np.random.default_rng(seed).shuffle(patients)
    for i in range(k):
        held = set(patients[i::k])
        yield (
            [r for r in rows if r.patient_id not in held],
            [r for r in rows if r.patient_id in held],
        )


def ranking(y, values):
    """Tie-aware ROC area and threshold-grouped average precision."""
    order = np.argsort(-values)
    end = np.flatnonzero(np.r_[np.diff(values[order]) != 0, True])
    positives = y.sum()
    if positives == 0 or positives == len(y):
        return None, None
    tp = np.cumsum(y[order])[end]
    recall = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, (end + 1 - tp) / (len(y) - positives)]
    return float(np.trapezoid(recall, fpr)), float(np.sum(np.diff(recall) * tp / (end + 1)))


def metrics(y, probs, patients, draws=0, seed=42):
    y = np.asarray(y)
    probs = np.asarray(probs)
    patients = np.asarray(patients)
    if (
        set(y) != {0, 1, 2}
        or len(patients) != len(y)
        or probs.shape != (len(y), 3)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or not np.allclose(probs.sum(1), 1)
    ):
        raise ValueError("Require three supported classes and finite probabilities")
    pred = probs.argmax(1)

    def matrix(idx):
        return np.bincount(3 * y[idx] + pred[idx], minlength=9).reshape(3, 3)

    def score(m):
        return float(np.mean(2 * m.diagonal() / (m.sum(0) + m.sum(1))))

    m = matrix(slice(None))
    tp = m.diagonal()
    auc, ap = zip(*(ranking(y == i, probs[:, i]) for i in range(3)))
    weights = np.subtract.outer(np.arange(3), np.arange(3)) ** 2
    expected = np.outer(m.sum(1), m.sum(0)) / len(y)
    recall = tp / m.sum(1)
    confidence = probs.max(1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(abs(((pred == y) - confidence)[bins == i].sum()) for i in range(10)) / len(y)
    result = dict(
        support=m.sum(1).tolist(),
        infants=len(np.unique(patients)),
        auroc=list(auc),
        average_precision=list(ap),
        quadratic_kappa=float(1 - (weights * m).sum() / (weights * expected).sum()),
        precision=[float(a / b) if b else None for a, b in zip(tp, m.sum(0))],
        macro_f1=score(m),
        confusion=m.tolist(),
        accuracy=float(tp.sum() / len(y)),
        balanced_accuracy=float(recall.mean()),
        sensitivity=recall.tolist(),
        specificity=(1 - (m.sum(0) - tp) / (len(y) - m.sum(1))).tolist(),
        ece=float(ece),
        brier=float(((np.eye(3)[y] - probs) ** 2).sum(1).mean()),
    )
    groups = np.stack([matrix(patients == p) for p in np.unique(patients)])
    rng = np.random.default_rng(seed)
    valid = []
    for _ in range(draws):
        b = groups[rng.integers(len(groups), size=len(groups))].sum(0)
        if b.sum(1).min():
            valid.append(score(b))
    result["discarded"] = draws - len(valid)
    result["macro_f1_ci95"] = (
        np.percentile(valid, [2.5, 97.5]).tolist()
        if len(valid) >= 100 and len(groups) > 1
        else None
    )
    return result
