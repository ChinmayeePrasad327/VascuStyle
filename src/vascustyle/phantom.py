"""Local non-human engineering benchmark. No patient data or disease labels."""

import argparse
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
import yaml

from .study import digest
from .vascular import UNet, segmentation_loss, topology_metrics

SPLITS = ("train", "val", "test")
KIND = "procedural-branching-phantom-v1"


def phantom(cfg, split, index):
    """Sample an independent tree and render illumination, blur and noise."""
    if split not in SPLITS or not 0 <= index < cfg[split]:
        raise ValueError("Invalid phantom partition or index")
    rng = np.random.default_rng([cfg["seed"], SPLITS.index(split), index])
    n = cfg["size"]
    y, x = np.mgrid[-1 : 1 : complex(n), -1 : 1 : complex(n)]
    radius = np.hypot(x, y)
    fov = (radius < 0.96).astype(np.float32)
    mask = np.zeros((n, n), np.uint8)
    origin = rng.uniform(0.35, 0.65, 2) * n

    def curve(point, angle, length, level):
        bend = rng.uniform(-0.8, 0.8)
        for _ in range(9):
            angle += bend / 9 + rng.normal(0, 0.11)
            end = point + (length / 9) * np.array([np.cos(angle), np.sin(angle)])
            cv2.line(
                mask,
                tuple(np.rint(point).astype(int)),
                tuple(np.rint(end).astype(int)),
                1,
                2 if level == 2 else 1,
            )
            point = end
        if level and np.linalg.norm(point - n / 2) < 0.46 * n:
            for side in (-1, 1):
                curve(
                    point,
                    angle + side * rng.uniform(0.2, 0.86),
                    length * rng.uniform(0.56, 0.86),
                    level - 1,
                )

    count = int(rng.integers(4, 8))
    theta = rng.uniform(-np.pi, np.pi)
    for k in range(count):
        curve(
            origin,
            theta + 2 * np.pi * k / count + rng.normal(0, 0.13),
            rng.uniform(0.16, 0.26) * n,
            2,
        )
    truth = mask * fov
    alpha = cv2.GaussianBlur(truth, (5, 5), rng.uniform(0.45, 1.0))
    texture = cv2.resize(rng.normal(0, 0.05, (7, 7)), (n, n), interpolation=cv2.INTER_CUBIC)
    light = 0.98 - 0.31 * radius**2 + texture + x * rng.uniform(-0.15, 0.15)
    rgb = light[..., None] * rng.uniform([0.65, 0.30, 0.16], [0.95, 0.56, 0.34])
    rgb -= alpha[..., None] * rng.uniform([0.12, 0.14, 0.05], [0.32, 0.32, 0.15])
    rgb += rng.normal(0, rng.uniform(0.01, 0.04), rgb.shape)
    rgb = (np.clip(rgb, 0, 1) * fov[..., None]).astype(np.float32)
    return (
        torch.from_numpy(rgb.transpose(2, 0, 1)),
        torch.from_numpy(truth[None]),
        torch.from_numpy(fov[None]),
    )


def batches(cfg, split, epoch=0):
    ids = list(range(cfg[split]))
    if split == "train":
        random.Random(cfg["seed"] + epoch).shuffle(ids)
    for i in range(0, len(ids), cfg["batch"]):
        yield tuple(
            torch.stack(group)
            for group in zip(*(phantom(cfg, split, j) for j in ids[i : i + cfg["batch"]]))
        )


@torch.inference_mode()
def score(model, cfg, split):
    model.eval()
    rows = []
    for x, y, fov in batches(cfg, split):
        masks = model(x).sigmoid() >= cfg["threshold"]
        for a, b, c in zip(masks, y, fov):
            rows.append(topology_metrics(a[0], b[0], c[0]))
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def reload_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != KIND or state.get("synthetic") is not True:
        raise ValueError("Only the isolated phantom benchmark is accepted")
    model = UNet()
    model.load_state_dict(state["model"])
    return model.eval(), state["config"]


def train(cfg, folder, resume=False):
    folder.mkdir(exist_ok=resume, parents=True)
    if (folder / "summary.json").exists():
        raise FileExistsError("This run has already been evaluated")
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    model = UNet()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    best = -1.0
    history = []
    if resume:
        state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        if state["kind"] != KIND or state["config"] != cfg or state["source"] != digest(__file__):
            raise ValueError("Incompatible run")
        history = state["history"]
        initial = state["initial"]
        selected = state["selected"]
        best = history[selected - 1]["validation"]["cldice"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    else:
        initial = score(model, cfg, "val")
    print("Generated engineering phantoms only. Initial validation", initial, flush=True)
    for epoch in range(len(history), cfg["epochs"]):
        model.train()
        total = 0.0
        for x, y, fov in batches(cfg, "train", epoch):
            opt.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(x), y, fov, connectivity=0, dice=cfg["dice_weight"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite phantom objective")
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        val = score(model, cfg, "val")
        entry = dict(epoch=epoch + 1, train_loss=total / cfg["train"], validation=val)
        print(entry, flush=True)
        history.append(entry)
        if val["cldice"] > best:
            best = val["cldice"]
            selected = epoch + 1
            torch.save(
                dict(
                    kind=KIND,
                    synthetic=True,
                    arm="phantom_unet",
                    config=cfg,
                    epoch=selected,
                    model=model.state_dict(),
                ),
                folder / "best.pt",
            )
        torch.save(
            dict(
                kind=KIND,
                synthetic=True,
                arm="phantom_unet",
                config=cfg,
                epoch=epoch + 1,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
                selected=selected,
                initial=initial,
                source=digest(__file__),
            ),
            folder / "last.tmp",
        )
        (folder / "last.tmp").replace(folder / "last.pt")
        (folder / "history.json").write_text(json.dumps(history, indent=2))
    if best <= 0:
        raise RuntimeError("No validation centerline overlap. Test withheld.")
    restored, _ = reload_model(folder / "best.pt")
    result = dict(
        kind=KIND,
        synthetic=True,
        config=cfg,
        initial_validation=initial,
        selected_epoch=selected,
        test=score(restored, cfg, "test"),
        checkpoint_sha256=digest(folder / "best.pt"),
        source_sha256=digest(__file__),
        python=sys.version,
        torch=str(torch.__version__),
        opencv=cv2.__version__,
        numpy=np.__version__,
    )
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Held-out generated geometry only", result["test"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="pilot02")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not args.run.isalnum():
        p.error("Use an alphanumeric private run name")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cfg = yaml.safe_load(Path("configs/profiles/phantom.yaml").read_text())
    train(cfg, Path("experiments/phantom") / args.run, args.resume)


if __name__ == "__main__":
    main()
