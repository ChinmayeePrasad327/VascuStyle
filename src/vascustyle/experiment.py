"""Experiment entry point. All input samples are original images from reviewed manifests."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .fusion import Fusion, Reliability, quality
from .cycle_control import build_control, cycle_step
from .gan import Generator, Critic, gan_step
from .precision import Accumulator, make_scaler
from .rgb import RGB as Classifier
from .study import (
    RGB,
    VESSEL,
    digest,
    read_study,
    sample,
    metrics,
    patient_folds,
    preparation_stamp,
)
from .vascular import UNet, ViG, cldice, topomask, segmentation_loss, topology_metrics

SEG = ("unet", "mask_only", "connectivity_only", "masked", "vig")
FUSED = ("ungated", "constant", "shuffled", "fusion")
PAIRED = {
    "intermediate": (),
    "detail": ("detail",),
    "style": ("style",),
    "aligned_no_domain": ("detail", "style"),
    "aligned": ("detail", "style", "domain"),
}
DEPENDENCIES = {
    "constant": ["aligned", "vig"],
    "shuffled": ["aligned", "vig", "reliability"],
    "vessel_only": ["vig"],
    "reliability": ["vig"],
    "vig": ["masked"],
    "fusion": ["aligned", "vig", "reliability"],
    "ungated": ["aligned", "vig"],
    "gan": ["aligned", "vig"],
}


def build(arm, tiny=False):
    if arm == "cycle":
        return build_control(tiny)
    modules = {}
    if arm in {"resnet", "single", "dual", "conventional", *PAIRED, *FUSED, "gan"}:
        modules["rgb"] = Classifier(arm if arm in ("resnet", "single") else "dual", tiny=tiny)
    if arm in (*SEG, *FUSED, "gan", "reliability", "vessel_only"):
        modules["masked"] = UNet(base=4 if tiny else 16)
        if arm not in SEG or arm == "vig":
            modules["vig"] = ViG(dim=16, depth=1, grid=4, k=3, k_end=3) if tiny else ViG()
    if arm in ("reliability", "fusion", "shuffled"):
        modules["reliability"] = Reliability()
    if arm in FUSED:
        modules["fusion"] = Fusion()
    if arm == "vessel_only":
        modules["vascular_head"] = nn.Sequential(
            Fusion().encoder, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 3)
        )
    if arm == "gan":
        modules.update(generator=Generator(), critic=Critic())
    if not modules:
        raise ValueError(arm)
    return nn.ModuleDict(modules)


def vessels(model, image):
    raw = model["masked"](image)
    if "vig" not in model:
        return raw
    # Frozen GAN teachers still need the derivative with respect to RGB pixels.
    return model["vig"](raw.sigmoid(), detach_input=not image.requires_grad)


def estimate(model, x):
    image = x["image"]
    fov = x["image_fov"]
    p = vessels(model, image).float().sigmoid() * fov
    flip = vessels(model, image.flip(-1)).float().sigmoid().flip(-1) * fov
    return p, quality(p, flip, fov)


def classify(model, x):
    if "vascular_head" in model:
        p = vessels(model, x["image"]).sigmoid() * x["image_fov"]
        return model["vascular_head"](p)
    z, h = model["rgb"](x["low"], x["high"], x["low_fov"])
    if "fusion" not in model:
        return z
    p, q = estimate(model, x)
    r = x.get("gate_override")
    if r is None:
        r = model["reliability"](q) if "reliability" in model else torch.ones_like(q[:, :1])
    # Gate controls may be float32 even when the RGB logits are float16.
    return model["fusion"](z.float(), h, p, r.float())


def load_batch(rows, ctx, augment=False):
    root, data, cfg = ctx
    batch = [sample(root, data, r, random.getrandbits(64) if augment else None) for r in rows]
    return {k: torch.stack([b[k] for b in batch]).to(cfg["device"]) for k in batch[0]}


def iterate(rows, ctx, shuffle=False, augment=False):
    cfg = ctx[2]
    order = list(rows)
    if shuffle:
        random.shuffle(order)
    n = cfg["batch"]
    for i in range(0, len(order), n):
        records = order[i : i + n]
        yield records, load_batch(records, ctx, augment)


def batches(arm, m, rows, ctx, shuffle=False):
    """Shuffle gate values only inside this partition. No labels enter the permutation."""
    gates = {}
    if arm == "shuffled":
        with torch.no_grad():
            values = torch.cat([m["reliability"](estimate(m, x)[1]) for _, x in iterate(rows, ctx)])
        order = list(range(len(rows)))
        random.Random(ctx[2]["seed"]).shuffle(order)
        # Rotate a random ordering so no image receives its own gate.
        if len(order) < 2:
            raise ValueError("Shuffling needs at least two images")
        gates = {rows[i].image_id: values[j] for i, j in zip(order, order[1:] + order[:1])}
    for records, x in iterate(rows, ctx, shuffle, augment=shuffle and arm == "conventional"):
        if gates:
            x["gate_override"] = torch.stack([gates[r.image_id] for r in records])
        elif arm == "constant":
            x["gate_override"] = x["image"].new_full((len(records), 1), 0.5)
        yield records, x


def train_step(arm, m, x, y, progress, cfg, ref=None):
    if arm in SEG:
        image = x["image"]
        if arm in ("masked", "mask_only"):
            image = torch.stack(
                [topomask(a, b, progress) for a, b in zip(image.cpu(), x["mask"].cpu())]
            ).to(image.device)
        # 512² valid-pixel counts exceed float16 range.
        logits = vessels(m, image).float()
        return segmentation_loss(
            logits,
            x["mask"],
            x["image_fov"],
            connectivity=cfg["connectivity"] if arm in ("masked", "connectivity_only") else 0,
        )
    if arm in PAIRED:
        settings = cfg["alignment"].copy()
        for term in ("detail", "style", "domain"):
            if term not in PAIRED[arm]:
                settings[term] = 0.0
        return m["rgb"].paired_loss(
            x["low"],
            x["high"],
            x["low_fov"],
            y,
            ref["low"],
            ref["high"],
            ref["low_fov"],
            **settings,
        )
    return F.cross_entropy(classify(m, x), y)


def update(loss, opt):
    if not torch.isfinite(loss):
        raise ValueError("Non-finite objective")
    opt.zero_grad(set_to_none=True)
    if loss.requires_grad:
        loss.backward()
        opt.step()


def oof(rows, ctx, tiny=False):
    """Fixed-budget nested fitting. Each infant is held out from both segmentation steps."""
    cfg = ctx[2]
    features = []
    targets = []
    for train, held in patient_folds(rows, cfg["folds"], cfg["seed"]):
        m = build("vig", tiny).to(cfg["device"])
        for arm in ("masked", "vig"):
            key = arm
            m.eval().requires_grad_(False)
            m[key].train().requires_grad_(True)
            opt = torch.optim.AdamW(m[key].parameters(), lr=cfg["lr"])
            scaler = make_scaler(cfg)
            for epoch in range(cfg["epochs"]):
                step = Accumulator(opt, scaler, cfg, len(train))
                for rows_batch, x in iterate(train, ctx, True):
                    with step.autocast():
                        loss = train_step(
                            arm,
                            m if arm == "vig" else {"masked": m["masked"]},
                            x,
                            None,
                            epoch / max(1, cfg["epochs"] - 1),
                            cfg,
                        )
                    step.backward(loss, len(rows_batch))
        m.eval()
        with torch.no_grad():
            for _, x in iterate(held, ctx):
                p, q = estimate(m, x)
                features.append(q)
                targets.append(cldice(p, x["mask"]).float()[:, None])
    return torch.cat(features), torch.cat(targets)


@torch.no_grad()
def evaluate(arm, m, rows, ctx, final=False):
    m.eval()
    predictions = []
    for records, x in batches(arm, m, rows, ctx):
        if arm in SEG or arm == "reliability":
            if arm == "reliability":
                p, q = estimate(m, x)
                truth = cldice(p, x["mask"])
                scores = m["reliability"](q).flatten()
                predictions.extend(
                    dict(image=r.image_id, mae=float(abs(a - b)))
                    for r, a, b in zip(records, scores, truth)
                )
            else:
                p = vessels(m, x["image"]).sigmoid()
                for i, r in enumerate(records):
                    predictions.append(
                        dict(
                            image=r.image_id,
                            **topology_metrics(
                                p[i, 0] >= ctx[2]["threshold"],
                                x["mask"][i, 0],
                                x["image_fov"][i, 0],
                            ),
                        )
                    )
        else:
            probs = classify(m, x).softmax(1).cpu().tolist()
            predictions.extend(dict(image=r.image_id, prob=p) for r, p in zip(records, probs))
    if arm in SEG or arm == "reliability":
        results = {
            k: float(np.mean([item[k] for item in predictions]))
            for k in predictions[0]
            if k != "image"
        }
        score = -results["mae"] if arm == "reliability" else results["cldice"]
    else:
        results = metrics(
            [r.normalized_label for r in rows],
            [p["prob"] for p in predictions],
            [r.patient_id for r in rows],
            ctx[2]["bootstrap"] if final else 0,
            ctx[2]["seed"],
        )
        score = results["macro_f1"]
    return score, results, predictions


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(path, arm, stamp, m, optimizers=None, scaler=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["arm"] != arm or state["stamp"] != stamp:
        raise ValueError("Checkpoint belongs to another experiment")
    m.load_state_dict(state["model"])
    if optimizers is not None:
        for opt, stored in zip(optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(stored)
        if scaler is not None and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        random.setstate(state["random"])
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
    return state


def checkpoint(m, opts, arm, stamp, epoch, best, scaler=None):
    return dict(
        model=m.state_dict(),
        optimizers=[opt.state_dict() for opt in opts],
        scaler=scaler.state_dict() if scaler is not None else {},
        arm=arm,
        stamp=stamp,
        epoch=epoch,
        best=best,
        rng=torch.get_rng_state(),
        random=random.getstate(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def adversarial(m, opts, x, y, ref, records, refs, weights):
    def teacher(image):
        mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]

        def view(n):
            return F.interpolate((image - mean) / std, n, mode="bilinear", align_corners=False)

        return m["rgb"](view(224), view(448), x["low_fov"])[0]

    return gan_step(
        m["generator"],
        m["critic"],
        *opts,
        x["image"],
        ref["image"],
        x["image_fov"],
        ref["image_fov"],
        y,
        lambda im: vessels(m, im).sigmoid(),
        teacher,
        records,
        refs,
        weights,
    )


def ready(cfg, arm):
    if arm not in cfg["arms"] or cfg["batch"] < 1 or cfg["epochs"] < 3:
        raise ValueError("Unknown arm, invalid batch or insufficient masking schedule")
    generative = arm in ("cycle", "gan")
    dataset = VESSEL if arm in (*SEG, "reliability") else RGB
    required = (
        {RGB, VESSEL} if arm in (*FUSED, "gan", "cycle", *PAIRED, "vessel_only") else {dataset}
    )
    root, data, records = read_study(cfg, required)
    review = json.loads(Path(cfg["approval"]).read_text(encoding="utf8"))
    if arm in (*PAIRED, *FUSED, "gan", "cycle") and review.get("style_pairs_reviewed") is not True:
        raise ValueError("Cross-domain style eligibility has not been reviewed")
    if arm in (*FUSED, "gan", "vessel_only") and review.get("transfer_reviewed") is not True:
        raise ValueError("Vessel transfer inspection required")
    if generative and review.get("gan_derivatives_authorized") is not True:
        raise ValueError("Separate permission for derivative generation required")
    return root, data, records, dataset


def run(cfg, arm, resume=False, test=False, validation=False):
    generative = arm in ("cycle", "gan")
    if (test or validation) and generative:
        raise ValueError("GAN candidates require independent review")
    if sum((resume, test, validation)) > 1:
        raise ValueError("Choose a single operation")
    root, data, records, dataset = ready(cfg, arm)
    ctx = (root, data, cfg)

    def select(split, name=dataset):
        return [r for r in records if r.split == split and r.dataset_name == name]

    train = select("train")
    out = Path(cfg["output"]) / arm
    out.mkdir(exist_ok=True, parents=True)
    common = preparation_stamp(cfg)
    common["config"] = cfg
    m = build(arm)
    deps = {}
    for dep in DEPENDENCIES.get(arm, []):
        file = out.parent / dep / "best.pt"
        prev = torch.load(file, map_location="cpu", weights_only=True)
        if prev["arm"] != dep or prev["stamp"]["common"] != common:
            raise ValueError("Incompatible upstream checkpoint")
        for name, sha in prev["stamp"]["deps"].items():
            if digest(out.parent / name / "best.pt") != sha:
                raise ValueError("Changed upstream model")
        deps[dep] = digest(file)
        for key, module in m.items():
            prefix = key + "."
            weights = {
                k[len(prefix) :]: v for k, v in prev["model"].items() if k.startswith(prefix)
            }
            if weights:
                module.load_state_dict(weights)
                module.requires_grad_(False).eval()
        del prev
    stamp = dict(common=common, deps=deps)
    m.to(cfg["device"])
    if test or validation:
        split = "test" if test else "validation"
        target = out / f"{split}.json"
        if test and target.exists():
            raise FileExistsError("Held-out evaluation already recorded")
        best = restore(out / "best.pt", arm, stamp, m)
        _, results, preds = evaluate(arm, m, select("test" if test else "val"), ctx, True)
        payload = dict(
            arm=arm,
            split=split,
            stamp=stamp,
            epoch=best["epoch"],
            checkpoint_sha256=digest(out / "best.pt"),
            summary=results,
            predictions=preds,
        )
        serialized = json.dumps(payload, allow_nan=False)
        with target.open("x" if test else "w", encoding="utf8") as f:
            f.write(serialized)
        print(results)
        return
    if not resume:
        with (out / "run.json").open("x") as f:
            git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
            json.dump(
                dict(
                    stamp=stamp,
                    approval_sha256=digest(cfg["approval"]),
                    torch=str(torch.__version__),
                    commit=git.stdout.strip(),
                ),
                f,
                indent=2,
            )
    keys = [k for k, module in m.items() if any(p.requires_grad for p in module.parameters())]
    opts = [torch.optim.AdamW(m[k].parameters(), lr=cfg["lr"]) for k in keys]
    supervised = not generative and arm != "reliability"
    scaler = make_scaler(cfg, supervised=supervised)
    policy = dict(
        amp=scaler.is_enabled(),
        accumulation=cfg.get("accumulation", 1) if supervised else 1,
    )
    print(arm, "optimizer settings", policy, flush=True)
    if arm == "reliability":
        features, targets = oof(train, ctx)
    start, best = 0, -float("inf")
    if resume:
        last = restore(out / "last.pt", arm, stamp, m, opts, scaler)
        start, best = last["epoch"] + 1, last["best"]
        del last
    for epoch in range(start, cfg["epochs"]):
        for key in keys:
            m[key].train()
        if arm == "reliability":
            update(F.mse_loss(m["reliability"](features), targets), opts[0])
        else:
            if supervised:
                step = Accumulator(opts[0], scaler, cfg, len(train))
            for rows, x in batches(arm, m, train, ctx, True):
                y = (
                    None
                    if dataset == VESSEL
                    else torch.tensor([r.normalized_label for r in rows], device=cfg["device"])
                )
                ref = None
                if arm in PAIRED or generative:
                    refs = random.choices(select("train", VESSEL), k=len(rows))
                    ref = load_batch(refs, ctx)
                if arm == "cycle":
                    report = cycle_step(m, opts, x, ref, rows, refs, **cfg["cycle_weights"])
                elif arm == "gan":
                    report = adversarial(m, opts, x, y, ref, rows, refs, cfg["gan_weights"])
                else:
                    with step.autocast():
                        loss = train_step(arm, m, x, y, epoch / (cfg["epochs"] - 1), cfg, ref)
                    step.backward(loss, len(rows))
        if generative:
            score = None
        else:
            score, report, _ = evaluate(arm, m, select("val"), ctx)
        improved = score is not None and score > best
        if improved:
            best = score
        state = checkpoint(m, opts, arm, stamp, epoch, best, scaler)
        if improved:
            save(out / "best.pt", state)
        save(out / "last.pt", state)
        with (out / "history.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(epoch=epoch, validation=report, optimizer=policy)
                    if not generative
                    else dict(epoch=epoch, last_training_batch=report, optimizer=policy)
                ),
                file=f,
            )
        print(arm, epoch, report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.device:
        cfg["device"] = args.device
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    # CUDA grid sampling and pooling can lack deterministic backward kernels.
    torch.use_deterministic_algorithms(True, warn_only=cfg["device"] == "cuda")
    run(cfg, args.arm, args.resume, args.test, args.validation)


if __name__ == "__main__":
    main()
