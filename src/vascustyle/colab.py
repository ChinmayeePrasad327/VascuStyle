"""Private, baseline-first GPU orchestration for the Colab client."""

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess

import numpy as np
import torch
import torchvision
import yaml

from . import experiment as exp
from .study import digest, preparation_stamp, read_study, RGB, VESSEL

GENERATORS = {"gan", "cycle"}
BASE = {RGB: "resnet", VESSEL: "unet"}


def read_json(path):
    return Path(path).read_text(encoding="utf8")


def configure(profile, root, run_id, overrides=None):
    if profile not in {"pilot", "full", "smoke"} or not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,64}", run_id
    ):
        raise ValueError("Invalid profile or run ID")
    cfg = yaml.safe_load(Path("configs/experiment.yaml").read_text())
    cfg.update(yaml.safe_load(Path(f"configs/profiles/{profile}.yaml").read_text()))
    for key, value in (overrides or {}).items():
        if key == "amp" and isinstance(value, bool):
            cfg[key] = value
        elif (
            key in ("batch", "accumulation", "epochs")
            and type(value) is int
            and value >= (3 if key == "epochs" else 1)
        ):
            cfg[key] = value
        elif key == "lr" and type(value) in (float, int) and 0 < value <= 1:
            cfg[key] = value
        else:
            raise ValueError(f"Unsupported override: {key}")
    root = Path(root).resolve()
    cfg.update(
        profile=profile,
        cloud=profile != "smoke",
        data_config=str(root / "configs/data.yaml"),
        output=str(root / "experiments" / profile / run_id),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    for key, name in (
        ("approval", "review.json"),
        ("manifest", "manifest.csv"),
        ("report", "audit.json"),
    ):
        cfg[key] = str(root / "data/manifests" / name)
    return cfg


def environment(cfg):
    torch.set_num_threads(cfg["threads"])
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU required. Select an authorized Colab GPU runtime.")
    probe = torch.ones(2, device=cfg["device"])
    if (probe @ probe).item() != 2:
        raise RuntimeError("Device check failed")
    info = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        cuda=torch.version.cuda,
        revision=cfg["revision"],
        device=cfg["device"],
    )
    if cfg["device"] == "cuda":
        info.update(
            gpu=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory
        )
    print(json.dumps(info))
    return info


def plan(cfg, requested):
    """Include required controls first even when only an advanced arm was requested."""
    if not requested or any(a not in cfg["arms"] for a in requested):
        raise ValueError("Select existing named experiment arms")
    ordered = []

    def visit(a):
        if a in ordered:
            return
        for dep in exp.DEPENDENCIES.get(a, ()):
            visit(dep)
        ordered.append(a)

    for name in requested:
        visit(name)
    needs = set()
    for arm in ordered:
        if arm in (*exp.SEG, "reliability"):
            needs.add(VESSEL)
        elif arm in (*exp.PAIRED, *exp.FUSED, *GENERATORS, "vessel_only"):
            needs.update(BASE)
        else:
            needs.add(RGB)
    return list(dict.fromkeys([BASE[n] for n in BASE if n in needs] + ordered))


def preflight(cfg):
    """Validate each cohort separately so a missing source cannot suppress the other baseline."""
    if cfg["fixture_only"]:
        raise ValueError("Fixture mode never opens a study")
    valid = set()
    for name in BASE:
        try:
            _, _, rows = read_study(cfg, {name})
        except (FileNotFoundError, KeyError, OSError, ValueError) as error:
            print(name, "blocked:", reason(error))
            continue
        valid.add(name)
        counts = {s: sum(r.split == s for r in rows) for s in ("train", "val", "test")}
        print(name, "reviewed eligible originals", counts)
    print("External validation excluded. GAN children quarantined. No generated rows admitted.")
    return valid


def reason(error):
    # Never display file paths, patient identifiers or sensitive records in notebook outputs.
    if isinstance(error, OSError):
        return "Missing or unreadable approved study bundle"
    if isinstance(error, KeyError):
        return "Incomplete review or manifest schema"
    return (
        str(error)
        if type(error) is ValueError and not isinstance(error, json.JSONDecodeError)
        else "Invalid study metadata"
    )


def seed(cfg):
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.use_deterministic_algorithms(True, warn_only=cfg["device"] == "cuda")


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def verified(cfg, arm, path):
    state = read_checkpoint(path)
    common = {**preparation_stamp(cfg), "config": cfg}
    if state["arm"] != arm or state["stamp"]["common"] != common:
        raise ValueError("Stale checkpoint. Select a new run ID")
    if set(state["stamp"]["deps"]) != set(exp.DEPENDENCIES.get(arm, [])):
        raise ValueError("Incomplete upstream provenance")
    for dep, sha in state["stamp"]["deps"].items():
        if (
            dep not in exp.DEPENDENCIES.get(arm, [])
            or digest(Path(cfg["output"]) / dep / "best.pt") != sha
        ):
            raise ValueError("Upstream checkpoint changed")
    return state


def fit(cfg, arm):
    folder = Path(cfg["output"]) / arm
    last = folder / "last.pt"
    if last.exists():
        previous = verified(cfg, arm, last)
        if previous["epoch"] == cfg["epochs"] - 1:
            print(arm, "completed previously")
            return
        del previous
    seed(cfg)
    exp.run(cfg, arm, resume=last.exists())


def validate(cfg, arm):
    folder = Path(cfg["output"]) / arm
    best = folder / "best.pt"
    if arm in GENERATORS:
        return
    verified(cfg, arm, best)
    seed(cfg)
    exp.run(cfg, arm, validation=True)
    if arm in ("dual", "fusion"):
        export(cfg, arm)


def export(cfg, arm):
    """Strip optimizer, RNG, manifest and absolute paths from local demo exports."""
    if arm not in ("dual", "fusion") or cfg["fixture_only"]:
        raise ValueError("Only real dual and fusion runs can be exported")
    folder = Path(cfg["output"]) / arm
    best = folder / "best.pt"
    state = verified(cfg, arm, best)
    if state.get("synthetic") or state.get("tiny"):
        raise ValueError("Fixture checkpoints cannot be exported")
    data = yaml.safe_load(Path(cfg["data_config"]).read_text(encoding="utf8"))
    export_dir = folder.parent / "demo"
    export_dir.mkdir(exist_ok=True)
    target = export_dir / f"{arm}.pt"
    exp.save(
        target,
        dict(
            arm=arm,
            model=state["model"],
            epoch=state["epoch"],
            revision=cfg["revision"],
            preprocessing=data["preprocessing"],
            source_sha256=digest(best),
        ),
    )
    from .demo import load

    load(target)
    print("Private demo export", target.name, digest(target))


def heldout(cfg, names):
    if cfg["profile"] != "full" or not names or GENERATORS.intersection(names):
        raise ValueError("Only frozen, full, non-generative arms may be evaluated")
    folder = Path(cfg["output"])
    lock = json.loads(read_json(folder / "test_release.json"))
    expected = {arm: digest(folder / arm / "best.pt") for arm in names}
    if lock.get("approved") is not True or lock.get("checkpoints") != expected:
        raise ValueError("Exact prespecified test cohort and checkpoint release required")
    for arm in names:
        path = folder / arm
        verified(cfg, arm, path / "best.pt")
        if verified(cfg, arm, path / "last.pt")["epoch"] != cfg["epochs"] - 1:
            raise ValueError("Incomplete training")
        if not (path / "test.json").exists():
            seed(cfg)
            exp.run(cfg, arm, test=True)
        if json.loads(read_json(path / "test.json"))["checkpoint_sha256"] != expected[arm]:
            raise ValueError("Existing result differs from released checkpoint")


def execute(cfg, requested, action):
    info = environment(cfg)
    if cfg["fixture_only"]:
        if action == "train":
            import pytest
            from .demo import main as demo

            status = pytest.main(
                [
                    "-q",
                    "tests/test_experiment.py",
                    "tests/test_gan.py",
                    "tests/test_precision.py",
                    "tests/test_reports.py",
                    "--show-capture=no",
                ]
            )
            if status:
                raise SystemExit(status)
            demo(["--smoke", "--headless"])
        return
    if (Path(cfg["data_config"]).parent.parent / "data").resolve() != (
        Path(cfg["data_config"]).parent
        / yaml.safe_load(Path(cfg["data_config"]).read_text())["data_root"]
    ).resolve():
        raise ValueError("Reviewed bundle must use its own data directory")
    valid = preflight(cfg)
    if not valid:
        raise SystemExit("BLOCKED. No training, evaluation or export.")
    folder = Path(cfg["output"])
    if action == "check":
        return
    from .reports import report

    if action == "test":
        plan(cfg, requested)
        for arm in requested:
            exp.ready(cfg, arm)
        heldout(cfg, requested)
        report(cfg, requested, split="test")
        return
    ordered = plan(cfg, requested)
    folder.mkdir(parents=True, exist_ok=True)
    config_file = folder / "resolved.json"
    if config_file.exists() and json.loads(read_json(config_file)) != cfg:
        raise ValueError("Run ID already used with a different configuration or revision")
    config_file.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    with (folder / "environment.jsonl").open("a", encoding="utf8") as stream:
        print(json.dumps(info), file=stream)
    completed = []
    eligible = []
    for arm in ordered:
        if arm in BASE.values() and arm not in [BASE[n] for n in valid]:
            continue
        if any(d not in completed for d in exp.DEPENDENCIES.get(arm, ())):
            print(arm, "blocked by upstream arm")
            continue
        if arm in GENERATORS or arm in exp.FUSED or arm in exp.PAIRED or arm == "vessel_only":
            if not set(BASE.values()) <= set(completed):
                print(arm, "blocked by baseline")
                continue
        elif (
            arm not in BASE.values()
            and BASE[VESSEL if arm in (*exp.SEG, "reliability") else RGB] not in completed
        ):
            continue
        try:
            exp.ready(cfg, arm)
        except (ValueError, OSError, KeyError) as error:
            print(arm, "blocked:", reason(error))
            continue
        fit(cfg, arm)
        validate(cfg, arm)
        completed.append(arm)
        if arm not in GENERATORS:
            eligible.append(arm)
            if arm in BASE.values():
                report(cfg, eligible, split="validation")
        gc.collect()
        torch.cuda.empty_cache()
    print("Completed arms", completed)
    if not completed:
        raise SystemExit("No requested baseline eligible")
    if any(a not in BASE.values() for a in eligible):
        report(cfg, eligible, split="validation")
    if eligible and cfg["profile"] == "full":
        template = folder / "test_release.template.json"
        template.write_text(
            json.dumps(
                dict(
                    approved=False,
                    checkpoints={a: digest(folder / a / "best.pt") for a in eligible},
                ),
                indent=2,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "test"])
    parser.add_argument("--profile", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", default="trial01")
    parser.add_argument("--arms", nargs="+", default=["resnet", "unet"])
    parser.add_argument("--overrides", default="{}")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cfg = configure(args.profile, args.root, args.run_id, json.loads(args.overrides))
    execute(cfg, args.arms, args.action)


if __name__ == "__main__":
    main()
