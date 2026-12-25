"""Offline contract tests for the notebook and its private job scheduler."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vascustyle import colab as c


def test_notebook_compiles_and_defaults_to_private_smoke():
    nb = json.loads(Path("notebooks/VascuStyle_ROP_Training.ipynb").read_text(encoding="utf8"))
    assert nb["nbformat"] == 4
    code = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            code.append(compile("".join(cell["source"]), "cell", "exec"))
    namespace = {}
    exec(code[0], namespace)
    assert namespace["PROFILE"] == "smoke" and not namespace["ALLOW_PRIVATE_DRIVE"]
    calls = []
    namespace.update(
        Path=Path, json=json, re=__import__("re"), run=lambda *args: calls.append(args)
    )
    for cell in code[3:]:
        exec(cell, namespace)
    assert [args[2] for args in calls] == ["check", "train"]


def test_profiles_and_dependency_order(tmp_path):
    smoke = c.configure("smoke", tmp_path, "check")
    assert smoke["fixture_only"] and smoke["device"] == "cpu"
    with pytest.raises(ValueError):
        c.export(smoke, "dual")
    with pytest.raises(ValueError):
        c.configure("full", tmp_path, "../unsafe")
    with pytest.raises(ValueError):
        c.configure("pilot", tmp_path, "a", dict(cloud=False))
    pilot = c.configure("pilot", tmp_path, "v1", dict(accumulation=3))
    assert pilot["device"] == "cuda" and pilot["accumulation"] == 3
    cfg = c.configure("full", tmp_path, "v1")
    assert c.plan(cfg, ["dual"]) == ["resnet", "dual"]
    assert c.plan(cfg, ["vig"]) == ["unet", "masked", "vig"]
    order = c.plan(cfg, ["fusion", "gan"])
    assert order[:2] == ["resnet", "unet"]
    for arm in order:
        assert all(order.index(dep) < order.index(arm) for dep in c.exp.DEPENDENCIES.get(arm, []))


def test_scheduler_runs_only_eligible_baseline(tmp_path, monkeypatch):
    cfg = c.configure("pilot", tmp_path, "v1")
    (tmp_path / "configs").mkdir()
    Path(cfg["data_config"]).write_text("data_root: ../data")

    def study(cfg, required):
        if c.RGB in required:
            raise ValueError("No grades")
        return None, None, [SimpleNamespace(split="train")]

    monkeypatch.setattr(c, "read_study", study)
    monkeypatch.setattr(c, "environment", lambda cfg: {})
    monkeypatch.setattr(c.exp, "ready", lambda cfg, arm: None)
    calls = []
    monkeypatch.setattr(c, "fit", lambda cfg, arm: calls.append(arm))
    monkeypatch.setattr(c, "validate", lambda cfg, arm: None)
    monkeypatch.setattr("vascustyle.reports.report", lambda *args, **kwargs: None)
    c.execute(cfg, ["resnet", "unet", "dual"], "train")
    assert calls == ["unet"]


def test_release_and_restart_gates(tmp_path, monkeypatch):
    cfg = c.configure("full", tmp_path, "trial")
    output = Path(cfg["output"])
    folder = output / "dual"
    folder.mkdir(parents=True)
    monkeypatch.setattr(c, "preparation_stamp", lambda config: {})
    state = dict(epoch=cfg["epochs"] - 1, arm="dual", stamp={"common": {"config": cfg}, "deps": {}})
    for checkpoint in ("best.pt", "last.pt"):
        torch.save(state, folder / checkpoint)
    (output / "test_release.json").write_text('{"approved":false}')
    with pytest.raises(ValueError):
        c.heldout(cfg, ["dual"])
    with pytest.raises(ValueError):
        c.heldout({**cfg, "profile": "pilot"}, ["dual"])
    calls = []
    monkeypatch.setattr(c.exp, "run", lambda *args, **kwargs: calls.append(kwargs))
    c.fit(cfg, "dual")
    assert not calls
    torch.save(dict(state, epoch=0), folder / "last.pt")
    c.fit(cfg, "dual")
    assert calls == [{"resume": True}]
    with pytest.raises(ValueError, match="Stale"):
        c.fit(dict(cfg, seed=99), "dual")


def test_export_is_minimal_and_reloadable(tmp_path, monkeypatch):
    from vascustyle import demo

    cfg = c.configure("pilot", tmp_path, "temporary")
    path = Path(cfg["output"]) / "dual"
    path.mkdir(parents=True)
    data = Path(cfg["data_config"])
    data.parent.mkdir()
    data.write_text("preprocessing: {threshold: 15, clahe: false}")
    monkeypatch.setattr(c, "preparation_stamp", lambda cfg: {})
    monkeypatch.setattr(demo, "build", lambda arm: c.exp.build(arm, tiny=True))
    state = dict(
        arm="dual",
        epoch=1,
        model=demo.build("dual").state_dict(),
        stamp={"common": {"config": cfg}, "deps": {}},
        optimizers=["private"],
    )
    torch.save(state, path / "best.pt")
    c.export(cfg, "dual")
    output = path.parent / "demo" / "dual.pt"
    m, arm = demo.load(output)
    assert arm == "dual" and m.export_preprocessing["threshold"] == 15
    assert not {"stamp", "optimizers", "rng"} & c.read_checkpoint(output).keys()
    torch.save(dict(state, synthetic=True), path / "best.pt")
    with pytest.raises(ValueError, match="Fixture"):
        c.export(cfg, "dual")
