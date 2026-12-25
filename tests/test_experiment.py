"""CPU pipeline checks. All weights and records are temporary generated fixtures."""

import json
import random
from types import SimpleNamespace

import pytest
import yaml

torch = pytest.importorskip("torch")
from vascustyle import experiment as exp  # noqa: E402


def test_replay_and_fusion(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    random.seed(42)
    cfg = yaml.safe_load(open("configs/experiment.yaml", encoding="utf8"))
    cfg.update(output=str(tmp_path), epochs=3, folds=2, bootstrap=5, batch=2)
    fixture = tmp_path / "fixture"
    fixture.write_text(json.dumps(dict(style_pairs_reviewed=True, transfer_reviewed=True)))
    for k in ["approval", "manifest", "report"]:
        cfg[k] = str(fixture)
    rows = [
        SimpleNamespace(
            image_id=f"{name}-{split}-{i}",
            patient_id=f"{name}-{split}-{i}",
            dataset_name=name,
            split=split,
            normalized_label=i % 3 if name == exp.RGB else None,
        )
        for split in ("train", "val", "test")
        for name in (exp.RGB, exp.VESSEL)
        for i in range(3)
    ]
    monkeypatch.setattr(exp, "read_study", lambda cfg, required: (None, None, rows))
    real_build = exp.build
    monkeypatch.setattr(exp, "build", lambda arm, tiny=True: real_build(arm, tiny=True))

    def sample(root, data, r, augmentation_seed=None):
        assert augmentation_seed is None or r.split == "train"
        mask = torch.zeros(1, 64, 64)
        mask[:, 10:54, 30:33] = 1
        return dict(
            low=torch.zeros(3, 64, 64),
            high=torch.zeros(3, 128, 128),
            image=mask.expand(3, -1, -1),
            low_fov=torch.ones(1, 64, 64),
            image_fov=torch.ones_like(mask),
            mask=mask,
        )

    monkeypatch.setattr(exp, "sample", sample)
    for arm in cfg["arms"]:
        if arm in ("gan", "cycle"):
            with pytest.raises(ValueError, match="derivative"):
                exp.run(cfg, arm)
            continue
        exp.run(cfg, arm)
        assert (tmp_path / arm / "best.pt").is_file()
    exp.run(cfg, "fusion", resume=True)
    exp.run(cfg, "fusion", validation=True)
    evaluated = json.loads((tmp_path / "fusion" / "validation.json").read_text())
    assert evaluated["split"] == "validation"
    assert all("-val-" in p["image"] for p in evaluated["predictions"])
    assert evaluated["checkpoint_sha256"] == exp.digest(tmp_path / "fusion" / "best.pt")
    exp.run(cfg, "fusion", test=True)
    assert len(json.loads((tmp_path / "fusion" / "test.json").read_text())["predictions"]) == 3
    with pytest.raises(FileExistsError):
        exp.run(cfg, "fusion", test=True)
    fixture.write_text(
        json.dumps(dict(style_pairs_reviewed=True, transfer_reviewed=True, changed=True))
    )
    with pytest.raises(ValueError, match="Incompatible"):
        exp.run(cfg, "fusion", resume=True)


def test_resume_exact_next_step(tmp_path):
    torch.manual_seed(7)
    net = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(4, 1))
    opt = torch.optim.AdamW(net.parameters())

    def advance():
        exp.update(net(torch.randn(8, 4)).square().mean(), opt)
        return net[1].weight.detach().clone()

    advance()
    path = tmp_path / "saved.pt"
    exp.save(path, exp.checkpoint(net, [opt], "fixture", {}, 0, 0.0))
    target = advance()
    exp.restore(path, "fixture", {}, net, [opt])
    assert torch.equal(target, advance())


def test_frozen_teacher_preserves_pixel_gradients():
    teacher = exp.build("vig", tiny=True).eval().requires_grad_(False)
    image = torch.rand(1, 3, 64, 64, requires_grad=True)
    exp.vessels(teacher, image).sum().backward()
    assert image.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())
