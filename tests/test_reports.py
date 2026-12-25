import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vascustyle import reports


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    cfg = dict(output=str(tmp_path), arms=["dual", "unet", "gan"], seed=42, bootstrap=200)
    stamp = dict(common=dict(manifest="abc", config=cfg), deps={})
    rows = []
    for arm, name in [("dual", reports.RGB), ("unet", reports.VESSEL)]:
        preds = []
        for i in range(3):
            identifier = f"private-{name}-{i}"
            rows.append(
                SimpleNamespace(
                    image_id=identifier,
                    dataset_name=name,
                    split="val",
                    normalized_label=i,
                    patient_id=f"infant-secret-{i}",
                )
            )
            if arm == "dual":
                preds.append(dict(image=identifier, prob=np.eye(3)[i].tolist()))
            else:
                preds.append(dict(image=identifier, **dict.fromkeys(reports.SEG_FIELDS, 0)))
        summary = (
            reports.metrics([0, 1, 2], np.eye(3), [0, 1, 2])
            if arm == "dual"
            else dict.fromkeys(reports.SEG_FIELDS, 0)
        )
        (tmp_path / arm).mkdir()
        best = tmp_path / arm / "best.pt"
        best.write_bytes(b"synthetic checksum fixture")
        (tmp_path / arm / "validation.json").write_text(
            json.dumps(
                dict(
                    arm=arm,
                    split="validation",
                    stamp=stamp,
                    summary=summary,
                    predictions=preds,
                    checkpoint_sha256=reports.digest(best),
                )
            )
        )
    monkeypatch.setattr(reports, "read_study", lambda c, d: (None, None, rows))
    monkeypatch.setattr(reports, "preparation_stamp", lambda c: dict(manifest="abc"))
    return cfg


def test_reports_private_and_tied_roc(prepared):
    folder = reports.report(prepared, ["unet", "dual"])
    for file in ("summary.json", "ablations.csv", "segmentation.csv"):
        data = (folder / file).read_text()
        assert "private-" not in data and "infant-secret" not in data
    assert json.loads((folder / "summary.json").read_text())["dual"]["macro_f1"] == 1
    for suffix in ("confusion", "roc"):
        with Image.open(folder / f"dual_{suffix}.png") as im:
            assert im.size == (920, 670)
            im.verify()
    x, y = reports.roc_points(np.array([True, False]), np.array([0.3, 0.3]))
    assert list(x) == list(y) == [0, 1]


@pytest.mark.parametrize(
    "issue", ["summary", "stamp", "order", "split", "arm", "checkpoint_sha256"]
)
def test_mismatched_report(prepared, tmp_path, issue):
    src = tmp_path / "dual" / "validation.json"
    obj = json.loads(src.read_text())
    if issue == "order":
        obj["predictions"].reverse()
    elif issue == "stamp":
        obj["stamp"]["common"]["manifest"] = "changed"
    elif issue == "summary":
        obj["summary"]["macro_f1"] = 0
    else:
        obj[issue] = "external"
    src.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        reports.report(prepared, ["dual"])
    assert not (tmp_path / "reports").exists()


def test_exclusions(prepared):
    for arms, split in [
        (["dual"], "external"),
        (["gan"], "validation"),
        (["unet", "unet"], "test"),
    ]:
        with pytest.raises(ValueError):
            reports.report(prepared, arms, split)
