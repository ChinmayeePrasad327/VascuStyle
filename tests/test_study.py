from types import SimpleNamespace
import numpy as np
import pytest
from vascustyle.study import metrics, patient_folds


def test_clustered():
    y = [0, 1, 2] * 6
    result = metrics(y, np.eye(3)[y], np.repeat(np.arange(6), 3), 200)
    assert result["macro_f1_ci95"] == [1, 1]
    assert result["auroc"] == result["average_precision"] == [1, 1, 1]
    assert result["quadratic_kappa"] == 1
    ties = metrics(y, np.ones((18, 3)) / 3, np.arange(18))
    assert ties["auroc"] == [0.5] * 3
    assert ties["average_precision"] == pytest.approx([1 / 3] * 3)
    with pytest.raises(ValueError):
        metrics([1], [[0, 1, 0]], ["p"])


def test_oof():
    rows = [SimpleNamespace(patient_id=str(i // 2), split="train") for i in range(12)]
    for train, held in patient_folds(rows, 3, 42):
        assert len(held) == 4
        assert not {x.patient_id for x in train} & {x.patient_id for x in held}
    rows[1].split = "external"
    with pytest.raises(ValueError):
        list(patient_folds(rows, 3, 42))


def test_bypass():
    torch = pytest.importorskip("torch")
    from vascustyle.fusion import Fusion, quality, Reliability

    model = Fusion()
    z = torch.randn(4, 3)
    h = torch.randn(4, 256)
    p = torch.rand(4, 1, 32, 32)
    r = Reliability()(quality(p, p, torch.ones_like(p)))
    p[0] = torch.nan
    p[1] = 0
    out = model(z, h, p, r * torch.tensor([[1], [1], [0], [1]]))
    assert torch.equal(out[:3], z[:3])
    assert torch.equal(model(z, h), z)
    out.sum().backward()
    assert model.delta[0].weight.grad.abs().sum() > 0
