import io
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from vascustyle.phantom import KIND, phantom, reload_model
from vascustyle.phantom_check import panel, project


def test_partition_seeds():
    cfg = dict(size=96, seed=42, train=2, val=2, test=2)
    sample = phantom(cfg, "train", 0)
    assert all(torch.equal(a, b) for a, b in zip(sample, phantom(cfg, "train", 0)))
    assert not torch.equal(sample[1], phantom(cfg, "test", 0)[1])
    with pytest.raises(ValueError):
        phantom(cfg, "val", 2)


def test_reject_other_weights(tmp_path):
    file = tmp_path / "model.pt"
    torch.save(dict(kind=KIND, synthetic=False), file)
    with pytest.raises(ValueError, match="isolated"):
        reload_model(file)


def test_projection():
    with ZipFile(io.BytesIO(), "w") as archive:
        for i in [1, 2]:
            name = f"testVascuSynth{i}_101_101_101_uchar"
            stem = f"Group1/data{i}/" + name
            archive.writestr(
                stem + ".mhd",
                f"DimSize = 101 101 101\nElementType = MET_UCHAR\nElementDataFile = {name}.raw",
            )
            archive.writestr(stem + ".raw", bytes([20, 21]) + bytes(101**3 - 2 if i == 1 else 0))
        rgb, target, valid = project(archive, 1)
        assert target.sum() == 1 and target[29, 30] and valid[29, 30]
        assert rgb.shape == (160, 160, 3) and not np.any(rgb[~valid])
        assert panel(rgb, target, target).startswith("iVBOR")
        with pytest.raises(ValueError):
            project(archive, 2)
