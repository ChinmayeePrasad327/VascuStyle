"""Generated-only acceptance tests for V1–V4."""

import pytest
import torch

from vascustyle.vascular import (
    UNet,
    ViG,
    cldice,
    masking_ratio,
    segmentation_loss,
    topomask,
    topology_metrics,
    variation,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_training_mask_and_schedule():
    image = torch.ones(3, 32, 32)
    y = torch.zeros(1, 32, 32)
    y[:, 10, 6:26] = 1
    original = y.clone()
    assert masking_ratio(0.5) == 0.4
    for u in (0, 0.1, 0.9, 1):
        assert torch.equal(image, topomask(image, y, u))
    result, info = topomask(
        image, y, 0.5, return_info=True, generator=torch.Generator().manual_seed(3)
    )
    assert torch.equal(y, original)
    assert info["selected_fraction"] == 0.4
    assert info["coverage"] >= 0.4
    assert result[:, info["hidden"][0]].mean() < 0.2
    assert torch.all(result[:, ~info["hidden"][0]] == 1)
    assert torch.equal(result, topomask(image, y, 0.5, generator=torch.Generator().manual_seed(3)))
    y[:, 20, 6:26] = 1
    y[:, 10:21, [6, 25]] = 1
    _, info = topomask(image, y, 0.5, return_info=True)
    assert info["loops"] == 1


def test_tv_and_valid_region():
    p = torch.tensor([[[[0.0, 1.0], [0.0, 0.0]]]])
    valid = torch.ones_like(p)
    assert variation(p, valid).item() == 0.5
    valid[..., 0, 1] = 0
    assert variation(p, valid).item() == 0
    logits = torch.tensor([[[[-1.0, 0.0], [1.0, 0.5]]]], requires_grad=True)
    loss = segmentation_loss(logits, p, valid)
    assert loss > segmentation_loss(logits, p, valid, connectivity=0)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert logits.grad[..., 0, 1].item() == 0
    with pytest.raises(ValueError, match="Empty"):
        segmentation_loss(logits, p, valid * 0)


def test_two_stage_smoke():
    model = UNet(base=2)
    x = torch.rand(1, 3, 33, 31)
    y = torch.zeros_like(x[:, :1])
    y[:, :, 10, 4:22] = 1
    logits = model(x)
    assert logits.shape == y.shape
    segmentation_loss(logits, y, centerline=0.1).backward()
    assert model.out.weight.grad is not None
    model.eval().requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    graph = ViG(dim=16, grid=4, depth=2, k=3, k_end=4)
    optimizer = torch.optim.Adam(graph.parameters())
    p = model(x).sigmoid().requires_grad_(True)
    refined = graph(p)
    assert refined.shape == y.shape
    segmentation_loss(refined, y, connectivity=0).backward()
    assert p.grad is None
    assert graph.blocks[0].heads[0].weight.grad.abs().sum() > 0
    optimizer.step()
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    idx = graph.blocks[0].neighbors(torch.zeros(1, 16, 16))
    assert idx.shape == (1, 16, 3)
    assert (idx != torch.arange(16)[:, None]).all()


def test_gap_bridge_hole_and_empty():
    ref = torch.zeros(20, 20)
    ref[5, 3:17] = 1
    gap = ref.clone()
    gap[5, 8:10] = 0
    out = topology_metrics(gap, ref, hidden=ref - gap)
    assert out["beta0_error"] == 1 and out["gap_recall"] == 0
    assert topology_metrics(ref, gap)["false_bridges"] == 1
    ring = ref.clone()
    ring[14, 3:17] = 1
    ring[5:15, [3, 16]] = 1
    assert topology_metrics(ring, ref)["beta1_error"] == 1
    fov = torch.ones_like(ref)
    fov[10, 10] = 0
    assert topology_metrics(ring, ref, fov)["beta1_error"] == 0
    assert topology_metrics(ref * 0, ref)["empty_prediction"]
    batch = torch.stack([ref, ring])[:, None]
    assert cldice(batch, batch).tolist() == [1.0, 1.0]
    assert cldice(batch * 0, batch).tolist() == [0.0, 0.0]
