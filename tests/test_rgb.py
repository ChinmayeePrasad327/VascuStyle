"""Regression coverage for the paired feature adversary and token attribution."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from vascustyle.rgb import RGB, gradcam, intermediate, spatial_cam  # noqa: E402


@pytest.fixture
def dual():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    return RGB(tiny=True)


def test_reversal_changes_only_encoder_direction(dual):
    h = torch.randn(4, 256, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1])

    def derivatives(logits):
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return torch.autograd.grad(loss, (h, dual.domain.weight))

    baseline, head = derivatives(dual.domain(h))
    reversed_grad, after = derivatives(dual.domain_logits(h))
    assert baseline.abs().sum() > 0
    torch.testing.assert_close(reversed_grad, -baseline)
    torch.testing.assert_close(after, head)


def test_reference_bounds_and_exterior():
    x = torch.zeros(1, 3, 32, 32)
    ref = torch.ones_like(x)
    mask = torch.ones(1, 1, 32, 32)
    mask[..., :8] = 0
    torch.testing.assert_close(intermediate(x, ref, mask, mask, 0), x)
    y = intermediate(x, ref, mask, mask)
    torch.testing.assert_close(y, mask.expand_as(x) * 0.5)
    with pytest.raises(ValueError):
        intermediate(x, ref * 100, mask, mask)
    with pytest.raises(ValueError):
        intermediate(x, ref, mask, mask * 0)


def test_shared_training_and_gradcam(dual):
    low = torch.rand(1, 3, 64, 64, requires_grad=True)
    high = torch.rand(1, 3, 128, 128, requires_grad=True)
    fov = torch.ones(1, 1, 64, 64)
    fov[..., :8] = 0
    y = torch.tensor([1])
    diagnostics = {}
    loss = dual.paired_loss(low, high, fov, y, low, high, fov, alpha=0, diagnostics=diagnostics)
    for name in ("detail", "style"):
        assert diagnostics[name].item() == pytest.approx(0.0, abs=1e-10)
    loss = dual.paired_loss(low, high, fov, y, low * 0.6, high * 0.6, fov)
    assert torch.isfinite(loss)
    loss.backward()
    for tensor in (low, high, dual.detail.weight, dual.style.weight, dual.domain.weight):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    dual.requires_grad_(False)
    maps = gradcam(dual, low, high, fov, y)
    assert dual.training
    assert maps["high"].shape == (1, 1, 128, 128)
    assert maps["low"].shape == fov.shape
    assert not maps["low"][..., :8].any()
    assert not maps["high"][..., :16].any()


def test_spatial_landmark():
    x = torch.zeros(1, 2, 4, 8)
    x[0, 1, 1, 6] = 2
    mask = torch.ones(1, 1, 4, 8)
    heat = spatial_cam(x, torch.ones_like(x), mask, (4, 8))
    assert heat.argmax().item() == 14
    with pytest.warns(UserWarning):
        assert not spatial_cam(x, 0 * x, mask, (4, 8)).any()


def test_resnet_control():
    torch.set_num_threads(1)
    model = RGB("resnet").eval()
    with torch.no_grad():
        z, h = model(torch.zeros(1, 3, 32, 32), None, torch.ones(1, 1, 32, 32))
    assert z.shape == (1, 3) and h.shape == (1, 256)


def test_native_cam_coordinates():
    from PIL import Image

    from vascustyle.data.preprocessing import Geometry
    from vascustyle.rgb import native_cam

    geometry = Geometry((32, 16), (7, 2, 15, 6), (8, 4), (0, 2), 8)
    heat = torch.zeros(1, 8, 8)
    heat[0, 3, 4] = 1
    mask = Image.new("L", (8, 8), 255)
    mapped = native_cam(heat, mask, geometry)
    assert mapped.getbbox() == (11, 3, 12, 4)
    mask.putpixel((4, 3), 0)
    assert native_cam(heat, mask, geometry).getbbox() is None
