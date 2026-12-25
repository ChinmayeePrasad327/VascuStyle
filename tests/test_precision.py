"""CPU fixtures for gradient averaging, fallback batches and scaler replay."""

import pytest

torch = pytest.importorskip("torch")
from vascustyle.precision import Accumulator, make_scaler  # noqa: E402


def test_fp32_gate_and_low_precision_logits():
    from vascustyle.fusion import Fusion

    model = Fusion()
    z = torch.randn(2, 3, dtype=torch.float16)
    out = model(z, torch.randn(2, 256), torch.ones(2, 1, 32, 32), torch.tensor([0.0, 0.5]))
    assert out.dtype == z.dtype and torch.equal(out[0], z[0])
    out.float().sum().backward()
    assert model.delta[-1].bias.grad.abs().sum() > 0


@pytest.mark.parametrize("samples", [3, 5, 7, 8])
def test_accumulation_matches_sample_mean(samples):
    torch.set_num_threads(1)
    cfg = dict(amp=True, device="cpu", batch=2, accumulation=2)
    scaler = make_scaler(cfg)
    assert not scaler.is_enabled()
    weight = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    step = Accumulator(optimizer, scaler, cfg, samples)
    x = torch.arange(samples, dtype=torch.float32)
    expected = torch.tensor(0.0)
    for window in x.split(4):
        expected -= 0.2 * (expected - window).mean()
    for batch in x.split(2):
        with step.autocast():
            loss = (weight - batch).square().mean()
        step.backward(loss, len(batch))
    torch.testing.assert_close(weight.detach(), expected)
    assert step.pending == step.remaining == 0


def test_bypass_and_invalid_settings():
    cfg = dict(device="cpu", batch=1, accumulation=2)
    w = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.SGD([w], lr=0.1, weight_decay=0.5)
    step = Accumulator(opt, make_scaler(cfg), cfg, 4)
    step.backward(w.square(), 1)
    step.backward(torch.tensor(3.0), 1)
    assert w.item() == pytest.approx(0.85)
    step.backward(torch.tensor(3.0), 1)
    step.backward(torch.tensor(3.0), 1)
    assert w.item() == pytest.approx(0.85)
    for bad in [dict(amp="false"), dict(accumulation=False), dict(accumulation=0)]:
        with pytest.raises(ValueError):
            make_scaler(cfg | bad)
    with pytest.raises(ValueError, match="Non-finite"):
        step.backward(torch.tensor(float("inf")), 1)


def test_scaler_round_trip_cpu(tmp_path):
    from vascustyle.experiment import checkpoint, restore, save

    # Force CPU scaling only for this fixture to exercise the enabled state.
    m = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(m.parameters())
    scaler = torch.amp.GradScaler("cpu", init_scale=16, growth_interval=1)
    step = Accumulator(opt, scaler, dict(batch=1), 1)
    step.backward(m(torch.ones(1, 1)).square().mean(), 1)
    path = tmp_path / "fixture.pt"
    save(path, checkpoint(m, [opt], "fixture", {}, 0, 0.0, scaler))
    replay = torch.amp.GradScaler("cpu")
    restore(path, "fixture", {}, m, [opt], replay)
    assert replay.state_dict() == scaler.state_dict()
    assert replay.get_scale() == 32
