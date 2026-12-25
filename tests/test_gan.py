from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from vascustyle import gan  # noqa: E402
from vascustyle.data.manifest import Record  # noqa: E402


@pytest.fixture
def pair():
    a = Record(
        "a",
        "p",
        "",
        "farfum_rop",
        "",
        "a.png",
        "",
        "Pre-Plus",
        1,
        32,
        32,
        "train",
        "hash_a",
        "",
        False,
    )
    b = replace(a, image_id="b", patient_id="p2", dataset_name="hvdropdb", image_hash="hash_b")
    return a, b


def test_bounded_native_edit_and_gan_update(pair):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    a, b = pair
    x = torch.zeros(1, 3, 32, 40)
    x[:, :, 16, 3:-3] = 1
    ref = torch.rand_like(x)
    fov = torch.ones_like(x[:, :1])
    fov[:, :, :4] = 0
    g, d = gan.Generator(32), gan.Critic()
    y = g(x, ref, fov, fov)
    assert torch.equal(y[:, :, :4], x[:, :, :4])
    assert ((x - y).abs() <= x * g.gain + g.bias + 1e-6).all()
    g_opt = torch.optim.Adam(g.parameters())
    d_opt = torch.optim.Adam(d.parameters())

    def step(src):
        return gan.gan_step(
            g,
            d,
            g_opt,
            d_opt,
            x,
            ref,
            fov,
            fov,
            torch.tensor([1]),
            lambda z: z[:, :1],
            lambda z: z.mean((2, 3)),
            [src],
            [b],
        )

    with pytest.raises(ValueError):
        step(replace(a, split="test"))
    before = [p.detach().clone() for p in g.parameters()]
    assert all(np.isfinite(v) for v in step(a).values())
    assert any(not torch.equal(p, q) for p, q in zip(before, g.parameters()))
    with pytest.raises(ValueError, match="coverage"):
        gan.structure_losses(fov * 0, fov * 0)


def test_cycle_comparator(pair):
    from vascustyle.cycle_control import build_control, cycle_step

    m = build_control(tiny=True)
    opts = [torch.optim.Adam(group.parameters()) for group in m.values()]
    x = dict(image=torch.rand(1, 3, 32, 32), image_fov=torch.ones(1, 1, 32, 32))
    loss = cycle_step(m, opts, x, x, [pair[0]], [pair[1]], size=32)
    assert all(np.isfinite(v) for v in loss.values())
    assert all(next(g.parameters()).grad is not None for g in m["generators"])


def test_independent_morphology():
    x = np.zeros((48, 48), np.uint8)
    x[20, 4:-4] = 1
    y = x.copy()
    fov = np.ones_like(x)
    y[20, 24] = 0
    with pytest.raises(ValueError):
        gan.morphology_delta(x, y, fov)
    y = x.copy()
    y[19:22, 22:26] = 1
    assert gan.morphology_delta(x, y, fov)["widening"] > 0
    assert gan.morphology_delta(y, x, fov)["narrowing"] > 0
    y = x.copy()
    y[20, 22:26] = 0
    y[21, 22:26] = 1
    delta = gan.morphology_delta(x, y, fov)
    assert delta["turning"] > 0 and delta["tortuosity"] > 0
    x[30, 4:-4] = 1
    y = x.copy()
    y[20:31, 23] = 1
    with pytest.raises(ValueError):
        gan.morphology_delta(x, y, fov)


def test_grade_quarantine(pair):
    a, b = pair
    x = np.zeros((32, 32), np.uint8)
    x[15, 4:-4] = 1
    y = replace(a, image_id="c", is_augmented=True, parent_image_id="a", image_hash="c_hash")
    review = gan.Review(
        "c_hash", "a", "b", "checkpoint", 42, "gain,bias", "r1", "r2", (1, 1), True, True, True
    )
    limits = dict(tortuosity=0, turning=0, widening=0, narrowing=0)

    def audit(r, child=y, tol=limits):
        return gan.require_admission(child, a, b, r, x, x, np.ones_like(x), tol)

    assert audit(review) == limits
    for r in [
        None,
        replace(review, paired_grades=(1, 0)),
        replace(review, blinded=False),
        replace(review, independent_masks=False),
        replace(review, adjudicator="r1"),
    ]:
        with pytest.raises(ValueError):
            audit(r)
    with pytest.raises(ValueError):
        audit(review, replace(y, patient_id="wrong"))
    with pytest.raises(ValueError):
        audit(review, tol={})
