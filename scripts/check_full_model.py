"""Optional serial, batch-one production-shape check with random weights and no data."""

import torch
from vascustyle.experiment import build, estimate


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    m = build("fusion").eval()
    image = torch.rand(1, 3, 512, 512)
    field = torch.ones_like(image[:, :1])
    p, q = estimate(m, dict(image=image, image_fov=field))
    gate = m["reliability"](q)
    low, high = (
        torch.nn.functional.interpolate(image, n, mode="bilinear", align_corners=False)
        for n in (224, 448)
    )
    z, h = m["rgb"](low, high, field)
    fused = m["fusion"](z, h, p, gate)
    assert fused.shape == (1, 3) and torch.isfinite(fused).all()
    assert torch.equal(z, m["fusion"](z, h, p, torch.zeros_like(gate)))
    assert p.shape == field.shape
    print("Random fixture only. Production shapes and zero-gate fallback verified.")


if __name__ == "__main__":
    main()
