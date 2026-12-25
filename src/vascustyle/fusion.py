"""F1/F2 quality calibration and residual classification."""

import torch
from torch import nn


def quality(p, flipped, fov):
    """Inputs share coordinates after undoing the flip."""
    w = fov.float()
    count = w.sum((1, 2, 3)).clamp_min(1)

    def avg(x):
        return (x * w).sum((1, 2, 3)) / count

    q = p.clamp(1e-6, 1 - 1e-6)
    entropy = -(q * q.log() + (1 - q) * (1 - q).log())
    return torch.stack(
        (avg(entropy * p) / avg(p).clamp_min(1e-6), avg(p), avg((p - flipped).abs())), 1
    )


class Reliability(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        incoming = 1
        for channels in (16, 32, 64, 128):
            layers.extend([nn.Conv2d(incoming, channels, 3, stride=2, padding=1), nn.ReLU()])
            incoming = channels
        self.encoder = nn.Sequential(*layers)
        self.delta = nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, z, h, p=None, r=None):
        if p is None:
            return z
        if r is None:
            raise ValueError("Explicit reliability required")
        r = r.reshape(-1, 1)
        valid = torch.isfinite(p).flatten(1).all(1) & (p >= 0.5).flatten(1).any(1)
        valid &= ((p >= 0) & (p <= 1)).flatten(1).all(1)
        valid &= (r[:, 0] > 0) & (r[:, 0] <= 1)
        if not valid.any():
            return z
        v = self.encoder(p[valid]).mean((2, 3))
        out = z.clone()
        correction = r[valid] * self.delta(torch.cat([h[valid], v], 1))
        out[valid] = z[valid] + correction.to(z.dtype)
        return out
