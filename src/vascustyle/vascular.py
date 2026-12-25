"""Masked vessel completion, ViG-Ti patch refinement and topology diagnostics.

The graph width/depth and neighbor schedule follow ViG Table 1 (arXiv:2206.00272).
The segmentation adapter and smoothness objective are project-specific.
"""

import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _pair(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(1, b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(1, b),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """RGB baseline and trainable completion backbone. Returns binary logits."""

    def __init__(self, base=16):
        super().__init__()
        widths = [base * 2**i for i in range(5)]
        self.down = nn.ModuleList(_pair(a, b) for a, b in zip([3] + widths, widths))
        self.up = nn.ModuleList(nn.ConvTranspose2d(2 * w, w, 2, 2) for w in widths[-2::-1])
        self.merge = nn.ModuleList(_pair(2 * w, w) for w in widths[-2::-1])
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        skips = []
        for block in self.down[:-1]:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.down[-1](x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            x = up(x)
            x = F.pad(x, (0, skip.size(3) - x.size(3), 0, skip.size(2) - x.size(2)))
            x = merge(torch.cat((x, skip), dim=1))
        return self.out(x)


def _ring(a):
    h, w = a.shape
    pad = np.pad(a, 1)
    return [
        pad[i : i + h, j : j + w]
        for i, j in ((0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0))
    ]


def skeleton(binary):
    """Zhang-Suen thinning with a background boundary, no contrib dependency."""
    a = np.asarray(binary, dtype=bool).copy()
    while True:
        old = a.sum()
        for second in (False, True):
            p = _ring(a)
            n, e, s, w = p[::2]
            degree = sum(p)
            transitions = sum(~x & y for x, y in zip(p, p[1:] + p[:1]))
            protect = (n & w & (s | e)) if second else (e & s & (n | w))
            a[(degree >= 2) & (degree <= 6) & (transitions == 1) & ~protect] = False
        if a.sum() == old:
            return a


def _branches(skel):
    """Split at junctions, ignoring corner diagonals already joined orthogonally."""
    points = set(map(tuple, np.argwhere(skel).tolist()))
    edges = {}
    for i, j in points:
        linked = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == dj == 0 or (i + di, j + dj) not in points:
                    continue
                if di and dj and ((i + di, j) in points or (i, j + dj) in points):
                    continue
                linked.append((i + di, j + dj))
        edges[i, j] = linked
    remaining = {p for p in points if len(edges[p]) <= 2}
    paths = []
    loops = 0
    for start in sorted(remaining, key=lambda p: (sum(q in remaining for q in edges[p]), p)):
        if start not in remaining:
            continue
        path = []
        node = start
        while node is not None:
            path.append(node)
            remaining.remove(node)
            node = next((p for p in edges[node] if p in remaining), None)
        loops += int(len(path) > 2 and start in edges[path[-1]])
        paths.append(path)
    return paths, loops


def masking_ratio(progress):
    if not 0 <= progress <= 1:
        raise ValueError("Expected normalized training progress")
    return max(0.0, 0.4 - abs(progress - 0.5))


def topomask(image, mask, progress, *, radius=2, generator=None, return_info=False):
    """Corrupt training CHW RGB in [0,1]. Generator, if supplied, is a CPU generator."""
    if image.ndim != 3 or image.shape[0] != 3 or mask.shape != image[:1].shape:
        raise ValueError("Expected CHW RGB and aligned 1HW mask")
    if not image.is_floating_point() or radius < 0 or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Need float RGB, binary annotations and nonnegative dilation")
    ratio = masking_ratio(progress)
    if not ratio and not return_info:
        return image.clone()
    skel = skeleton(mask[0].detach().cpu().numpy())
    paths, loops = _branches(skel)
    total = int(skel.sum())
    budget = round(ratio * total)
    selected = np.zeros_like(skel, dtype=np.uint8)
    for i in torch.randperm(len(paths), generator=generator).tolist():
        if not budget:
            break
        path = paths[i]
        length = min(budget, max(1, round(len(path) * ratio)))
        start = torch.randint(len(path) - length + 1, (1,), generator=generator).item()
        selected[tuple(zip(*path[start : start + length]))] = 1
        budget -= length
    diameter = 2 * radius + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    region = cv2.dilate(selected, disk).astype(bool)
    hidden = torch.from_numpy(region).to(image.device).unsqueeze(0)
    noise = torch.randn(image.shape, generator=generator).to(image).mul_(20 / 255).clamp_(0, 1)
    masked = torch.where(hidden, noise, image)
    if return_info:
        return masked, dict(
            hidden=hidden,
            loops=loops,
            radius=radius,
            sd=20 / 255,
            selected_fraction=float(selected.sum()) / max(total, 1),
            coverage=float((region & skel).sum()) / max(total, 1),
        )
    return masked


def variation(p, valid):
    """Per-image L1 spatial variation, counting only valid adjacent pairs."""
    h = p.diff(dim=-1).abs() * valid[..., 1:] * valid[..., :-1]
    v = p.diff(dim=-2).abs() * valid[..., 1:, :] * valid[..., :-1, :]
    return (h.flatten(1).sum(1) + v.flatten(1).sum(1)) / valid.flatten(1).sum(1).clamp_min(1)


def soft_skeleton(p, steps=10):
    """Iterated cross erosion and opening for optional differentiable supervision."""
    if steps < 1:
        raise ValueError("Need at least one thinning step")
    result = torch.zeros_like(p)
    for _ in range(steps):
        inner = torch.minimum(
            -F.max_pool2d(-p, (3, 1), 1, (1, 0)),
            -F.max_pool2d(-p, (1, 3), 1, (0, 1)),
        )
        ridge = F.relu(p - F.max_pool2d(inner, 3, 1, 1))
        result = result + (1 - result) * ridge
        p = inner
    return result


def soft_cldice(p, y, steps=10):
    """Differentiable per-image centerline score, excluding padded background upstream."""

    def fraction(a, b):
        line = soft_skeleton(a, steps)
        return (line * b).flatten(1).sum(1) / line.flatten(1).sum(1).clamp_min(1e-6)

    precision = fraction(p, y)
    sensitivity = fraction(y, p)
    return 2 * precision * sensitivity / (precision + sensitivity).clamp_min(1e-6)


def segmentation_loss(logits, mask, fov=None, *, connectivity=1.0, dice=0.0, centerline=0.0):
    """Per-image FOV-normalized BCE, with optional TV matching and Dice."""
    valid = torch.ones_like(logits) if fov is None else (fov > 0).to(logits)
    if logits.shape != mask.shape or valid.shape != logits.shape or logits.ndim != 4:
        raise ValueError("Expected aligned BCHW inputs")
    counts = valid.flatten(1).sum(1)
    if (counts == 0).any():
        raise ValueError("Empty field of view")
    y = mask.to(logits)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    loss = (valid * bce).flatten(1).sum(1) / counts
    p = logits.sigmoid()
    if connectivity:
        loss = loss + connectivity * (variation(p, valid) - variation(y, valid)).abs()
    if dice:
        overlap = (p * y * valid).flatten(1).sum(1)
        mass = ((p + y) * valid).flatten(1).sum(1)
        loss = loss + dice * (1 - (2 * overlap + 1e-6) / (mass + 1e-6))
    if centerline:
        loss = loss + centerline * (1 - soft_cldice(p * valid, y * valid))
    return loss.mean()


class _Grapher(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.k = k
        self.enter = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.heads = nn.ModuleList(nn.Linear(d // 2, d // 2) for _ in range(4))
        self.project = nn.Sequential(nn.GELU(), nn.Linear(2 * d, d))
        self.ffn = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)
        )

    @torch.no_grad()
    def neighbors(self, x):
        dist = torch.cdist(x.float(), x.float())
        dist.diagonal(dim1=-2, dim2=-1).fill_(math.inf)
        return dist.topk(self.k, dim=-1, largest=False).indices

    def forward(self, x):
        h = self.enter(x)
        idx = self.neighbors(h)
        batch = torch.arange(x.shape[0], device=x.device)[:, None, None]
        delta = h[batch, idx].amax(2) - h
        messages = [
            head(torch.cat([a, b], -1))
            for head, a, b in zip(self.heads, h.chunk(4, -1), delta.chunk(4, -1))
        ]
        x = x + self.project(torch.cat(messages, -1))
        return x + self.ffn(x)


class ViG(nn.Module):
    """Patch graph refiner. Freeze and eval the segmenter before supplying probabilities."""

    def __init__(self, dim=192, depth=12, grid=14, k=9, k_end=18):
        super().__init__()
        if dim % 4 or depth < 1 or not 1 <= k <= k_end < grid**2:
            raise ValueError("Invalid graph width, depth or neighbor count")
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.GELU())
        self.embed = nn.Sequential(nn.AdaptiveAvgPool2d(grid), nn.Conv2d(16, dim, 1))
        self.position = nn.Parameter(torch.randn(1, grid**2, dim) * 0.02)
        self.blocks = nn.Sequential(
            *[_Grapher(dim, round(k + (k_end - k) * i / max(depth - 1, 1))) for i in range(depth)]
        )
        self.reduce = nn.Conv2d(dim, 16, 1)
        self.decode = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1))

    def forward(self, p, *, detach_input=True):
        local = self.stem(p.detach() if detach_input else p)
        patches = self.embed(local)
        tokens = self.blocks(patches.flatten(2).transpose(1, 2) + self.position)
        graph = self.reduce(tokens.transpose(1, 2).reshape_as(patches))
        graph = F.interpolate(graph, size=p.shape[-2:], mode="bilinear", align_corners=False)
        return self.decode(torch.cat([local, graph], 1))


def _centerline_score(a, b):
    # Empty annotations have no measurable centerline quality.
    sa, sb = skeleton(a), skeleton(b)
    precision = (sa & b).sum() / max(1, sa.sum())
    sensitivity = (sb & a).sum() / max(1, sb.sum())
    return float(2 * precision * sensitivity / max(1e-12, precision + sensitivity))


@torch.no_grad()
def cldice(pred, mask):
    """Hard clDice at 0.5 for evaluation. Empty maps conservatively score zero."""
    if pred.ndim != 4 or pred.size(1) != 1 or pred.shape != mask.shape:
        raise ValueError("Expected aligned B1HW inputs")
    pairs = zip((pred[:, 0] >= 0.5).cpu().numpy(), (mask[:, 0] >= 0.5).cpu().numpy())
    return torch.tensor([_centerline_score(a, b) for a, b in pairs], device=pred.device)


def _components(vessel, valid):
    count, labels = cv2.connectedComponents(vessel.astype(np.uint8), connectivity=8)
    # All background connected to outside the FOV is exterior, including internal voids.
    n, bg = cv2.connectedComponents(
        np.pad(~vessel, 1, constant_values=True).astype(np.uint8), connectivity=4
    )
    exterior = np.unique(bg[np.pad(~valid, 1, constant_values=True)])
    return count - 1, n - 1 - len(exterior), labels


def topology_metrics(pred, mask, fov=None, hidden=None):
    """Single 2D case. Bridges count reference components joined by a prediction."""

    def binary(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        arr = np.asarray(x)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError("Expected finite 2D image")
        return arr >= 0.5

    a, b = binary(pred), binary(mask)
    valid = np.ones_like(a) if fov is None else binary(fov)
    if a.shape != b.shape or valid.shape != a.shape or not valid.any():
        raise ValueError("Invalid FOV or dimensions")
    a &= valid
    b &= valid
    ca, ha, la = _components(a, valid)
    cb, hb, lb = _components(b, valid)
    overlap = a & b
    pairs = np.unique(np.stack((la[overlap], lb[overlap]), axis=1), axis=0)
    bridges = len(pairs) - len(np.unique(pairs[:, 0]))
    metrics = dict(
        dice=float(2 * overlap.sum() / max(1, a.sum() + b.sum())),
        cldice=_centerline_score(a, b),
        beta0_error=abs(ca - cb),
        beta1_error=abs(ha - hb),
        false_bridges=bridges,
        empty_prediction=not a.any(),
        empty_target=not b.any(),
    )
    if hidden is not None:
        gap = binary(hidden)
        if gap.shape != b.shape:
            raise ValueError("Misaligned hidden region")
        count = (gap & b).sum()
        metrics["gap_recall"] = float((gap & overlap).sum() / count) if count else None
    return metrics
