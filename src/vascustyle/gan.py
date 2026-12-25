"""Experimental G1–G3. Native, unnormalized [0,1] RGB in, quarantined RGB out.

Use only approved training pairs. The independent review functions consume human
verified vessel maps, never the predictions used to optimize the generator.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data.manifest import Record


def _moments(x, mask):
    m = mask.to(x.dtype)
    count = m.sum((2, 3), keepdim=True)
    if (count == 0).any():
        raise ValueError("Empty field of view")
    mu = (m * x).sum((2, 3), keepdim=True) / count
    var = (m * (x - mu).square()).sum((2, 3), keepdim=True) / count
    return torch.cat([mu, (var + 1e-8).sqrt()], dim=1)


def _resize(x, size):
    return F.interpolate(x, (size, size), mode="bilinear", align_corners=False, antialias=True)


class Generator(nn.Module):
    """Predict coarse bounded photometric fields. No displacement field."""

    def __init__(self, size=256, gain=0.15, bias=0.05):
        super().__init__()
        if size < 16 or not 0 <= gain < 1 or not 0 <= bias < 1:
            raise ValueError("Invalid appearance bounds or input size")
        self.size, self.gain, self.bias = size, gain, bias
        self.style = nn.Sequential(nn.Conv2d(6, 8, 1), nn.SiLU())
        self.fields = nn.Sequential(
            nn.Conv2d(11, 16, 5, 4, 2),
            nn.SiLU(),
            nn.Conv2d(16, 32, 5, 4, 2),
            nn.SiLU(),
            nn.Conv2d(32, 6, 3, padding=1),
        )

    def forward(self, source, reference, fov, reference_fov):
        for x, m in ((source, fov), (reference, reference_fov)):
            if x.ndim != 4 or x.shape[1] != 3 or m.shape != x[:, :1].shape:
                raise ValueError("Expected BCHW RGB with aligned B1HW field of view")
            if not ((x >= 0) & (x <= 1)).all() or not ((m == 0) | (m == 1)).all():
                raise ValueError("Expected [0,1] images and binary masks")
        s = self.style(_moments(reference, reference_fov))
        x = _resize(source * fov, self.size)
        coarse = self.fields(torch.cat([x, s.expand(-1, -1, self.size, self.size)], 1))
        gain, bias = (
            F.interpolate(coarse, source.shape[-2:], mode="bilinear", align_corners=False)
            .tanh()
            .chunk(2, dim=1)
        )
        y = source * (1 + self.gain * gain) + self.bias * bias
        return torch.where(fov.bool(), y.clamp(0, 1), source)


class Critic(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 1, 3, padding=1),
        )


def _skeleton(p, steps=12):
    def erode(x):
        return -F.max_pool2d(-x, 3, 1, 1)

    result = torch.zeros_like(p)
    for _ in range(steps):
        smaller = erode(p)
        ridge = F.relu(p - F.max_pool2d(smaller, 3, 1, 1))
        result = result + (1 - result) * ridge
        p = smaller
    return result


def _orientation(p):
    """Doubled axial normal angle encoded as two Cartesian components."""
    dy, dx = torch.gradient(p, dim=(-2, -1))
    tensor = torch.cat((dx.square() - dy.square(), 2 * dx * dy), 1)
    return F.normalize(F.avg_pool2d(tensor, 9, 1, 4), dim=1, eps=1e-5)


def structure_losses(p, q):
    """Differentiable constraints on aligned probability maps at fixed resolution."""
    if p.shape != q.shape or p.ndim != 4 or p.shape[1] != 1:
        raise ValueError("Expected aligned B1HW probabilities")
    sk, sq = _skeleton(p), _skeleton(q)

    def overlap(a, b):
        return (a * b).flatten(1).sum(1) / a.flatten(1).sum(1).clamp_min(1e-6)

    t, r = overlap(sk, q), overlap(sq, p)
    center = 1 - (2 * t * r / (t + r + 1e-6)).mean()
    axis, axis_q = _orientation(p), _orientation(q)

    def variation(a):
        return (a - F.avg_pool2d(a, 5, 1, 2)).norm(dim=1, keepdim=True)

    # Exclude ambiguous orientation, junction neighborhoods and boundaries.
    ridge = (sk > 0.4).float()
    junction = F.avg_pool2d(ridge, 3, 1, 1) * 9 > 3.5
    valid = (
        ridge.bool()
        & (axis.norm(dim=1, keepdim=True) > 0.9)
        & (F.max_pool2d(junction.float(), 7, 1, 3) == 0)
    )
    valid[..., :6, :] = valid[..., -6:, :] = False
    valid[..., :, :6] = valid[..., :, -6:] = False
    n = valid.flatten(1).sum(1)
    if (n < 4).any():
        raise ValueError("Insufficient reliable centerline coverage")
    turn = (variation(axis) - variation(axis_q)).abs()[valid].mean()
    batch, _, y, x = valid.nonzero(as_tuple=True)
    theta = torch.atan2(axis[batch, 1, y, x], axis[batch, 0, y, x]) / 2
    offsets = torch.arange(-5, 6, device=p.device, dtype=p.dtype)
    xx = x[:, None] + theta.cos()[:, None] * offsets
    yy = y[:, None] + theta.sin()[:, None] * offsets
    # Gather sparse profiles instead of replicating the whole image per pixel.
    width = []
    for i in range(p.shape[0]):
        grid = torch.stack((2 * xx / (p.size(3) - 1) - 1, 2 * yy / (p.size(2) - 1) - 1), -1)
        delta = F.grid_sample((p - q)[i : i + 1], grid[batch == i][None], align_corners=True)
        width.append(delta.sum(-1).abs().mean())
    return dict(map=(p - q).abs().mean(), center=center, turn=turn, width=torch.stack(width).mean())


def _pair(parent, reference):
    for row, name in [(parent, "farfum_rop"), (reference, "hvdropdb")]:
        if (
            row.split != "train"
            or row.is_augmented
            or row.parent_image_id
            or row.dataset_name != name
            or not row.patient_id
            or not row.image_id
        ):
            raise ValueError("Expected original training pair with verified patients")
    if parent.normalized_label not in (0, 1, 2):
        raise ValueError("Missing consensus grade")


def gan_step(
    G,
    D,
    g_opt,
    d_opt,
    source,
    reference,
    fov,
    reference_fov,
    labels,
    vessel,
    teacher,
    parents,
    references,
    weights=None,
):
    """One hinge GAN update. Teachers must be frozen eval-mode callables.

    Callables handle their own resizing and normalization. Pass B1HW vessel
    probabilities at a fixed analysis size, and three RGB teacher logits.
    """
    if not len(parents) == len(references) == len(source) == len(reference) == len(labels):
        raise ValueError("Missing pair metadata")
    for parent, ref, label in zip(parents, references, labels.tolist(), strict=True):
        _pair(parent, ref)
        if parent.normalized_label != label:
            raise ValueError("Grade differs from parent")
    for model in [teacher, vessel]:
        if isinstance(model, nn.Module) and (
            model.training or any(t.requires_grad for t in model.parameters())
        ):
            raise ValueError("Freeze teachers before GAN training")
    coefs = dict.fromkeys(["ref", "identity", "map", "center", "turn", "width", "grade"], 1.0)
    if weights:
        if weights.keys() - coefs.keys() or not all(
            isfinite(w) and w >= 0 for w in weights.values()
        ):
            raise ValueError("Invalid GAN loss weights")
        coefs.update(weights)

    fake = G(source, reference, fov, reference_fov)
    with torch.no_grad():
        p = vessel(source)
        target = teacher(source).softmax(1)
    valid = F.interpolate(fov.float(), p.shape[-2:], mode="nearest")
    losses = structure_losses(p * valid, vessel(fake) * valid)
    logits = teacher(fake)
    losses["grade"] = F.cross_entropy(logits, labels) + F.kl_div(
        logits.log_softmax(1), target, reduction="batchmean"
    )
    losses["ref"] = (_moments(fake, fov) - _moments(reference, reference_fov)).abs().mean()
    losses["identity"] = F.l1_loss(G(source, source, fov, fov), source)
    fake_view = _resize(fake * fov, G.size)
    real_view = _resize(reference * reference_fov, G.size)
    critic = F.relu(1 - D(real_view)).mean() + F.relu(1 + D(fake_view.detach())).mean()
    if not torch.stack([critic, *losses.values()]).isfinite().all():
        raise ValueError("Non-finite GAN objective")
    d_opt.zero_grad(set_to_none=True)
    critic.backward()
    d_opt.step()
    g_opt.zero_grad(set_to_none=True)
    loss = -D(fake_view).mean() + sum(coefs[k] * v for k, v in losses.items())
    loss.backward(inputs=list(G.parameters()))
    g_opt.step()
    return {k: float(v.detach()) for k, v in dict(losses, critic=critic, generator=loss).items()}


def _thin(mask):
    """Zhang-Suen thinning of an independently traced binary mask."""
    a = np.pad(mask.astype(np.uint8), 1)
    while True:
        change = False
        for step in (0, 1):
            around = [
                a[:-2, 1:-1],
                a[:-2, 2:],
                a[1:-1, 2:],
                a[2:, 2:],
                a[2:, 1:-1],
                a[2:, :-2],
                a[1:-1, :-2],
                a[:-2, :-2],
            ]
            n, e, s, w = around[::2]
            count = sum(around)
            rise = sum((1 - v) * around[(i + 1) % 8] for i, v in enumerate(around))
            allow = (n * e * w + n * s * w if step else n * e * s + e * s * w) == 0
            remove = allow & (rise == 1) & (count >= 2) & (count <= 6) & (a[1:-1, 1:-1] > 0)
            if remove.any():
                change = True
                a[1:-1, 1:-1][remove] = 0
        if not change:
            return a[1:-1, 1:-1]


def _branches(mask):
    """Compress degree-two runs. Reject ambiguous junction/loop correspondence."""
    points = set(map(tuple, np.argwhere(_thin(mask)).tolist()))

    def neighbors(y, x):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dest = (y + dy, x + dx)
                if dest == (y, x) or dest not in points:
                    continue
                if dy * dx and ((y + dy, x) in points or (y, x + dx) in points):
                    continue
                yield dest

    graph = {pt: set(neighbors(*pt)) for pt in points}
    anchors = {pt for pt, adj in graph.items() if len(adj) != 2}
    covered = set()
    paths = {}
    for start in sorted(anchors):
        for nxt in graph[start]:
            path = [start, nxt]
            while path[-1] not in anchors:
                path.append(next(iter(graph[path[-1]] - {path[-2]})))
            end = path[-1]
            if end < start:
                continue
            if end == start or len(path) < 8 or (start, end) in paths:
                raise ValueError("Ambiguous loop, junction or short branch")
            paths[start, end] = np.array(path)
            covered.update(path)
    if not paths or covered != points:
        raise ValueError("Unmatched isolated vessel or cycle")
    return paths


def morphology_delta(original, generated, fov):
    """Conservative checks on independent binary maps. Exact anchor matching.

    Any shifted endpoint or ambiguous correspondence goes to quarantine.
    """
    import cv2

    fov = np.asarray(fov)
    if fov.ndim != 2 or not np.isin(fov, [0, 1]).all() or not fov.any():
        raise ValueError("Invalid FOV")

    def inspect(mask):
        mask = np.asarray(mask)
        if mask.shape != fov.shape or not np.isin(mask, [0, 1]).all() or (mask > fov).any():
            raise ValueError("Invalid independent vessel annotation")
        mask = mask.astype(np.uint8)
        count = cv2.connectedComponents(mask, connectivity=8)[0] - 1
        holes = cv2.connectedComponents(1 - np.pad(mask, 1), connectivity=4)[0] - 2
        diameter = 2 * cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return (count, holes), diameter, _branches(mask)

    topo, d, paths = inspect(original)
    other, e, pairs = inspect(generated)
    if topo != other or paths.keys() != pairs.keys():
        raise ValueError("Vessel topology or branch correspondence changed")

    def measures(path, diameter):
        steps = np.diff(path, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        arc = lengths.sum() / np.linalg.norm(path[-1] - path[0])
        turning = np.abs(np.diff(np.unwrap(np.arctan2(*steps.T)))).sum()
        dist = np.cumsum(lengths)[2:-3]
        widths = diameter[tuple(path[3:-3].T)]
        return arc, turning, np.interp(np.linspace(0, 1, 100), dist / lengths.sum(), widths)

    result = dict(tortuosity=0.0, turning=0.0, widening=0.0, narrowing=0.0)
    scale = 2 * np.sqrt(fov.sum() / np.pi)
    for key, path in paths.items():
        a, t, w = measures(path, d)
        b, u, v = measures(pairs[key], e)
        for k, value in zip(
            result, (abs(a - b), abs(t - u), (v - w).max() / scale, (w - v).max() / scale)
        ):
            result[k] = max(result[k], float(value))
    return result


@dataclass(frozen=True)
class Review:
    image_hash: str
    parent_id: str
    reference_id: str
    checkpoint: str
    seed: int
    transformation: str
    grader: str
    adjudicator: str
    paired_grades: tuple[int, int]
    independent_masks: bool
    blinded: bool
    adjudicated: bool


def require_admission(
    child: Record,
    parent: Record,
    reference: Record,
    review: Review | None,
    original_mask,
    generated_mask,
    fov,
    tolerances,
):
    """Fail closed. Review attestations and annotations must be externally verified."""
    _pair(parent, reference)
    if (
        not child.is_augmented
        or child.split != "train"
        or child.dataset_name != parent.dataset_name
        or child.patient_id != parent.patient_id
        or child.normalized_label != parent.normalized_label
        or child.parent_image_id != parent.image_id
        or not child.image_id
        or child.image_id in {parent.image_id, reference.image_id}
        or not child.image_hash
        or child.image_hash in {parent.image_hash, reference.image_hash}
    ):
        raise ValueError("Invalid training lineage")
    if (
        not review
        or review.image_hash != child.image_hash
        or review.parent_id != parent.image_id
        or review.reference_id != reference.image_id
        or not review.checkpoint
        or not review.transformation
        or not review.grader
        or not review.adjudicator
        or review.grader == review.adjudicator
        or review.independent_masks is not True
        or review.blinded is not True
        or review.adjudicated is not True
        or review.paired_grades != (parent.normalized_label,) * 2
    ):
        raise ValueError("No independent matching grade and structural review")
    delta = morphology_delta(original_mask, generated_mask, fov)
    if (
        not tolerances
        or tolerances.keys() != delta.keys()
        or any(not isfinite(tolerances[k]) or not 0 <= v <= tolerances[k] for k, v in delta.items())
    ):
        raise ValueError("Absent or failed structural tolerances")
    return delta
