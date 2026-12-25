"""Shared RGB encoders, paired style objectives and spatial attribution (A1–A4, X1)."""

import warnings

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, swin_t
from torchvision.models.swin_transformer import SwinTransformer


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -gradient


def _mask(x, fov):
    if fov.ndim != 4 or fov.shape[:2] != (x.size(0), 1):
        raise ValueError("Expected B1HW field of view")
    weights = F.interpolate((fov > 0).float(), x.shape[-2:], mode="area")
    if (weights.sum((2, 3)) == 0).any():
        raise ValueError("Empty field of view")
    return weights


def _moments(x, fov):
    weights = _mask(x, fov)
    weights = weights / weights.sum((2, 3), keepdim=True)
    mu = (weights * x).sum((2, 3), keepdim=True)
    var = (weights * (x - mu).square()).sum((2, 3), keepdim=True)
    return mu, (var + 1e-6).sqrt()


def intermediate(x, ref, fov, ref_fov, alpha=0.5, max_clipping=0.01):
    """Interpolate RGB statistics in ImageNet coordinates. Caller verifies reference provenance."""
    if not 0 <= alpha <= 1 or not 0 <= max_clipping < 1 or x.shape != ref.shape:
        raise ValueError("Invalid interpolation coefficient or reference dimensions")
    if alpha == 0:
        return x
    mu, sd = _moments(x, fov)
    target, spread = _moments(ref, ref_fov)
    y = (x - mu) * (sd.lerp(spread, alpha) / sd) + mu.lerp(target, alpha)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    lower, upper = -mean / std, (1 - mean) / std
    inside = _mask(x, fov) > 0
    # Technical safety bound only. The caller still audits anatomy and grade preservation.
    clipped = inside & ((y < lower - 1e-5) | (y > upper + 1e-5))
    fraction = clipped.float().sum((2, 3)) / inside.sum((2, 3))
    if (fraction > max_clipping).any() or not torch.isfinite(y).all():
        raise ValueError("Style interpolation clips the FOV, reject this pair")
    return torch.where(inside, y.clamp(lower, upper), x)


class RGB(nn.Module):
    """One encoder reused across scales. tiny=True is an explicit fixture-only Swin."""

    def __init__(self, kind="dual", tiny=False):
        super().__init__()
        self.kind = kind
        if kind == "resnet":
            trunk = resnet18(weights=None)
            self.encoder = nn.Sequential(*list(trunk.children())[:-2])
            self.norm = nn.Identity()
            shallow, channels = 64, 512
        elif kind in {"single", "dual"}:
            if tiny:
                trunk = SwinTransformer(
                    patch_size=[4, 4],
                    embed_dim=12,
                    depths=[1, 1, 1, 1],
                    num_heads=[1, 2, 4, 8],
                    window_size=[2, 2],
                    stochastic_depth_prob=0,
                )
            else:
                trunk = swin_t(weights=None)
            self.encoder, self.norm = trunk.features, trunk.norm
            channels = trunk.head.in_features
            shallow = channels // 8
        else:
            raise ValueError(f"Unknown RGB encoder {kind}")
        self.project = nn.Linear(channels * (2 if kind == "dual" else 1), 256)
        self.classifier = nn.Linear(256, 3)
        self.detail = nn.Conv2d(shallow, 16, 1, bias=False)
        self.style = nn.Linear(shallow * 2, 16)
        self.domain = nn.Linear(256, 2)

    def _views(self, low, high, fov, align=False):
        views = {"low": low}
        if self.kind == "dual":
            if high is None or high.shape[-2:] != tuple(2 * n for n in low.shape[-2:]):
                raise ValueError("Dual mode requires a separate double-resolution view")
            views["high"] = high
        pooled, activations, embeddings = [], {}, []
        for name, x in views.items():
            for index, layer in enumerate(self.encoder):
                x = layer(x)
                if align and index == (4 if self.kind == "resnet" else 1):
                    a = x if self.kind == "resnet" else x.permute(0, 3, 1, 2)
                    highpass = a - F.avg_pool2d(a, 3, 1, 1, count_include_pad=False)
                    d = F.normalize(self.detail(highpass), dim=1) * _mask(a, fov)
                    t = self.style(torch.cat(_moments(a, fov), dim=1).flatten(1))
                    embeddings.append((d, t))
            if self.kind != "resnet":
                x = self.norm(x).permute(0, 3, 1, 2)
            activations[name] = x
            weights = _mask(x, fov)
            pooled.append((weights * x).sum((2, 3)) / weights.sum((2, 3)))
        h = self.project(torch.cat(pooled, dim=1))
        return self.classifier(h), h, activations, embeddings

    def forward(self, low, high, fov):
        return self._views(low, high, fov)[:2]

    def domain_logits(self, h):
        return self.domain(_Reverse.apply(h))

    def paired_loss(
        self,
        low,
        high,
        fov,
        labels,
        ref_low,
        ref_high,
        ref_fov,
        alpha=0.5,
        detail=0.1,
        style=0.1,
        domain=0.1,
        diagnostics=None,
    ):
        """Apply to matched training-only pairs. Domain labels mean original/intermediate."""
        if min(detail, style, domain) < 0:
            raise ValueError("Loss weights must be nonnegative")
        mixed = intermediate(low, ref_low, fov, ref_fov, alpha)
        large = None
        if self.kind == "dual":
            large = torch.cat([high, intermediate(high, ref_high, fov, ref_fov, alpha)])
        z, h, _, heads = self._views(
            torch.cat([low, mixed]), large, torch.cat([fov, fov]), align=True
        )
        classification = F.cross_entropy(z, labels.repeat(2))
        ld = torch.stack([F.l1_loss(*d.chunk(2)) for d, _ in heads]).mean()
        ls = torch.stack([F.mse_loss(*t.chunk(2)) for _, t in heads]).mean()
        target = torch.arange(2, device=h.device).repeat_interleave(labels.numel())
        adversary = F.cross_entropy(self.domain_logits(h), target)
        if diagnostics is not None:
            diagnostics.update(
                detail=ld.detach(),
                style=ls.detach(),
                domain=adversary.detach(),
                embedding_variance=h.detach().var(0, unbiased=False).mean(),
            )
        # Positive CE coefficient: the encoder gradient was reversed exactly once.
        return classification + detail * ld + style * ls + domain * adversary


def spatial_cam(activation, gradient, fov, size):
    """BCHW Grad-CAM, reusable for a spatial vascular layer."""
    cam = (gradient.mean((2, 3), keepdim=True) * activation).sum(1, keepdim=True).relu()
    cam = F.interpolate(cam.detach(), size, mode="bilinear", align_corners=False)
    cam = cam * (_mask(cam, fov) > 0)
    if (gradient.abs().sum((1, 2, 3)) == 0).any():
        warnings.warn("Zero Grad-CAM gradient", stacklevel=2)
    if (cam.amax((2, 3)) == cam.amin((2, 3))).any():
        warnings.warn("Constant Grad-CAM map", stacklevel=2)
    return cam / cam.amax((2, 3), keepdim=True).clamp_min(1e-12)


def native_cam(heatmap, fov, geometry):
    """Restore a single scale and sample to a native grayscale PIL heatmap."""
    heatmap = heatmap.detach().cpu().squeeze()
    if heatmap.shape != (geometry.size, geometry.size) or fov.size != heatmap.shape:
        raise ValueError("Expected a single map and PIL FOV matching the selected geometry")
    heat = Image.fromarray((heatmap.clamp(0, 1) * 255).round().byte().numpy())
    restored = geometry.restore(heat)
    native_mask = geometry.restore(fov.convert("L"), binary=True).point(lambda v: 255 if v else 0)
    return Image.composite(restored, Image.new("L", restored.size), native_mask)


@torch.enable_grad()
def gradcam(model, low, high, fov, classes=None, logit_fn=None):
    """Return per-scale B1HW maps. Call outside inference_mode, then invert each geometry."""
    training = model.training
    model.eval()
    try:
        low = low.detach().requires_grad_(True)
        if high is not None:
            high = high.detach().requires_grad_(True)
        z, h, maps, _ = model._views(low, high, fov)
        if logit_fn is not None:
            z = logit_fn(z, h)
        if classes is None:
            classes = z.argmax(1)
        target = z.gather(1, classes.reshape(-1, 1)).sum()
        grads = torch.autograd.grad(target, tuple(maps.values()))
        return {
            name: spatial_cam(a, g, fov, (low if name == "low" else high).shape[-2:])
            for (name, a), g in zip(maps.items(), grads)
        }
    finally:
        model.train(training)
