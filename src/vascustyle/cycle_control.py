"""Two-way cycle-consistent comparator. All outputs stay in quarantine."""

import torch
from torch import nn
from torch.nn import functional as F
from .gan import Critic, _pair, _resize


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(d, d, 3),
            nn.InstanceNorm2d(d),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(d, d, 3),
            nn.InstanceNorm2d(d),
        )

    def forward(self, x):
        return x + self.block(x)


def translator(d=64, blocks=9):
    layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, d, 7), nn.InstanceNorm2d(d), nn.ReLU()]
    for _ in range(2):
        layers.extend([nn.Conv2d(d, d * 2, 3, 2, 1), nn.InstanceNorm2d(d * 2), nn.ReLU()])
        d *= 2
    layers.extend(Residual(d) for _ in range(blocks))
    for _ in range(2):
        layers.extend(
            [
                nn.ConvTranspose2d(d, d // 2, 3, 2, 1, output_padding=1),
                nn.InstanceNorm2d(d // 2),
                nn.ReLU(),
            ]
        )
        d //= 2
    return nn.Sequential(*layers, nn.ReflectionPad2d(3), nn.Conv2d(d, 3, 7), nn.Tanh())


def build_control(tiny=False):
    kwargs = dict(d=4, blocks=1) if tiny else {}
    return nn.ModuleDict(
        dict(
            generators=nn.ModuleList([translator(**kwargs), translator(**kwargs)]),
            critics=nn.ModuleList([Critic(), Critic()]),
        )
    )


def cycle_step(m, opts, x, ref, records, refs, size=256, cycle=10.0, identity=5.0):
    if not len(records) == len(refs) == len(x["image"]) == len(ref["image"]):
        raise ValueError("Pair provenance missing")
    for parent, reference in zip(records, refs):
        _pair(parent, reference)
    a, b = [2 * _resize(view["image"] * view["image_fov"], size) - 1 for view in (x, ref)]
    ab, ba = m["generators"]
    da, db = m["critics"]
    g_opt, d_opt = opts
    fake_b, fake_a = ab(a), ba(b)

    def critic(net, real, fake):
        return 0.5 * ((net(real) - 1).square().mean() + net(fake.detach()).square().mean())

    d = critic(da, a, fake_a) + critic(db, b, fake_b)
    if not d.isfinite():
        raise ValueError("Non-finite cycle critic loss")
    d_opt.zero_grad(set_to_none=True)
    d.backward()
    d_opt.step()
    g_opt.zero_grad(set_to_none=True)
    adv = (db(fake_b) - 1).square().mean() + (da(fake_a) - 1).square().mean()
    rec = F.l1_loss(ba(fake_b), a) + F.l1_loss(ab(fake_a), b)
    same = F.l1_loss(ab(b), b) + F.l1_loss(ba(a), a)
    g = adv + cycle * rec + identity * same
    if not torch.isfinite(g):
        raise ValueError("Non-finite cycle generator loss")
    g.backward(inputs=list(m["generators"].parameters()))
    g_opt.step()
    return dict(critic=d.item(), generator=g.item(), cycle=rec.item(), identity=same.item())
