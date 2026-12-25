"""Supervised mixed precision and sample-weighted microbatch updates."""

import torch


def make_scaler(cfg, *, supervised=True):
    amp = cfg.get("amp", False)
    steps = cfg.get("accumulation", 1)
    if type(amp) is not bool or type(steps) is not int or steps < 1:
        raise ValueError("Expected boolean amp and positive integer accumulation")
    enabled = supervised and amp and torch.device(cfg["device"]).type == "cuda"
    return torch.amp.GradScaler("cuda", enabled=enabled)


class Accumulator:
    """One epoch of mean-reduced objectives, including a short final window.

    Normalization uses the actual number of samples planned for each window.
    Only one microbatch graph is live. Detached bypass examples count toward
    the mean, but an entirely detached window must not trigger weight decay.
    """

    def __init__(self, opt, scaler, cfg, samples):
        self.opt = opt
        self.scaler = scaler
        self.capacity = cfg["batch"] * cfg.get("accumulation", 1)
        self.remaining = samples
        self.pending = 0

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.scaler.is_enabled())

    def backward(self, loss, count):
        if not torch.isfinite(loss):
            raise ValueError("Non-finite objective")
        if not self.pending:
            self.opt.zero_grad(set_to_none=True)
            self.window = self.pending = min(self.capacity, self.remaining)
            self.has_grad = False
        if not 0 < count <= self.pending:
            raise ValueError("Batch does not fit accumulation window")
        if loss.requires_grad:
            self.scaler.scale(loss.float() * (count / self.window)).backward()
            self.has_grad = True
        self.pending -= count
        self.remaining -= count
        if not self.pending and self.has_grad:
            self.scaler.step(self.opt)
            self.scaler.update()
