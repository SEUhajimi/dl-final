"""Per-member optimiser pieces: AdamW, Grokfast-EMA gradient filter, weight-norm constraint.

All hyper-parameters are tensors of shape [E] so every ensemble member can use its own value.
"""
import torch


def _bc(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a per-member vector [E] against a parameter [E, ...]."""
    return x.view(-1, *([1] * (like.dim() - 1)))


class EnsembleAdamW:
    """AdamW with decoupled weight decay, matching torch.optim.AdamW, plus linear lr warmup.

    lr at optimiser step t (t = 1, 2, ...) is lr * min(t / warmup, 1).
    """

    def __init__(self, params: dict, lr, wd, betas=(0.9, 0.98), eps=1e-8, warmup=10):
        self.P = params
        self.lr, self.wd = lr, wd  # [E] tensors on the params' device
        self.b1, self.b2 = betas
        self.eps, self.warmup = eps, warmup
        self.t = 0
        self.m = {k: torch.zeros_like(p) for k, p in params.items()}
        self.v = {k: torch.zeros_like(p) for k, p in params.items()}

    @torch.no_grad()
    def step(self):
        self.t += 1
        lr = self.lr * min(self.t / self.warmup, 1.0) if self.warmup else self.lr
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        for k, p in self.P.items():
            g = p.grad
            m, v = self.m[k], self.v[k]
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.mul_(1 - _bc(lr * self.wd, p))
            denom = v.sqrt().div_(bc2 ** 0.5).add_(self.eps)
            p.sub_(_bc(lr / bc1, p) * m / denom)

    def keep(self, idx):
        """Drop members not in idx (after the params dict has been compacted too)."""
        self.lr, self.wd = self.lr[idx], self.wd[idx]
        self.m = {k: t[idx] for k, t in self.m.items()}
        self.v = {k: t[idx] for k, t in self.v.items()}


class GrokfastEMA:
    """Grokfast-EMA (Lee et al. 2024): g <- g + lamb * EMA_alpha(g), applied before the optimiser.

    Members with lamb = 0 are unaffected.
    """

    def __init__(self, params: dict, alpha, lamb):
        self.P = params
        self.alpha, self.lamb = alpha, lamb  # [E]
        self.ema = None

    @torch.no_grad()
    def apply(self):
        if self.ema is None:  # as in the reference implementation: EMA starts at the first gradient
            self.ema = {k: p.grad.detach().clone() for k, p in self.P.items()}
        for k, p in self.P.items():
            a = _bc(self.alpha, p)
            self.ema[k].mul_(a).add_((1 - a) * p.grad)
            p.grad.add_(_bc(self.lamb, p) * self.ema[k])

    def keep(self, idx):
        self.alpha, self.lamb = self.alpha[idx], self.lamb[idx]
        if self.ema is not None:
            self.ema = {k: t[idx] for k, t in self.ema.items()}


def member_norm(P: dict) -> torch.Tensor:
    """Total L2 norm of all parameters, per member: [E]."""
    return torch.sqrt(sum(p.detach().pow(2).flatten(1).sum(1) for p in P.values()))


class NormConstraint:
    """Omnigrok-style constraint (Liu et al. 2023): after every step, rescale all parameters of a
    member so that its total norm equals `ratio` x its norm at initialisation. ratio = 0 -> off.
    """

    def __init__(self, params: dict, ratio):
        self.P = params
        self.ratio = ratio  # [E]
        self.target = ratio * member_norm(params)
        self.apply()  # start on the constraint sphere

    @torch.no_grad()
    def apply(self):
        on = self.ratio > 0
        if not bool(on.any()):
            return
        scale = torch.where(on, self.target / member_norm(self.P), torch.ones_like(self.ratio))
        for p in self.P.values():
            p.mul_(_bc(scale, p))

    def keep(self, idx):
        self.ratio, self.target = self.ratio[idx], self.target[idx]
