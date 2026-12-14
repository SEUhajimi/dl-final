"""Nanda et al. (2023) progress measures, computed from saved checkpoints (modular addition only).

For key frequencies w_k = 2*pi*k/p, the generalising circuit's logits are (approximately)
sum_k alpha_k cos(w_k (a + b - c)). For every output class c we project the logit table
L[a, b, c] onto the 2-D directions cos(w_k (a+b)) and sin(w_k (a+b)) (over all a, b):
  * restricted loss: keep only those key-frequency components (+ the per-class mean); loss on TEST.
    Falls when the general circuit has formed.
  * excluded loss: remove those components; loss on TRAIN. Rises when the network's training
    performance comes to rely on the general circuit instead of memorisation.
"""
import math

import torch
import torch.nn.functional as F

from .data import all_pairs, split_masks
from .model import ModelCfg, forward


def _directions(p, freqs, device):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    s = (a + b).reshape(-1).double()
    dirs = []
    for k in freqs:
        for fn in (torch.cos, torch.sin):
            v = fn(2 * math.pi * k * s / p)
            dirs.append(v / v.norm())
    return torch.stack(dirs).float().to(device)  # [2K, p*p], orthonormal


@torch.no_grad()
def progress_measures(params: dict, cfg: ModelCfg, member_seeds, key_freqs, frac):
    """params: ensemble params [E, ...] (one checkpoint); key_freqs: list (per member) of int lists.

    Returns dict of [E] tensors: restricted_test_loss, excluded_train_loss, test_loss, train_loss.
    """
    p = cfg.p
    tokens, labels = all_pairs("add", p)
    E = len(member_seeds)
    dev = next(iter(params.values())).device
    tokens, labels = tokens.to(dev), labels.to(dev)
    logits = forward(params, tokens.unsqueeze(0).expand(E, -1, -1), cfg)  # E N p (N = p*p, a-major)
    out = {k: [] for k in ("restricted_test_loss", "excluded_train_loss", "test_loss", "train_loss")}
    for e in range(E):
        tr, _, te = (m.to(dev) for m in split_masks(len(labels), frac, member_seeds[e]))
        L = logits[e]  # N p
        D = _directions(p, key_freqs[e], dev)  # 2K N
        mean = L.mean(0, keepdim=True)
        proj = D.T @ (D @ (L - mean))  # components along key directions
        restricted = mean + proj
        excluded = L - proj
        ce = lambda z, m: F.cross_entropy(z[m], labels[m]).item()
        out["restricted_test_loss"].append(ce(restricted, te))
        out["excluded_train_loss"].append(ce(excluded, tr))
        out["test_loss"].append(ce(L, te))
        out["train_loss"].append(ce(L, tr))
    return {k: torch.tensor(v) for k, v in out.items()}


@torch.no_grad()
def logit_freq_energy(params: dict, cfg: ModelCfg):
    """How much of the (class-centred) logit table lies along cos/sin(w_k (a+b)) per frequency k.

    Returns [E, (p-1)/2] shares of the total centred logit energy (summing to <= 1). A network that
    implements the Fourier "clock" algorithm puts almost all logit energy on a few k, regardless of how
    its embedding is represented.
    """
    p = cfg.p
    tokens, _ = all_pairs("add", p)
    E = next(iter(params.values())).shape[0]
    dev = next(iter(params.values())).device
    L = forward(params, tokens.to(dev).unsqueeze(0).expand(E, -1, -1), cfg)  # E N p
    L = L - L.mean(1, keepdim=True)
    total = L.pow(2).sum((1, 2))
    shares = []
    for k in range(1, (p - 1) // 2 + 1):
        D = _directions(p, [k], dev)  # 2 N
        shares.append(torch.einsum("dn,enc->edc", D, L).pow(2).sum((1, 2)) / total)
    return torch.stack(shares, 1)
